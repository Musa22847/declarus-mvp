"""Запуск парной проверки Declarus на 30 листах с общими упаковками."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import random
import sys
import time

PACKAGE = Path(__file__).resolve().parent
REPO = PACKAGE.parents[1]
OUT = PACKAGE
from model_evaluation_shared_cartons import compare_shared_cartons, load_json as read, save_quality_report

MODES = ("baseline", "treatment")
TERMINAL = {"completed", "failed", "cancelled", "incomplete", "invalid_json", "request_rejected", "ocr_failed", "submission_uncertain"}
PILOT = "shared_cartons_01"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def save(path: Path, data: dict) -> None:
    save_quality_report(data, path)


def prepare() -> tuple:
    config = read(PACKAGE / "config.json")
    manifest = read(PACKAGE / "data/manifest.json")
    prompts = {mode: (PACKAGE / f"{mode}.md").read_text(encoding="utf-8") for mode in MODES}
    for mode in MODES:
        assert sha(PACKAGE / f"{mode}.md") == config["prompts_sha256"][mode]
    examples = []
    example_hashes = set()
    for example, frozen in zip(manifest["examples"], config["examples"], strict=True):
        image = REPO / example["image"]
        label = REPO / example["annotation"]
        assert sha(image) == example["image_sha256"] == frozen["image"]
        assert sha(label) == example["annotation_sha256"]
        example_hashes.add(example["image_sha256"])
        examples.append({"image_path": image, "document_id": image.name, "expected_annotation": read(label)})
    assert len(examples) == 3
    docs = manifest["documents"]
    assert len(docs) == len({doc["document_id"] for doc in docs}) == 30
    for doc, frozen in zip(docs, config["documents"], strict=True):
        assert all(doc[key] == value for key, value in frozen.items())
        for field in ("image", "gold", "ocr"):
            assert sha(PACKAGE / doc[field]) == doc[f"{field}_sha256"]
        assert doc["image_sha256"] not in example_hashes
        assert read(PACKAGE / doc["ocr"])["image_sha256"] == doc["image_sha256"]
    return docs, examples, config["settings"], prompts


def credentials() -> tuple[str, str]:
    key = os.environ.get("YANDEX_API_KEY")
    folder = os.environ.get("YANDEX_FOLDER_ID")
    if not key or not folder:
        raise SystemExit("Для запуска API задайте YANDEX_API_KEY и YANDEX_FOLDER_ID.")
    return key, folder


def run_doc(doc: dict, examples: list, settings: dict, prompts: dict, key: str, folder: str) -> None:
    doc_id = doc["document_id"]
    pred_paths = {mode: OUT / mode / f"{doc_id}.json" for mode in MODES}
    state_paths = {mode: OUT / "state" / mode / f"{doc_id}.json" for mode in MODES}
    states = {mode: read(path) if path.exists() else {} for mode, path in state_paths.items()}
    if all(pred_paths[m].exists() or states[m].get("status") in TERMINAL for m in MODES):
        return
    from openai import OpenAI
    import ocr_table_pipeline as pipe

    ocr = read(PACKAGE / doc["ocr"])["ocr"]
    image = PACKAGE / doc["image"]
    payload = pipe._build_model_input(few_shot_pairs=examples,
        target_pages=[pipe.PreparedPage(image.name, 1, image)],
        ocr_results=[ocr], include_target_images=True)

    pending = {}
    order = MODES if int(doc_id.rsplit("_", 1)[1]) % 2 else MODES[::-1]
    with OpenAI(base_url=pipe.AI_STUDIO_URL, api_key=key, max_retries=0, timeout=120) as client:
        for mode in order:
            state = states[mode]
            if pred_paths[mode].exists() or state.get("status") in TERMINAL:
                continue
            if state.get("response_id"):
                pending[mode] = state["response_id"]
                continue
            if state.get("status") == "submission_started":
                save(state_paths[mode], {**state, "status": "submission_uncertain"})
                continue
            for retry in range(5):
                state = {"status": "submission_started", "started_at": stamp()}
                save(state_paths[mode], state)
                try:
                    response = client.responses.create(model=f'gpt://{folder}/{settings["model"]}',
                        instructions=prompts[mode], input=payload, temperature=settings["temperature"],
                        reasoning=settings["reasoning"], max_output_tokens=settings["max_output_tokens"],
                        text={"format": {"type": "json_object"}, "verbosity": "low"}, background=True)
                except Exception as error:
                    http = getattr(error, "status_code", None)
                    if http == 429 and retry < 4:
                        save(state_paths[mode], {**state, "status": "rate_limited"})
                        time.sleep(3 * 2 ** retry)
                        continue
                    status = "request_rejected" if http is not None and 400 <= http < 500 else "submission_uncertain"
                    save(state_paths[mode], {**state, "status": status, "http_status": http, "error": type(error).__name__})
                    print(doc_id, mode, status, http, flush=True)
                else:
                    pending[mode] = response.id
                    save(state_paths[mode], {**state, "status": "submitted", "response_id": response.id})
                    print(doc_id, mode, "submitted", flush=True)
                break
        deadline = time.monotonic() + 540
        while pending and time.monotonic() < deadline:
            for mode, response_id in list(pending.items()):
                try:
                    response = client.responses.retrieve(response_id)
                except Exception:
                    continue
                if response.status not in TERMINAL:
                    continue
                state = read(state_paths[mode])
                state.update(status=response.status, finished_at=stamp())
                state["usage"] = response.usage.model_dump(mode="json") if response.usage else None
                if response.incomplete_details:
                    state["incomplete_reason"] = response.incomplete_details.reason
                if response.status == "completed":
                    try:
                        result = pipe._parse_json_response(pipe._response_text(response))
                        if not isinstance(result, dict):
                            raise ValueError("JSON root")
                        save(pred_paths[mode], result)
                    except (TypeError, ValueError):
                        state["status"] = "invalid_json"
                save(state_paths[mode], state)
                pending.pop(mode)
                print(doc_id, mode, state["status"], flush=True)
            if pending:
                time.sleep(6)
        if pending:
            print(doc_id, "pending:", ",".join(pending), flush=True)


def report(output: Path) -> None:
    gold = [PACKAGE / "data/gold"]
    result = compare_shared_cartons(gold, {mode: OUT / mode for mode in MODES})
    metadata = read(PACKAGE / "config.json")
    templates = {d["document_id"]: str(d["template"]) for d in metadata["documents"]}
    summaries = {}
    statuses = {}
    for mode, info in result["modes"].items():
        tally = Counter()
        for doc in info["documents"]:
            status_path = OUT / "state" / mode / f'{doc["document"]}.json'
            doc["api_status"] = read(status_path)["status"] if status_path.exists() else "not_started"
            doc["template"] = templates[doc["document"]]
            tally[doc["api_status"]] += 1
        statuses[mode] = dict(tally)
        summaries[mode] = info["summary"]
    all_finished = all(state in TERMINAL for by_mode in statuses.values() for state in by_mode)
    paired = list(zip(*(result["modes"][mode]["documents"] for mode in MODES), strict=True))
    assert len(paired) == 30 and all(a["document"] == b["document"] for a,b in paired)
    deltas = [(a["document"], int(b["metrics"]["reconstructed_total_correct"]) -
               int(a["metrics"]["reconstructed_total_correct"])) for a, b in paired]
    comparison = {"all_attempts_finished": all_finished, "documents": len(paired),
                  "pairs_with_two_valid_predictions": sum(a["status"] == b["status"] == "scored" for a,b in paired)}
    if all_finished:
        comparison["delta_pp"] = sum(d for _, d in deltas) * 100 / len(deltas)
        comparison["improved"] = [n for n,d in deltas if d==1]
        comparison["regressed"] = [n for n,d in deltas if d==-1]
        comparison["delta_without_pilot_pp"] = sum(d for n,d in deltas if n != PILOT) * 100 / (len(deltas)-1)
        rng = random.Random(20261128)
        candidates = [d for _, d in deltas]
        draws = sorted(100*sum(rng.choices(candidates, k=len(candidates)))/len(candidates) for _ in range(20000))
        comparison["document_bootstrap_ci_95_pp_conditional_on_these_templates"] = [draws[500], draws[19499]]
        subset = {}
        for template in sorted(set(templates.values())):
            chosen = [(a,b) for a,b in paired if a["template"] == template]
            subset[template] = {"n": len(chosen),
                                "baseline_correct": sum(a["metrics"]["reconstructed_total_correct"] for a,b in chosen),
                                "treatment_correct": sum(b["metrics"]["reconstructed_total_correct"] for a,b in chosen)}
        comparison["by_template"] = subset
    result.update(api_statuses=statuses, primary_comparison=comparison)
    save(output, result)
    print("API states:", statuses, flush=True)
    for mode,s in summaries.items():
        print(mode, "total", s["documents_with_correct_total"], "/", s["documents"],
              "groups", s["correct_groups"], "/", s["gold_groups"], flush=True)
    print("Paired comparison:", comparison, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "report"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--run-dir", type=Path, help="Каталог нового запуска или его продолжения.")
    parser.add_argument("--output", type=Path, help="Путь для пересчитанного отчёта.")
    args = parser.parse_args()
    docs, examples, settings, prompts = prepare()
    if args.run_dir is not None:
        OUT = args.run_dir.resolve()
    if args.action == "prepare":
        print(f"Проверено: {len(docs)} документов, {len(examples)} примера.")
    elif args.action == "run":
        if args.run_dir is None or OUT.is_relative_to(PACKAGE):
            parser.error("Для API укажите --run-dir вне папки опубликованного эксперимента.")
        if args.workers < 1:
            parser.error("--workers должен быть положительным")
        key, folder = credentials()
        OUT.mkdir(parents=True, exist_ok=True)
        for mode in MODES:
            (OUT / mode).mkdir(exist_ok=True)
        sys.path.insert(0, str(REPO / "mvp"))
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            list(executor.map(lambda doc: run_doc(doc, examples, settings, prompts, key, folder), docs))
    if args.action in {"run", "report"}:
        output = args.output or OUT / ("metrics_recomputed.json" if OUT == PACKAGE else "metrics.json")
        report(output)
