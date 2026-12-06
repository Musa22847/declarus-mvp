"""Compare direct and hierarchical E5 retrieval on the frozen Declarus benchmark."""

import csv
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
from openpyxl import load_workbook


HERE = Path(__file__).resolve().parent
DATASET = HERE / "test_set.xlsx"
SOURCES = HERE / "test_set_sources.json"
INDEX = HERE / "e5_index.npz"
HEADINGS = HERE / "headings.json"
BASELINE = HERE.parents[1] / "mvp" / "tnved_search.py"
SEED = 20261206
BOOTSTRAP_REPLICATES = 20_000


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_products():
    book = load_workbook(DATASET, read_only=True, data_only=True)
    try:
        header, *products = book.active.values
    finally:
        book.close()
    assert header == ("Короткое наименование", "Полное описание", "Эталонный код")
    assert len(products) == len({row[2] for row in products}) == 35
    for short, full, code in products:
        assert short.strip() and full.strip() and re.fullmatch(r"[0-9]{10}", code)
        assert code not in re.sub(r"\s+", "", short + full)
    return products


def summarize(rows):
    base = np.array([row["baseline_hit"] for row in rows], dtype=int)
    experiment = np.array([row["experiment_hit"] for row in rows], dtype=int)
    paired = experiment - base
    rng = np.random.default_rng(SEED)
    samples = rng.integers(len(rows), size=(BOOTSTRAP_REPLICATES, len(rows)))
    lower, upper = np.quantile(100 * paired[samples].mean(axis=1), [.025, .975])
    return {
        "products": len(rows),
        "baseline_hits": int(base.sum()),
        "experiment_hits": int(experiment.sum()),
        "baseline_hit_at_3_percent": float(100 * base.mean()),
        "experiment_hit_at_3_percent": float(100 * experiment.mean()),
        "delta_pp": float(100 * paired.mean()),
        "paired_ci95_pp": [float(lower), float(upper)],
        "improvements": int((paired == 1).sum()),
        "regressions": int((paired == -1).sum()),
        "gold_heading_in_top_3": sum(row["gold_heading_in_top_3"] for row in rows),
        "hypothesis_supported": bool(lower > 0),
    }


def main():
    frozen = json.loads((HERE / "test_set_manifest.json").read_text(encoding="utf-8"))
    for path in (DATASET, SOURCES):
        assert digest(path) == frozen["sha256"][path.name], f"Frozen file changed: {path.name}"
    for path in (INDEX, HEADINGS, BASELINE):
        assert digest(path) == frozen["sha256"][path.name], f"Frozen file changed: {path.name}"
    products = read_products()
    os.environ["DECLARUS_TNVED_INDEX_PATH"] = str(INDEX)
    sys.path.insert(0, str(BASELINE.parent))
    from tnved_search import MODEL_ID, REVISION, TOP_K, field_text, load_search, lookup_positions

    model, vectors, chunks = load_search()
    codes = np.array([chunk["code"] for chunk in chunks])
    assert len(codes) == len(set(codes)) and all(len(code) == 10 for code in codes)
    assert {row[2] for row in products} <= set(codes)
    leaf_prefixes = np.array([code[:4] for code in codes])
    prefixes = sorted(set(leaf_prefixes))
    heading_catalog = json.loads(HEADINGS.read_text(encoding="utf-8"))
    assert set(heading_catalog) == set(prefixes)
    headings = [heading_catalog[prefix] for prefix in prefixes]
    heading_vectors = model.encode(
        [f"passage: {heading}" for heading in headings],
        batch_size=32, normalize_embeddings=True, show_progress_bar=True,
    )

    rows_by_input = {}
    for column, input_kind in enumerate(("short_name", "full_description")):
        texts = [field_text(product[column]) for product in products]
        payload = {"documents": [{"items": [{"item_description": text} for text in texts]}]}
        baseline = lookup_positions(payload)["positions"]
        queries = model.encode(
            [f"query: {text}" for text in texts],
            batch_size=32, normalize_embeddings=True, show_progress_bar=False,
        )
        rows = []
        for number, (text, product, query, baseline_row) in enumerate(
            zip(texts, products, queries, baseline, strict=True), start=2,
        ):
            gold = product[2]
            similarities = vectors @ query
            order = np.argsort(-similarities, kind="stable")
            baseline_top = [item["code"] for item in baseline_row["candidates"]]
            assert baseline_top == codes[order[:3]].tolist()
            heading_scores = heading_vectors @ query
            selected = np.argsort(-heading_scores, kind="stable")[:3]
            selected_prefixes = [prefixes[i] for i in selected]
            eligible = np.isin(leaf_prefixes[order], selected_prefixes)
            experiment_top = codes[order[eligible][:3]].tolist()
            rows.append({
                "excel_row": number, "input_kind": input_kind, "query": text, "gold_code": gold,
                "baseline_top_3": baseline_top, "experiment_top_3": experiment_top,
                "selected_headings": selected_prefixes,
                "gold_heading_in_top_3": gold[:4] in selected_prefixes,
                "baseline_hit": gold in baseline_top, "experiment_hit": gold in experiment_top,
            })
        rows_by_input[input_kind] = rows

    results = {
        "model": MODEL_ID, "revision": REVISION, "leaf_candidates": len(codes),
        "runtime": {package: version(package) for package in
                    ("torch", "sentence-transformers", "transformers", "numpy")},
        "headings": len(prefixes), "baseline_top_k_before_cutoff": TOP_K,
        "index_sha256": digest(INDEX),
        "baseline_code_sha256": digest(BASELINE),
        "headings_sha256": digest(HEADINGS),
        "test_set_sha256": frozen["sha256"][DATASET.name],
        "bootstrap": {"replicates": BOOTSTRAP_REPLICATES, "seed": SEED, "unit": "paired products"},
        "primary_input": "short_name",
        "results": {kind: summarize(rows) for kind, rows in rows_by_input.items()},
    }
    rows = [row for group in rows_by_input.values() for row in group]
    with (HERE / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator=chr(10))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: " ".join(value) if isinstance(value, list) else value
                             for key, value in row.items()})
    (HERE / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    print(json.dumps(results["results"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
