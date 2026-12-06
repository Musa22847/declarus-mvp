"""Локальный поиск кандидатов ТН ВЭД по индексу multilingual-e5-base."""

from functools import lru_cache
from pathlib import Path
import hashlib
import json
import os


MODEL_ID = "intfloat/multilingual-e5-base"
REVISION = "d128750597153bb5987e10b1c3493a34e5a4502a"
WEIGHTS_SHA256 = "a18a44fad1d0b46ded15928144138cff1135d5cc8233bdd90be5f18822de09a7"
TOP_K = 3


def field_text(field):
    value = field.get("value") if isinstance(field, dict) else field
    return " ".join(value.split()) if isinstance(value, str) else ""


@lru_cache(maxsize=1)
def load_search():
    import numpy as np
    from sentence_transformers import SentenceTransformer

    index_default = Path(__file__).resolve().parents[1] / "research" / "hypothesis_2_check" / "e5_index.npz"
    model_default = Path.home() / "Library" / "Caches" / "Declarus" / "multilingual-e5-base" / REVISION
    index_path = Path(os.getenv("DECLARUS_TNVED_INDEX_PATH") or index_default)
    model_dir = Path(os.getenv("DECLARUS_TNVED_MODEL_DIR") or model_default)
    weights = model_dir / "model.safetensors"
    if not index_path.is_file() or not weights.is_file():
        raise RuntimeError("Для подбора ТН ВЭД нужны локальный индекс E5 и веса модели. "
                           "Проверьте пути DECLARUS_TNVED_INDEX_PATH и DECLARUS_TNVED_MODEL_DIR.")
    with np.load(index_path, allow_pickle=False) as index:
        metadata = json.loads(index["metadata"].item())
        if (metadata["model"], metadata["revision"]) != (MODEL_ID, REVISION):
            raise ValueError("Индекс ТН ВЭД собран другой версией модели E5.")
        vectors = index["vectors"]
        chunks = [json.loads(row) for row in index["chunks"]]
    if vectors.shape != (len(chunks), 768) or len(chunks) < TOP_K or not np.isfinite(vectors).all():
        raise ValueError("Некорректный индекс ТН ВЭД.")
    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise ValueError("Локальные веса E5 отличаются от версии индекса ТН ВЭД.")
    model = SentenceTransformer(str(model_dir), device="cpu", local_files_only=True)
    model.max_seq_length = metadata["max_tokens"]
    return model, vectors, chunks


def lookup_positions(result):
    """Храним результаты по номеру документа и номеру строки исходного JSON."""
    documents = result.get("documents") or []
    if isinstance(documents, dict):
        documents = [documents]
    positions = []
    for document_index, document in enumerate(documents, 1):
        for item_index, item in enumerate(document.get("items") or [], 1):
            positions.append({
                "document_index": document_index,
                "item_index": item_index,
                "description": field_text(item.get("item_description")),
                "article": field_text(item.get("item_article")),
                "printed_hs_code": field_text(item.get("item_hs_code")),
                "candidates": [],
            })

    descriptions = list(dict.fromkeys(row["description"] for row in positions if row["description"]))
    if descriptions:
        import numpy as np

        model, vectors, chunks = load_search()
        queries = model.encode([f"query: {description}" for description in descriptions],
                               batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        matches = {}
        for description, query in zip(descriptions, queries, strict=True):
            similarities = vectors @ query
            ranked = np.argsort(-similarities, kind="stable")[:TOP_K]
            matches[description] = [{
                "code": chunks[index]["code"],
                "description": " › ".join(chunks[index]["text"].splitlines()),
                "similarity": float(np.clip(similarities[index], -1.0, 1.0)),
                "source_url": chunks[index]["source_url"],
            } for index in ranked]
        for row in positions:
            row["candidates"] = matches.get(row["description"], [])
    return {"model": MODEL_ID, "revision": REVISION, "positions": positions}
