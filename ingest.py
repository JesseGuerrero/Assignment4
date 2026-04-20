"""Ingestion helpers: populate Chroma collections from the Wikipedia starter corpus and from local text files."""
from pathlib import Path
from typing import Iterable

from datasets import load_dataset

from config import (
    STARTER_DATASET,
    STARTER_DATASET_CONFIG,
    STARTER_SIZE,
    STARTER_COLLECTION,
    NEW_ITEMS_COLLECTION,
    DATA_DIR,
    PASSAGE_CHAR_LIMIT,
)
from retriever import get_or_create_collection, get_model


def _batched(it: Iterable, n: int):
    batch = []
    for x in it:
        batch.append(x)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch


def ingest_starter(size: int = STARTER_SIZE, batch_size: int = 256) -> int:
    """Stream the Cohere Simple-Wikipedia dataset, re-embed the `text` field with MiniLM, store in Chroma."""
    col = get_or_create_collection(STARTER_COLLECTION)
    if col.count() >= size:
        print(f"[starter] collection already has {col.count()} docs; skipping ingest.")
        return col.count()

    model = get_model()
    ds = load_dataset(
        STARTER_DATASET, STARTER_DATASET_CONFIG, split="train", streaming=True
    )

    added = col.count()
    print(f"[starter] ingesting up to {size} passages (starting from {added})...")
    for batch in _batched(ds, batch_size):
        if added >= size:
            break
        take = batch[: size - added]
        ids = [f"wiki-{r['id']}" for r in take]
        docs = [(r["text"] or "")[:PASSAGE_CHAR_LIMIT].strip() for r in take]
        metas = [{"title": r.get("title", ""), "url": r.get("url", "")} for r in take]
        embs = model.encode(docs, normalize_embeddings=True, show_progress_bar=False).tolist()
        col.add(ids=ids, embeddings=embs, documents=docs, metadatas=metas)
        added += len(take)
        print(f"[starter] {added}/{size}")
    print(f"[starter] done: {col.count()} docs.")
    return col.count()


def ingest_new_items(data_dir: Path = DATA_DIR) -> int:
    """Load every .txt file under data/, embed with MiniLM, insert into the new-items collection."""
    col = get_or_create_collection(NEW_ITEMS_COLLECTION)
    model = get_model()

    files = sorted(Path(data_dir).glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No .txt files found under {data_dir}")

    ids, docs, metas = [], [], []
    for f in files:
        text = f.read_text(encoding="utf-8").strip()
        if not text:
            continue
        title = f.stem.replace("_", " ").title()
        ids.append(f.stem)
        docs.append(text)
        metas.append({"title": title, "url": f"local://{f.name}", "source": str(f.name)})

    existing = set(col.get(ids=ids).get("ids", []))
    new_idx = [i for i, _id in enumerate(ids) if _id not in existing]
    if not new_idx:
        print(f"[new_items] all {len(ids)} files already ingested.")
        return col.count()

    n_ids = [ids[i] for i in new_idx]
    n_docs = [docs[i] for i in new_idx]
    n_metas = [metas[i] for i in new_idx]
    embs = model.encode(n_docs, normalize_embeddings=True, show_progress_bar=False).tolist()
    col.add(ids=n_ids, embeddings=embs, documents=n_docs, metadatas=n_metas)
    print(f"[new_items] added {len(n_ids)} new files. Total: {col.count()}.")
    return col.count()
