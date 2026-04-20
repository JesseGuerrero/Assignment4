"""Retriever: embeds a query and returns top-k chunks from one or more collections."""
from typing import List, Union
import chromadb
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL, CHROMA_PATH, TOP_K, DISTANCE_METRIC

_model = None
_client = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def get_client() -> chromadb.PersistentClient:
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=CHROMA_PATH)
    return _client


def get_or_create_collection(name: str):
    return get_client().get_or_create_collection(
        name=name, metadata={"hnsw:space": DISTANCE_METRIC}
    )


def retrieve(query: str, collections: Union[str, List[str]], k: int = TOP_K):
    """Embed query and return top-k chunks across the given collection(s), sorted by distance."""
    if isinstance(collections, str):
        collections = [collections]

    q_emb = get_model().encode([query], normalize_embeddings=True).tolist()
    client = get_client()

    pooled = []
    for name in collections:
        col = client.get_collection(name)
        res = col.query(query_embeddings=q_emb, n_results=k)
        for i in range(len(res["ids"][0])):
            pooled.append({
                "id": res["ids"][0][i],
                "document": res["documents"][0][i],
                "metadata": res["metadatas"][0][i] or {},
                "distance": float(res["distances"][0][i]),
                "collection": name,
            })

    pooled.sort(key=lambda x: x["distance"])
    return pooled[:k]
