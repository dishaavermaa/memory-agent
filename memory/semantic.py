import uuid
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
import os

_client = None
_ef = None


def _get_client():
    global _client, _ef
    if _client is None:
        _client = chromadb.PersistentClient(path="data/chroma")
        _ef = OpenAIEmbeddingFunction(
            api_key=os.environ["OPENAI_API_KEY"],
            model_name="text-embedding-3-small"
        )
    return _client, _ef


def get_collection(user_id: str):
    client, ef = _get_client()
    return client.get_or_create_collection(
        name=f"user_{user_id}",
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"}
    )


def save_fact(user_id: str, fact: str, metadata: dict = {}):
    col = get_collection(user_id)
    fact_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, fact))
    meta = {
        "source": "consolidation",
        "created_at": __import__("datetime").datetime.utcnow().isoformat(),
        **metadata
    }
    existing = col.get(ids=[fact_id])
    if existing["ids"]:
        col.update(ids=[fact_id], documents=[fact], metadatas=[meta])
    else:
        col.add(documents=[fact], ids=[fact_id], metadatas=[meta])
    return fact_id


def retrieve_relevant(user_id: str, query: str, top_k: int = 5) -> list[dict]:
    col = get_collection(user_id)
    count = col.count()
    if count == 0:
        return []
    results = col.query(
        query_texts=[query],
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"]
    )
    out = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        out.append({
            "fact": doc,
            "score": round(1 - dist, 3),
            "meta": meta
        })
    return out


def get_all_facts(user_id: str) -> list[dict]:
    col = get_collection(user_id)
    if col.count() == 0:
        return []
    results = col.get(include=["documents", "metadatas"])
    return [
        {"fact": d, "meta": m}
        for d, m in zip(results["documents"], results["metadatas"])
    ]


def delete_fact(user_id: str, fact_id: str):
    col = get_collection(user_id)
    col.delete(ids=[fact_id])


def fact_count(user_id: str) -> int:
    return get_collection(user_id).count()
