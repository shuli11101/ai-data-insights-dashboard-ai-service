"""用本地 BGE 编码，在 Chroma 中检索并去重 JD 原文片段。"""

from functools import lru_cache
from threading import Lock

from app.core.config import settings

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
COLLECTION_NAME = "jd_bge_small_zh_v15_chunks_v1"
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
_model_lock = Lock()


@lru_cache(maxsize=1)
def _embedding_model():
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=MODEL_NAME, cache_dir=settings.embedding_cache, threads=2)


def encode(texts: list[str], *, query: bool = False) -> list[list[float]]:
    """首次调用加载模型。查询加检索指令，JD 保留原文。"""
    inputs = [QUERY_PREFIX + text for text in texts] if query else texts
    with _model_lock:
        return [vector.tolist() for vector in _embedding_model().embed(inputs, batch_size=32)]


@lru_cache(maxsize=1)
def collection():
    import chromadb

    client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
    return client.get_or_create_collection(
        name=COLLECTION_NAME, embedding_function=None, configuration={"hnsw": {"space": "cosine"}}
    )


def search_jobs(query: str, city: str | None, candidate_ids: list[int] | None) -> list[dict]:
    """先按城市和候选范围过滤，再保留每个岗位距离最近的片段。"""
    if candidate_ids == []:
        return []
    index = collection()
    count = index.count()
    if not count:
        return []
    filters = []
    if city:
        filters.append({"city": city})
    if candidate_ids is not None:
        filters.append({"jobId": {"$in": candidate_ids}})
    where = {"$and": filters} if len(filters) > 1 else next(iter(filters), None)
    hits = index.query(
        query_embeddings=encode([query], query=True), n_results=min(30, count), where=where,
        include=["metadatas", "documents", "distances"],
    )
    results = {}
    for metadata, document, distance in zip(
        hits["metadatas"][0], hits["documents"][0], hits["distances"][0], strict=True
    ):
        similarity = 1 - distance
        if similarity >= settings.vector_min_similarity:
            job_id = metadata["jobId"]
            results.setdefault(job_id, {"jobId": job_id, "excerpt": document, "similarity": similarity})
        if len(results) == 5:
            break
    return list(results.values())
