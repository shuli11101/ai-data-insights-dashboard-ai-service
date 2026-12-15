"""按口语问题检索标准技能，关联标签仅参与向量匹配。"""

from functools import lru_cache

from app.core.config import settings
from app.services.job_vectors import encode

# 技能与 JD 分开存放，使用相同的 BGE 模型和余弦距离。
SKILL_COLLECTION = "skill_bge_small_zh_v1"


@lru_cache(maxsize=1)
def skill_collection():
    """连接配置中的 Chroma 服务，首次运行时创建技能集合。"""
    import chromadb

    client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
    return client.get_or_create_collection(
        name=SKILL_COLLECTION, embedding_function=None, configuration={"hnsw": {"space": "cosine"}}
    )


def search_skills(query: str) -> list[dict]:
    """按相似度返回最多十个候选技能，供岗位查询改写参考。"""
    # 空问题或空集合无需加载模型。
    query = query.strip()
    if not query:
        return []
    index = skill_collection()
    count = index.count()
    if not count:
        return []

    # 只查一个问题，取第一组结果。技能阈值需单独校准。
    hits = index.query(
        query_embeddings=encode([query], query=True),
        n_results=min(10, count),
        include=["metadatas", "distances"],
    )
    results = []
    for code, metadata, distance in zip(
        hits["ids"][0], hits["metadatas"][0], hits["distances"][0], strict=True
    ):
        results.append({"code": code, "name": metadata["name"], "similarity": 1 - distance})
    return results
