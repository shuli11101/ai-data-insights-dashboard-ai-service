"""岗位查询改写、候选技能筛选和 JD 检索。"""

import asyncio
import json
import logging

from pydantic import ValidationError

from app.core.config import settings
from app.schemas.job_search import JobRewriteRequest, JobRewriteResult, JobVectorQuery
from app.services.errors import InvalidModelOutput, ModelUnavailable
from app.services.llm import complete_chat
from app.services.job_vectors import search_jobs
from app.services.skill_vectors import search_skills

logger = logging.getLogger(__name__)


def _is_follow_up(text: str) -> bool:
    """用短句和承接词识别可能省略岗位方向的追问。"""
    text = text.strip().rstrip("？?。！!")
    if len(text) > 20 or text.startswith(("换个话题", "改找", "不找", "我想找")):
        return False
    return text.endswith(("的", "呢", "以上", "以下")) or text.startswith(
        ("那", "这个", "这种", "还有", "只要", "最好", "换成", "不考虑")
    )


def _skill_query(req: JobRewriteRequest) -> str:
    """只为短追问补充检索线索，独立问题直接使用原话。"""
    query = req.query.strip()
    if not _is_follow_up(query):
        return query

    # 倒序找最近的用户需求，避免将助手推荐或连续的短追问当作岗位方向。
    for message in reversed(req.history):
        if message.role != "user":
            continue
        previous = message.content.strip()
        if not _is_follow_up(previous):
            return f"{query} {previous[:300]}"

    # 窗口中没有完整需求时再参考摘要，当前问题放在前面避免被截断。
    if req.summary and req.summary.strip():
        return f"{query} {req.summary.strip()}"
    return query


async def _candidate_names(query: str) -> list[str]:
    """技能检索失败时仅跳过候选，不丢失会话上下文。"""
    if not settings.skill_vector_enabled:
        return []

    # 在后台线程执行同步检索，最多等待两秒，给模型改写留出时间。
    try:
        hits = await asyncio.wait_for(asyncio.to_thread(search_skills, query), timeout=2)
        names = [hit["name"] for hit in hits]
    except Exception as exc:
        logger.warning("技能召回失败，使用原问题改写：%s", type(exc).__name__)
        return []

    # 分开传递原话与候选，避免把召回结果当作用户的必选条件。
    logger.info("岗位改写召回 %d 个候选技能", len(names))
    return names


async def _rewrite_input(req: JobRewriteRequest) -> str:
    """将摘要、最近历史和候选技能作为独立字段交给模型。"""
    query = req.query.strip()
    # 只改变 BGE 的输入，传给大模型的 query 始终保留用户原话。
    names = await _candidate_names(_skill_query(req))
    if not req.summary and not req.history and not names:
        return query
    payload = req.model_dump(exclude_none=True, exclude_defaults=True)
    payload["query"] = query
    if names:
        payload["candidateSkills"] = names
    return json.dumps(payload, ensure_ascii=False)


async def rewrite_query(req: JobRewriteRequest) -> JobRewriteResult:
    """生成改写结果，校验意图与必选条件分组。"""
    messages = [{"role": "user", "content": await _rewrite_input(req)}]
    try:
        content = await complete_chat(messages, "jobSearchRewrite")
    except Exception:
        logger.exception("岗位查询改写服务调用失败")
        raise ModelUnavailable("Job rewrite unavailable")

    # 把模型返回的 JSON 字符串转成对象，校验失败时交给调用方回退。
    try:
        result = JobRewriteResult.model_validate_json(content)
    except ValidationError:
        raise InvalidModelOutput("Invalid job rewrite response")

    # 没有历史依据时丢弃模型推测的画像，普通检索也不携带回顾数据。
    has_history = bool((req.summary or "").strip()) or any(m.role == "user" for m in req.history)
    if result.intent != "REVIEW" or not has_history:
        result.review = None

    # 回顾、问候和待澄清的问题都不直接携带 SQL 检索条件。
    if result.intent != "SEARCH":
        result.filters = None
        result.keywords = []
        result.keywordGroups = []
        result.rewrittenQuery = ""
        return result

    # 分组必须至少有两个条件，每组包含原词和最多两个同义词。
    if result.keywordGroups:
        if len(result.keywordGroups) < 2:
            raise InvalidModelOutput("Expected multiple keyword groups")
        for group in result.keywordGroups:
            if not 1 <= len(group) <= 3 or any(not word.strip() for word in group):
                raise InvalidModelOutput("Invalid keyword group")
        # 避免下游把多个必选条件当成普通任选词。
        result.keywords = []

    if not result.rewrittenQuery.strip():
        result.rewrittenQuery = req.query.strip()
    return result


def vector_hits(req: JobVectorQuery) -> dict:
    """按配置检索 JD 片段，关闭时返回空结果。"""
    if not settings.vector_enabled:
        return {"hits": []}
    try:
        return {"hits": search_jobs(req.query, req.city, req.candidateIds)}
    except Exception:
        logger.exception("JD 向量检索失败")
        raise ModelUnavailable("JD vector search unavailable")
