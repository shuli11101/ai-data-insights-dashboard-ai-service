"""岗位查询改写和向量检索的数据结构。"""

from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.summary import SummaryMessage


class JobRewriteRequest(BaseModel):
    # 兼容只发送 query 的单轮请求，历史不包含当前问题。
    query: str = Field(min_length=1, max_length=2048, pattern=r"\S")
    summary: str | None = Field(default=None, max_length=500)
    history: list[SummaryMessage] = Field(default_factory=list, max_length=30)


# 普通查询和回顾推荐共用同一组筛选条件。
class JobFilters(BaseModel):
    requirements: list[str] = Field(default_factory=list, max_length=15)
    preferences: list[str] = Field(default_factory=list, max_length=15)
    exclusions: list[str] = Field(default_factory=list, max_length=15)


# 回顾额外保留目标方向、城市和推荐意愿。
class JobReview(JobFilters):
    directions: list[str] = Field(default_factory=list, max_length=10)
    cities: list[str] = Field(default_factory=list, max_length=10)
    # 只有本轮明确要求推荐时，后续步骤才需要检索。
    recommend: bool = Field(default=False, strict=True)


class JobRewriteResult(BaseModel):
    # REVIEW 表示回顾当前会话，沿用非搜索意图的空检索条件。
    intent: Literal["SEARCH", "CLARIFY", "OUT_OF_SCOPE", "REVIEW"]
    keywords: list[str] = Field(max_length=6)
    # 普通查询没有分组，默认使用空列表。每个子列表代表一个必选条件。
    keywordGroups: list[list[str]] = Field(default_factory=list, max_length=6)
    rewrittenQuery: str = Field(max_length=2048)
    review: JobReview | None = None
    filters: JobFilters | None = None


# JD 向量检索的查询条件。
class JobVectorQuery(BaseModel):
    query: str = Field(min_length=1, max_length=2048)
    city: str | None = Field(default=None, max_length=50)
    candidateIds: list[int] | None = Field(default=None, max_length=5)
