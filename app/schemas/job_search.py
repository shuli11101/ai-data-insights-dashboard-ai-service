"""岗位查询改写和向量检索的数据结构。"""

from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.summary import SummaryMessage


class JobRewriteRequest(BaseModel):
    # 兼容只发送 query 的单轮请求，历史不包含当前问题。
    query: str = Field(min_length=1, max_length=2048, pattern=r"\S")
    summary: str | None = Field(default=None, max_length=500)
    history: list[SummaryMessage] = Field(default_factory=list, max_length=30)


class JobRewriteResult(BaseModel):
    # 限制模型能返回的分类和关键词数量。
    intent: Literal["SEARCH", "CLARIFY", "OUT_OF_SCOPE"]
    keywords: list[str] = Field(max_length=6)
    # 普通查询没有分组，默认使用空列表。每个子列表代表一个必选条件。
    keywordGroups: list[list[str]] = Field(default_factory=list, max_length=6)
    rewrittenQuery: str = Field(max_length=2048)


# JD 向量检索的查询条件。
class JobVectorQuery(BaseModel):
    query: str = Field(min_length=1, max_length=2048)
    city: str | None = Field(default=None, max_length=50)
    candidateIds: list[int] | None = Field(default=None, max_length=5)
