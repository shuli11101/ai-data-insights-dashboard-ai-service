"""增量摘要的消息、请求和响应。"""

from typing import Literal

from pydantic import BaseModel, Field


class SummaryMessage(BaseModel):
    # 只允许普通对话消息，不能通过历史记录传入系统角色。
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8192, pattern=r"\S")


class JobSummaryRequest(BaseModel):
    # 首次没有旧摘要，长会话由调用方按时间顺序分批提交。
    previousSummary: str | None = Field(default=None, max_length=500)
    messages: list[SummaryMessage] = Field(min_length=1, max_length=10)


class JobSummaryResult(BaseModel):
    # 输出长度与下一次请求的旧摘要上限保持一致。
    summary: str = Field(max_length=500, pattern=r"\S")
