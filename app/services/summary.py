"""岗位会话的增量摘要生成。"""

import logging

from pydantic import ValidationError

from app.schemas.summary import JobSummaryRequest, JobSummaryResult
from app.services.errors import InvalidModelOutput, ModelUnavailable
from app.services.llm import complete_chat

logger = logging.getLogger(__name__)


async def generate_summary(req: JobSummaryRequest) -> JobSummaryResult:
    """合并旧摘要与新增历史，校验模型返回的摘要。"""
    # 整批作为一份资料提交，避免聊天窗口裁剪掉批次开头的消息。
    messages = [{"role": "user", "content": req.model_dump_json()}]
    try:
        content = await complete_chat(messages, "jobSummary")
    except Exception as exc:
        logger.warning("岗位摘要生成失败：%s", type(exc).__name__)
        raise ModelUnavailable("Job summary unavailable") from exc

    # 模型输出无效时返回错误，避免调用方用错误内容覆盖旧摘要。
    try:
        return JobSummaryResult.model_validate_json(content)
    except ValidationError:
        raise InvalidModelOutput("Invalid job summary response") from None
