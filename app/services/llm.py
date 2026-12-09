"""模型调用：DeepSeek（OpenAI 兼容协议）+ 联调用的假数据流。

本服务无状态，不读写数据库；会话与消息全部由 Java 侧维护。
"""

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    BadRequestError,
    RateLimitError,
    UnprocessableEntityError,
)

from app.core.config import settings
from app.prompts import meta

logger = logging.getLogger(__name__)

# 通道列表只在首次使用时打一次日志，便于确认备用通道是否生效
_logged_channels = False

FAKE_REPLY = (
    "（联调模式）我已经收到你的问题。这里返回的是模拟数据，"
    "用于验证 Java 到 FastAPI 的流式链路是否正常。"
)


@dataclass(frozen=True)
class Channel:
    """一个上游模型通道；备用通道需与主通道同为 OpenAI 兼容协议。"""

    name: str
    api_key: str
    base_url: str
    model: str


def _channels() -> list[Channel]:
    """按优先级返回可用通道：主通道 + 三项配置齐全时的备用通道。"""
    global _logged_channels
    channels = [
        Channel(
            "deepseek",
            settings.deepseek_api_key,
            settings.deepseek_base_url,
            settings.deepseek_model,
        )
    ]
    if settings.fallback_api_key and settings.fallback_base_url and settings.fallback_model:
        channels.append(
            Channel(
                settings.fallback_name,
                settings.fallback_api_key,
                settings.fallback_base_url,
                settings.fallback_model,
            )
        )
    if not _logged_channels:
        logger.info("模型通道（按优先级）: %s", ", ".join(c.name for c in channels))
        _logged_channels = True
    return channels


# 每个通道一个客户端，避免重复建连
_clients: dict[str, AsyncOpenAI] = {}


def _client_for(channel: Channel) -> AsyncOpenAI:
    """按通道懒加载客户端；缺 key 时直接报错，由上层决定是否换下一通道。"""
    client = _clients.get(channel.name)
    if client is None:
        if not channel.api_key:
            raise RuntimeError(f"通道 {channel.name} 缺少 API Key")
        client = AsyncOpenAI(
            api_key=channel.api_key,
            base_url=channel.base_url,
            # 拆分超时：连接慢或首包不回都尽快失败，不干等整个 request_timeout
            timeout=httpx.Timeout(
                settings.request_timeout,
                connect=settings.connect_timeout,
                read=settings.first_token_timeout,
                write=settings.request_timeout,
                pool=settings.connect_timeout,
            ),
            # 不在 SDK 内部隐式重试，避免等待被放大；重试由业务层显式控制
            max_retries=settings.max_retries,
        )
        _clients[channel.name] = client
    return client


# 熔断状态：通道名 -> 连续失败次数 / 冷却截止时间（monotonic 秒）
_fail_streak: dict[str, int] = {}
_open_until: dict[str, float] = {}


def _is_open(channel: Channel) -> bool:
    """通道是否处于熔断冷却中；到期自动恢复并清零计数。"""
    until = _open_until.get(channel.name)
    if until is None:
        return False
    if time.monotonic() < until:
        return True
    _fail_streak.pop(channel.name, None)
    _open_until.pop(channel.name, None)
    logger.warning("通道 %s 冷却结束，恢复尝试", channel.name)
    return False


def _record_success(channel: Channel) -> None:
    _fail_streak.pop(channel.name, None)
    _open_until.pop(channel.name, None)


def _record_failure(channel: Channel) -> None:
    """未输出内容前的失败才会计入，避免中途抖动误熔断。"""
    streak = _fail_streak.get(channel.name, 0) + 1
    _fail_streak[channel.name] = streak
    threshold = max(1, settings.circuit_fail_threshold)
    if streak < threshold:
        return
    cooldown = max(1.0, settings.circuit_cooldown)
    _open_until[channel.name] = time.monotonic() + cooldown
    logger.warning("通道 %s 连续失败 %d 次，熔断 %.0fs", channel.name, streak, cooldown)


def _usable_channels() -> list[Channel]:
    """过滤未配置与熔断冷却中的通道。"""
    usable: list[Channel] = []
    for channel in _channels():
        if not channel.api_key:
            logger.warning("通道 %s 未配置 API Key，跳过", channel.name)
            continue
        if _is_open(channel):
            logger.warning("通道 %s 熔断冷却中，跳过", channel.name)
            continue
        usable.append(channel)
    return usable

# 裁剪消息，最近聊天中只保留若干条
def _trim(messages: list[dict]) -> list[dict]:
    """只保留最近若干条消息，system 提示始终保留，避免超出上下文窗口。"""
    if len(messages) <= settings.max_history:
        return messages
    system = [m for m in messages if m["role"] == "system"][:1]
    return system + messages[-settings.max_history:]

# 按场景注入系统提示词
# 上游已带 system 时让位，保留 Java 侧紧急覆盖能力
def _prepare(messages: list[dict], scene: str | None) -> list[dict]:
    """返回可发给模型的消息：缺 system 时按 scene 补上，然后再裁剪历史。"""
    if any(m.get("role") == "system" for m in messages):
        logger.debug("上游已带 system，跳过注入 scene=%s", scene)
        return _trim(messages)

    text, label = meta(scene)
    logger.debug("注入系统提示词 scene=%s prompt=%s", scene, label)
    return _trim([{"role": "system", "content": text}, *messages])

# 可重试的上游状态码：5xx 属上游临时故障，4xx 多为配置或余额问题，重试无意义
_RETRYABLE_STATUS = {500, 502, 503, 504}


def _should_retry(exc: Exception) -> bool:
    """判断异常是否值得在同一通道上重试一次。"""
    if isinstance(exc, (RateLimitError, APIConnectionError, APITimeoutError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in _RETRYABLE_STATUS
    return False


def _should_switch(exc: Exception) -> bool:
    """判断是否值得换下一个通道：请求本身参数错误时换家也一样错。"""
    return not isinstance(exc, (BadRequestError, UnprocessableEntityError))


def _retry_delay(exc: Exception) -> float:
    """429 通常是瞬时并发限制，退避稍长；连接类失败多为抖动，快速重试即可。"""
    return 1.0 if isinstance(exc, RateLimitError) else 0.3


# 单次流式请求
async def _stream_once(messages: list[dict], channel: Channel) -> AsyncIterator[str]:
    """通过指定通道执行一次流式调用，逐段产出文本增量。"""
    stream = await _client_for(channel).chat.completions.create(
        model=channel.model,
        messages=messages,  # type: ignore[arg-type]
        stream=True,
        temperature=0.7,
    )
    async for chunk in stream:
        if not chunk.choices:
            continue
        text = chunk.choices[0].delta.content
        if text:
            yield text


# 聊天流式输出
async def stream_chat(messages: list[dict], scene: str | None = None) -> AsyncIterator[str]:
    """逐段产出模型输出的文本增量。"""
    messages = _prepare(messages, scene)

    if settings.provider == "fake":
        for ch in FAKE_REPLY:
            await asyncio.sleep(0.01)
            yield ch
        return

    # 只在「还没向前端吐出任何内容」时允许重试或换通道：已输出的部分无法收回，重来会导致文本重复
    attempts = max(1, settings.max_attempts)
    has_yielded = False
    last_exc: Exception | None = None
    started = time.monotonic()
    first_token_ms: int | None = None
    total_chars = 0

    channels = _usable_channels()
    if not channels:
        raise RuntimeError("所有模型通道均不可用（未配置或熔断冷却中），请稍后重试")

    for channel in channels:
        for attempt in range(1, attempts + 1):
            attempt_started = time.monotonic()
            try:
                async for delta in _stream_once(messages, channel):
                    if first_token_ms is None:
                        first_token_ms = int((time.monotonic() - started) * 1000)
                        logger.info("首包到达 provider=%s first_token_ms=%d", channel.name, first_token_ms)
                    has_yielded = True
                    total_chars += len(delta)
                    yield delta
                _record_success(channel)
                logger.info(
                    "对话流完成 provider=%s chars=%d first_token_ms=%s elapsed_ms=%d",
                    channel.name, total_chars, first_token_ms,
                    int((time.monotonic() - started) * 1000),
                )
                return
            except Exception as exc:
                last_exc = exc
                elapsed_ms = int((time.monotonic() - attempt_started) * 1000)
                # 已经输出过内容，既不能重试也不能换通道；这类中断也不计入熔断
                if has_yielded:
                    raise
                if not _should_switch(exc):
                    raise
                _record_failure(channel)
                if attempt < attempts and _should_retry(exc):
                    delay = _retry_delay(exc)
                    logger.warning(
                        "通道 %s 调用失败（%dms），%.1fs 后重试（第 %d/%d 次）: %s",
                        channel.name, elapsed_ms, delay, attempt, attempts - 1, exc,
                    )
                    await asyncio.sleep(delay)
                    continue
                # 本通道重试用尽或不可重试：换下一个通道，由外层继续
                logger.warning("通道 %s 失败（%dms），尝试下一通道: %s", channel.name, elapsed_ms, exc)
                break

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("没有可用的模型通道，请检查 AI_DEEPSEEK_API_KEY 等配置")

# 聊天同步输出
async def complete_chat(messages: list[dict], scene: str | None = None) -> str:
    """一次性返回完整文本，用于报告类同步接口。"""
    messages = _prepare(messages, scene)

    if settings.provider == "fake":
        return "（联调模式）这是一份模拟的报告内容，用于验证同步接口链路。"

    resp = None
    attempts = max(1, settings.max_attempts)
    last_exc: Exception | None = None
    started = time.monotonic()
    channels = _usable_channels()
    if not channels:
        raise RuntimeError("所有模型通道均不可用（未配置或熔断冷却中），请稍后重试")

    for channel in channels:
        for attempt in range(1, attempts + 1):
            attempt_started = time.monotonic()
            try:
                resp = await _client_for(channel).chat.completions.create(
                    model=channel.model,
                    messages=messages,  # type: ignore[arg-type]
                    temperature=0.3,
                    stream=False,
                )
                content = resp.choices[0].message.content or ""
                _record_success(channel)
                logger.info(
                    "报告生成完成 provider=%s chars=%d elapsed_ms=%d",
                    channel.name, len(content), int((time.monotonic() - started) * 1000),
                )
                break
            except Exception as exc:
                last_exc = exc
                elapsed_ms = int((time.monotonic() - attempt_started) * 1000)
                if not _should_switch(exc):
                    raise
                _record_failure(channel)
                if attempt < attempts and _should_retry(exc):
                    delay = _retry_delay(exc)
                    logger.warning(
                        "通道 %s 调用失败（%dms），%.1fs 后重试（第 %d/%d 次）: %s",
                        channel.name, elapsed_ms, delay, attempt, attempts - 1, exc,
                    )
                    await asyncio.sleep(delay)
                    continue
                logger.warning("通道 %s 失败（%dms），尝试下一通道: %s", channel.name, elapsed_ms, exc)
                break
        if resp is not None:
            break

    if resp is None:
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("没有可用的模型通道，请检查 AI_DEEPSEEK_API_KEY 等配置")
    return resp.choices[0].message.content or ""