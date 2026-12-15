"""应用配置：统一读取 AI_ 前缀的环境变量，敏感值只放 .env。"""

from pydantic_settings import BaseSettings, SettingsConfigDict

# 配置
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AI_", env_file=".env", extra="ignore")

    # 内部调用鉴权，必须与 Java 侧 app.ai.internal-token 完全一致
    internal_token: str = "change-me"

    # JD 向量召回按需开启。编码由本机 CPU 完成。
    vector_enabled: bool = False
    # 技能候选只辅助查询改写，可独立于 JD 检索开启。
    skill_vector_enabled: bool = False
    chroma_host: str = "127.0.0.1"
    chroma_port: int = 8002
    embedding_cache: str | None = None
    vector_min_similarity: float = 0.62

    # 通道：fake 返回假数据流（联调、不花钱）；deepseek 调用真实模型
    provider: str = "fake"

    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"

    # 备用通道（可选）：主通道失败且尚未输出内容时自动切换；需 OpenAI 兼容协议
    fallback_name: str = "fallback"
    fallback_api_key: str = ""
    fallback_base_url: str = "https://api.moonshot.cn/v1"
    fallback_model: str = "kimi-chat"

    # 单次模型请求超时（秒），需小于 Java 侧 stream-timeout
    request_timeout: float = 120.0

    # 建立连接超时（秒）：上游域名解析或握手卡住时尽快失败
    connect_timeout: float = 5.0

    # 首包与块间超时（秒）：上游连上了但不回数据时用它判定失败，避免干等整个 request_timeout
    first_token_timeout: float = 20.0

    # SDK 隐式重试次数；默认 0，把重试交给业务层，便于后续做降级切换
    max_retries: int = 0

    # 业务层尝试次数（含首次），2 表示失败后最多再试 1 次；已输出内容后不再重试
    max_attempts: int = 2

    # 熔断：同一通道连续失败多少次后进入冷却
    circuit_fail_threshold: int = 3

    # 熔断冷却时长（秒），期间跳过该通道，到期自动恢复尝试
    circuit_cooldown: float = 60.0

    # 上下文最多携带的历史消息条数
    max_history: int = 20


settings = Settings()
