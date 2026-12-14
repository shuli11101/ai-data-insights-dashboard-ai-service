"""FastAPI 入口。

启动：uvicorn app.main:app --host 127.0.0.1 --port 8000
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI

from app.api.internal import router as internal_router
from app.core.config import settings
from app.services.job_vectors import collection, encode

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """接收请求前预热向量检索，复用正式查询的模型和连接缓存。"""
    if settings.vector_enabled:
        try:
            start = perf_counter()
            await asyncio.to_thread(encode, ["岗位检索"], query=True)
            logger.info("BGE 预热完成，耗时 %.2f 秒", perf_counter() - start)

            # 提前建立客户端连接，空索引也可以正常启动。
            start = perf_counter()
            await asyncio.to_thread(collection)
            logger.info("Chroma 初始化完成，耗时 %.2f 秒", perf_counter() - start)
        except Exception:
            logger.exception("向量预热失败，继续启动，后续检索时重试")
    yield


app = FastAPI(
    title="AI Data Insights AI Service",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(internal_router)


@app.get("/healthz", tags=["ops"])
async def healthz() -> dict:
    """供 Java 侧与容器探活使用。"""
    return {"status": "ok", "provider": settings.provider}
