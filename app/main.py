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
from app.services.skill_vectors import skill_collection

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """接收请求前预热向量检索，复用正式查询的模型和连接缓存。"""
    # 两种检索共用 BGE，只要开启其中一种就预热一次。
    if settings.vector_enabled or settings.skill_vector_enabled:
        try:
            start = perf_counter()
            await asyncio.to_thread(encode, ["岗位检索"], query=True)
            logger.info("BGE 预热完成，耗时 %.2f 秒", perf_counter() - start)

        except Exception:
            logger.exception("BGE 预热失败，后续检索时重试")

    # 分开初始化已启用的集合，避免一个连接失败影响另一个。
    if settings.skill_vector_enabled:
        await warm_collection("技能", skill_collection)
    if settings.vector_enabled:
        await warm_collection("JD", collection)
    yield


async def warm_collection(name, connect):
    """在后台线程建立 Chroma 连接，失败时仍允许服务启动。"""
    try:
        start = perf_counter()
        await asyncio.to_thread(connect)
        logger.info("%s 集合初始化完成，耗时 %.2f 秒", name, perf_counter() - start)
    except Exception:
        logger.exception("%s 集合初始化失败，后续检索时重试", name)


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
