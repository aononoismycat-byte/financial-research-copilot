"""FastAPI application entry point."""

from __future__ import annotations

import logging
import time

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api.routes_agent import router as agent_router
from app.api.routes_documents import router as documents_router
from app.api.routes_documents import search_router
from app.api.schemas import HealthResponse
from app.config import get_settings
from app.services import get_db


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    for noisy in ("httpx", "httpcore", "openai._base_client"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)
    log = logging.getLogger("app")

    app = FastAPI(title=settings.app_name, version=__version__)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def access_log(request: Request, call_next):
        start = time.monotonic()
        response = await call_next(request)
        log.info("%s %s -> %s (%.0f ms)", request.method, request.url.path, response.status_code,
                 (time.monotonic() - start) * 1000)
        return response

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):  # pragma: no cover - last resort
        log.exception("unhandled error on %s", request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    @app.get("/api/health", response_model=HealthResponse, tags=["health"])
    def health() -> HealthResponse:
        ready = sum(1 for d in get_db().list_documents() if d["status"] == "ready")
        return HealthResponse(
            status="ok", version=__version__, llm_provider=settings.llm_provider,
            llm_model=settings.llm_model if settings.llm_provider != "extractive" else "none",
            embedding_provider=settings.embedding_provider,
            reranker_provider=settings.reranker_provider,
            documents_ready=ready,
        )

    app.include_router(documents_router)
    app.include_router(search_router)
    app.include_router(agent_router)

    # Documents stuck in "processing" after a crash/restart are marked failed so the UI never hangs.
    for d in get_db().list_documents():
        if d["status"] in {"pending", "processing"}:
            get_db().update_document(d["id"], status="failed", error="Interrupted by server restart; please reindex.")
    return app


app = create_app()
