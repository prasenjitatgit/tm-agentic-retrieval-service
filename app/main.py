"""FastAPI application factory and ASGI entrypoint."""
from __future__ import annotations

import logging

from fastapi import FastAPI

from app.api.middleware import CorrelationMiddleware
from app.api.routes import router
from app.core.logging import configure_logging

_log = logging.getLogger(__name__)


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    configure_logging()
    app = FastAPI(
        title="tm-agentic-retrieval-service",
        version="0.1.0",
        description=(
            "Resilient Hybrid-Search RAG retrieval pipeline "
            "(FastAPI + LangGraph + pgvector)."
        ),
    )

    app.add_middleware(CorrelationMiddleware)
    app.include_router(router)

    @app.on_event("startup")
    def _startup() -> None:  # pragma: no cover - simple log
        _log.info("application_started")

    return app


app = create_app()
