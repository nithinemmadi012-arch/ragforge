"""FastAPI application factory.

Run locally:  uvicorn app.main:app --reload   (from the backend/ folder)
"""

from __future__ import annotations

import re
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api.v1.evaluation import router as eval_router
from app.api.v1.idp import router as idp_router
from app.api.v1.routes import router
from app.core.config import Settings, get_settings
from app.core.container import Container
from app.core.exceptions import RAGForgeError
from app.core.logging import configure_logging, get_logger, request_id_var
from app.domain.models import new_id

log = get_logger("app")


_SAFE_REQUEST_ID = re.compile(r"[A-Za-z0-9_.:-]{1,64}")
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        container = Container.build(settings)
        app.state.container = container
        available = {
            k: sum(1 for s in v if s["available"])
            for k, v in container.registry.catalogue(settings).items()
        }
        log.info(
            "%s %s started (profile=%s, db=%s)",
            settings.app_name,
            __version__,
            settings.deploy_profile.value,
            settings.resolved_database_url.split("://")[0],
        )
        log.info("Available components: %s", available)
        yield
        container.close()
        log.info("Shutdown complete")

    app = FastAPI(
        title="RAGForge API",
        version=__version__,
        description="Pick any parser, chunker, embedder, vector DB, retriever, reranker and LLM "
        "at runtime, then ingest documents and ask questions with citations.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_origin_regex=settings.cors_origin_regex,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        """Assigns a request id (logged on every line, echoed in a header) and
        logs one access line per request with its duration."""
        # Accept a caller's id only if it is safe to log and echo (no newlines etc.)
        supplied = request.headers.get("X-Request-ID", "")
        rid = supplied if _SAFE_REQUEST_ID.fullmatch(supplied) else new_id()[:12]
        token = request_id_var.set(rid)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("Unhandled error on %s %s", request.method, request.url.path)
            raise
        finally:
            elapsed = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = rid
        for header, value in SECURITY_HEADERS.items():
            response.headers.setdefault(header, value)
        level = 30 if response.status_code >= 500 else 20  # WARNING for 5xx, else INFO
        if request.url.path != "/api/v1/health":
            log.log(
                level,
                "%s %s -> %d (%.1f ms)",
                request.method,
                request.url.path,
                response.status_code,
                elapsed,
            )
        request_id_var.reset(token)
        return response

    @app.exception_handler(RAGForgeError)
    async def domain_error(request: Request, exc: RAGForgeError) -> JSONResponse:
        if exc.status_code >= 500:
            log.error("%s: %s", type(exc).__name__, exc.message)
        else:
            log.info("%s: %s", type(exc).__name__, exc.message)
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": type(exc).__name__,
                "message": exc.message,
                "details": exc.details,
                "request_id": request_id_var.get(),
            },
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = _json_safe_errors(exc.errors())
        first = errors[0] if errors else {}
        where = ".".join(str(p) for p in first.get("loc", ()) if p != "body")
        message = first.get("msg", "Invalid request")
        return JSONResponse(
            status_code=422,
            content={
                "error": "ValidationError",
                "message": f"{where}: {message}" if where else message,
                "details": {"errors": errors},
                "request_id": request_id_var.get(),
            },
        )

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        log.exception("Unexpected error")
        return JSONResponse(
            status_code=500,
            content={
                "error": "InternalServerError",
                "message": "An unexpected error occurred",
                "details": {},
                "request_id": request_id_var.get(),
            },
        )

    app.include_router(router)
    app.include_router(eval_router)
    app.include_router(idp_router)
    return app


def _json_safe_errors(errors: Sequence[Any]) -> list[dict[str, Any]]:
    """Pydantic puts the raw exception in ``ctx`` when a custom validator raises
    (e.g. ``{"error": ValueError(...)}``). That isn't JSON, so stringify ``ctx``."""
    safe: list[dict[str, Any]] = []
    for err in errors:
        item = dict(err)
        if isinstance(item.get("ctx"), dict):
            item["ctx"] = {
                k: v if isinstance(v, str | int | float | bool) else str(v)
                for k, v in item["ctx"].items()
            }
        item.pop("url", None)
        safe.append(item)
    return safe


app = create_app()
