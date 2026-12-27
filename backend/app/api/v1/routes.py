"""HTTP routes (v1). Thin: validate input, call a service, shape the output."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from typing import Any

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile, status
from fastapi.concurrency import iterate_in_threadpool, run_in_threadpool
from fastapi.responses import StreamingResponse

from app import __version__
from app.api.deps import get_container
from app.api.schemas import CreateCollectionRequest, HealthResponse, QueryLogEntry, QueryRequest
from app.components.base import ComponentKind
from app.components.llms.llms import OllamaLLM
from app.core.container import Container
from app.core.exceptions import InvalidInputError, RAGForgeError
from app.domain.models import (
    Answer,
    Collection,
    ComponentChoice,
    DocumentRecord,
    Job,
    QueryOptions,
)
from app.services.ingestion import UploadedFile

router = APIRouter(prefix="/api/v1")


# --------------------------------------------------------------------------- meta


@router.get("/health", response_model=HealthResponse, tags=["meta"])
def health(c: Container = Depends(get_container)) -> HealthResponse:
    catalogue = c.registry.catalogue(c.settings)
    return HealthResponse(
        status="ok",
        app=c.settings.app_name,
        version=__version__,
        profile=c.settings.deploy_profile.value,
        components={
            kind: sum(1 for s in specs if s["available"]) for kind, specs in catalogue.items()
        },
    )


@router.get("/components", tags=["components"])
def list_components(
    kind: ComponentKind | None = None, c: Container = Depends(get_container)
) -> dict[str, list[dict[str, Any]]]:
    """Every registered component grouped by stage, with availability and a
    JSON schema of its parameters. The frontend renders its dropdowns from this."""
    catalogue = c.registry.catalogue(c.settings)
    return {kind.value: catalogue[kind.value]} if kind else catalogue


@router.get("/components/llm/ollama/models", tags=["components"])
def ollama_models(c: Container = Depends(get_container)) -> dict[str, list[str]]:
    """Models pulled into the local Ollama server (empty if it is not running)."""
    return {"models": OllamaLLM(settings=c.settings).list_models()}


# --------------------------------------------------------------------------- parser lab


@router.post("/parse", tags=["parser-lab"])
async def parse_compare(
    file: UploadFile = File(...),
    parsers: str = Form("pymupdf", description="Comma-separated parser names"),
    params: str = Form("{}", description='Optional JSON: {"pymupdf": {"ocr_fallback": false}}'),
    c: Container = Depends(get_container),
) -> dict[str, Any]:
    """Run one file through several parsers and return each one's output and timing."""
    try:
        overrides = json.loads(params or "{}")
    except json.JSONDecodeError as exc:
        raise InvalidInputError("'params' must be valid JSON") from exc
    if not isinstance(overrides, dict):
        raise InvalidInputError("'params' must be a JSON object keyed by parser name")
    names = [n.strip() for n in parsers.split(",") if n.strip()]
    choices = [ComponentChoice(name=n, params=overrides.get(n, {})) for n in names]
    data = await file.read(c.settings.max_upload_bytes + 1)
    return await run_in_threadpool(c.parsing.compare, file.filename or "upload", data, choices)


# --------------------------------------------------------------------------- collections


@router.post(
    "/collections",
    response_model=Collection,
    status_code=status.HTTP_201_CREATED,
    tags=["collections"],
)
async def create_collection(
    body: CreateCollectionRequest, c: Container = Depends(get_container)
) -> Collection:
    # may load an embedding model, so run off the event loop
    return await run_in_threadpool(c.collections.create, body.name, body.config, body.description)


@router.get("/collections", response_model=list[Collection], tags=["collections"])
def list_collections(c: Container = Depends(get_container)) -> list[Collection]:
    return c.collections.list()


@router.get("/collections/{collection_id}", response_model=Collection, tags=["collections"])
def get_collection(collection_id: str, c: Container = Depends(get_container)) -> Collection:
    return c.collections.get(collection_id)


@router.delete(
    "/collections/{collection_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["collections"]
)
def delete_collection(collection_id: str, c: Container = Depends(get_container)) -> None:
    c.collections.delete(collection_id)


# --------------------------------------------------------------------------- documents


@router.post(
    "/collections/{collection_id}/documents",
    response_model=list[Job],
    status_code=status.HTTP_202_ACCEPTED,
    tags=["documents"],
)
async def upload_documents(
    collection_id: str, files: list[UploadFile] = File(...), c: Container = Depends(get_container)
) -> list[Job]:
    """Upload one or more files. Each becomes a background ingestion job;
    follow it with ``GET /jobs/{id}`` or the ``/jobs/{id}/events`` SSE stream."""
    if not files:
        raise InvalidInputError("No files were uploaded")
    if len(files) > c.settings.max_upload_files:
        raise InvalidInputError(
            f"{len(files)} files in one upload; the limit is {c.settings.max_upload_files}"
        )
    limit = c.settings.max_upload_bytes
    uploads = []
    for f in files:
        data = await f.read(limit + 1)  # never buffer more than limit + 1 bytes
        uploads.append(UploadedFile(filename=f.filename or "upload", data=data))
    return await run_in_threadpool(c.ingestion.upload, collection_id, uploads)


@router.get(
    "/collections/{collection_id}/documents",
    response_model=list[DocumentRecord],
    tags=["documents"],
)
def list_documents(
    collection_id: str, c: Container = Depends(get_container)
) -> list[DocumentRecord]:
    c.collections.get(collection_id)
    return c.documents_repo.list_for_collection(collection_id)


@router.delete(
    "/collections/{collection_id}/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["documents"],
)
def delete_document(
    collection_id: str, document_id: str, c: Container = Depends(get_container)
) -> None:
    c.ingestion.delete_document(collection_id, document_id)


# --------------------------------------------------------------------------- jobs


@router.get("/jobs/{job_id}", response_model=Job, tags=["jobs"])
def get_job(job_id: str, c: Container = Depends(get_container)) -> Job:
    return c.jobs_repo.get(job_id)


@router.get("/jobs/{job_id}/events", tags=["jobs"])
async def job_events(job_id: str, c: Container = Depends(get_container)) -> StreamingResponse:
    """Server-Sent Events: pushes the job state whenever it changes, until it finishes."""
    c.jobs_repo.get(job_id)  # 404 before opening the stream

    async def events() -> AsyncIterator[str]:
        last = None
        while True:
            job = await run_in_threadpool(c.jobs_repo.get, job_id)
            payload = job.model_dump_json()
            if payload != last:
                last = payload
                yield sse("job", payload)
            if job.finished:
                break
            await asyncio.sleep(0.4)

    return StreamingResponse(events(), media_type="text/event-stream", headers=SSE_HEADERS)


# --------------------------------------------------------------------------- query


@router.post("/collections/{collection_id}/query", response_model=Answer, tags=["query"])
async def query(
    collection_id: str, body: QueryRequest, c: Container = Depends(get_container)
) -> Answer:
    options = QueryOptions.model_validate(body.model_dump(exclude={"question"}))
    return await run_in_threadpool(c.query.ask, collection_id, body.question, options)


@router.post("/collections/{collection_id}/query/stream", tags=["query"])
async def query_stream(
    collection_id: str, body: QueryRequest, c: Container = Depends(get_container)
) -> StreamingResponse:
    """SSE stream: ``retrieved`` -> ``reranked`` -> many ``token`` -> ``done``
    (or ``error``). Lets the UI show sources before the answer finishes."""
    options = QueryOptions.model_validate(body.model_dump(exclude={"question"}))
    c.collections.get(collection_id)

    def produce() -> Iterator[str]:
        try:
            for event in c.query.stream(collection_id, body.question, options):
                if event.type == "token":
                    yield sse("token", json.dumps({"text": event.data}))
                elif event.type in ("retrieved", "reranked"):
                    yield sse(
                        event.type,
                        json.dumps([item.model_dump(mode="json") for item in event.data]),
                    )
                elif event.type == "done":
                    yield sse("done", event.data.model_dump_json())
        except RAGForgeError as exc:
            yield sse(
                "error",
                json.dumps(
                    {"error": type(exc).__name__, "message": exc.message, "details": exc.details}
                ),
            )
        except Exception as exc:  # stream already started: report instead of a 500
            yield sse("error", json.dumps({"error": type(exc).__name__, "message": str(exc)}))

    return StreamingResponse(
        iterate_in_threadpool(produce()), media_type="text/event-stream", headers=SSE_HEADERS
    )


@router.get(
    "/collections/{collection_id}/queries", response_model=list[QueryLogEntry], tags=["query"]
)
def query_history(
    collection_id: str, limit: int = Query(50, ge=1, le=500), c: Container = Depends(get_container)
) -> list[dict[str, Any]]:
    c.collections.get(collection_id)
    return c.query_logs.recent(collection_id, limit)


# --------------------------------------------------------------------------- helpers

SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


def sse(event: str, data: str) -> str:
    return f"event: {event}\ndata: {data}\n\n"
