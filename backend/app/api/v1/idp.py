"""Document AI routes: classify a document and extract typed fields from it."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import ValidationError

from app.api.deps import get_container
from app.core.container import Container
from app.core.exceptions import InvalidInputError
from app.domain.idp import IdpRequest, IdpResult, IdpTemplate

router = APIRouter(prefix="/api/v1/idp", tags=["document-ai"])


@router.get("/templates", response_model=list[IdpTemplate])
def list_templates(c: Container = Depends(get_container)) -> list[IdpTemplate]:
    """Built-in field sets (invoice, receipt, resume...)."""
    return c.idp.templates()


@router.post("/extract", response_model=IdpResult)
async def extract(
    file: UploadFile = File(...),
    options: str = Form(
        "{}",
        description='JSON IdpRequest, e.g. {"template": "invoice", "extractor": {"name": "regex"}}',
    ),
    c: Container = Depends(get_container),
) -> IdpResult:
    """Parse the file, classify it, then extract the template's (or your) fields.
    Every field comes back normalised, with a confidence score and the text it
    was found in."""
    try:
        request = IdpRequest.model_validate(json.loads(options or "{}"))
    except json.JSONDecodeError as exc:
        raise InvalidInputError("'options' must be valid JSON") from exc
    except ValidationError as exc:
        raise InvalidInputError(
            "Invalid options",
            details={"errors": exc.errors(include_url=False, include_context=False)},
        ) from exc
    data = await file.read(c.settings.max_upload_bytes + 1)
    return await run_in_threadpool(c.idp.process, file.filename or "upload", data, request)
