"""Evaluation routes: QA datasets and benchmark runs."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status
from fastapi.concurrency import run_in_threadpool

from app.api.deps import get_container
from app.api.schemas import CreateDatasetRequest, GenerateDatasetRequest
from app.core.container import Container
from app.domain.evaluation import (
    EvalDataset,
    EvalDatasetSummary,
    EvalRun,
    EvalRunRequest,
    EvalRunSummary,
)

router = APIRouter(prefix="/api/v1/eval", tags=["evaluation"])


# --------------------------------------------------------------------------- datasets


@router.get("/datasets", response_model=list[EvalDatasetSummary])
def list_datasets(c: Container = Depends(get_container)) -> list[EvalDatasetSummary]:
    return c.evaluation.list_datasets()


@router.post("/datasets", response_model=EvalDataset, status_code=status.HTTP_201_CREATED)
def create_dataset(
    body: CreateDatasetRequest, c: Container = Depends(get_container)
) -> EvalDataset:
    """Create a dataset from hand-written cases. Each case needs a question plus
    ``evidence`` spans and/or a ``reference_answer``."""
    return c.evaluation.create_dataset(
        EvalDataset(name=body.name, description=body.description, cases=body.cases)
    )


@router.post("/datasets/generate", response_model=EvalDataset, status_code=status.HTTP_201_CREATED)
async def generate_dataset(
    body: GenerateDatasetRequest, c: Container = Depends(get_container)
) -> EvalDataset:
    """Generate grounded questions from a collection's passages with an LLM.
    Synchronous: about one LLM call per question."""
    return await run_in_threadpool(
        c.evaluation.generate_dataset, body.collection_id, body.name, body.llm, body.num_questions
    )


@router.get("/datasets/{dataset_id}", response_model=EvalDataset)
def get_dataset(dataset_id: str, c: Container = Depends(get_container)) -> EvalDataset:
    return c.evaluation.get_dataset(dataset_id)


@router.delete("/datasets/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_dataset(dataset_id: str, c: Container = Depends(get_container)) -> None:
    """Also deletes the dataset's runs (ON DELETE CASCADE)."""
    c.evaluation.delete_dataset(dataset_id)


# --------------------------------------------------------------------------- runs


@router.post("/runs", response_model=EvalRun, status_code=status.HTTP_202_ACCEPTED)
async def start_run(body: EvalRunRequest, c: Container = Depends(get_container)) -> EvalRun:
    """Queue a benchmark: every collection x every config, over the whole dataset.
    Poll ``GET /eval/runs/{id}``; results appear cell by cell."""
    # validating components may load models, so stay off the event loop
    return await run_in_threadpool(c.evaluation.start_run, body)


@router.get("/runs", response_model=list[EvalRunSummary])
def list_runs(c: Container = Depends(get_container)) -> list[EvalRunSummary]:
    return c.evaluation.list_runs()


@router.get("/runs/{run_id}", response_model=EvalRun)
def get_run(run_id: str, c: Container = Depends(get_container)) -> EvalRun:
    return c.evaluation.get_run(run_id)


@router.delete("/runs/{run_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_run(run_id: str, c: Container = Depends(get_container)) -> None:
    c.evaluation.delete_run(run_id)
