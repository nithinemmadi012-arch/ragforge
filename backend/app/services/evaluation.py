"""Evaluation service (Facade): QA datasets + background benchmark runs.

A run is a grid: every selected collection (an ingestion-time pipeline:
parser/chunker/embedder/store) crossed with every query-time config
(retriever/reranker/k). Each cell answers every dataset question and is scored
by :mod:`app.evaluation.scoring`. Results are saved after each cell, so the UI
can show partial results while the run is still going.
"""

from __future__ import annotations

import functools
import time

from app.components.registry import ComponentRegistry
from app.core.config import Settings
from app.core.exceptions import InvalidInputError, RAGForgeError
from app.core.logging import get_logger
from app.domain.evaluation import (
    CaseResult,
    CellResult,
    EvalConfig,
    EvalDataset,
    EvalDatasetSummary,
    EvalRun,
    EvalRunRequest,
    EvalRunSummary,
)
from app.domain.models import Collection, ComponentChoice, JobStatus, QueryOptions
from app.evaluation.generation import QuestionGenerator
from app.evaluation.scoring import (
    EvidenceMatcher,
    aggregate_latency,
    aggregate_metrics,
    score_case,
)
from app.infra.eval_repositories import EvalDatasetRepository, EvalRunRepository
from app.infra.repositories import CollectionRepository
from app.pipeline.builder import PipelineBuilder
from app.services.jobs import JobRunner

log = get_logger(__name__)


class _Cancelled(Exception):
    """Raised inside a run's worker when the run was deleted."""


MAX_GENERATED_QUESTIONS = 25


class EvaluationService:
    def __init__(
        self,
        datasets: EvalDatasetRepository,
        runs: EvalRunRepository,
        collections: CollectionRepository,
        registry: ComponentRegistry,
        settings: Settings,
        runner: JobRunner,
        progress_interval_s: float = 0.5,
    ) -> None:
        self.datasets = datasets
        self.runs = runs
        self.collections = collections
        self.registry = registry
        self.settings = settings
        self.runner = runner
        self.progress_interval_s = progress_interval_s
        #: Runs deleted while executing; their worker stops at the next case
        self._cancelled: set[str] = set()

    # ------------------------------------------------------------------ datasets
    def create_dataset(self, dataset: EvalDataset) -> EvalDataset:
        created = self.datasets.add(dataset)
        log.info("Created dataset %r with %d cases", created.name, len(created.cases))
        return created

    def list_datasets(self) -> list[EvalDatasetSummary]:
        return self.datasets.list()

    def get_dataset(self, dataset_id: str) -> EvalDataset:
        return self.datasets.get(dataset_id)

    def delete_dataset(self, dataset_id: str) -> None:
        self.datasets.delete(dataset_id)

    def generate_dataset(
        self, collection_id: str, name: str, llm: ComponentChoice, num_questions: int
    ) -> EvalDataset:
        """Ask an LLM to write grounded questions from passages of a collection."""
        if not 1 <= num_questions <= MAX_GENERATED_QUESTIONS:
            raise InvalidInputError(
                f"num_questions must be between 1 and {MAX_GENERATED_QUESTIONS}"
            )
        collection = self.collections.get(collection_id)
        if collection.chunk_count == 0:
            raise InvalidInputError(f"Collection '{collection.name}' has no indexed chunks yet")
        vs = collection.config.vector_store
        store = self.registry.vector_store(vs.name, vs.params, settings=self.settings)
        model = self.registry.llm(llm.name, llm.params, settings=self.settings)
        started = time.perf_counter()
        cases = QuestionGenerator(model).generate(
            store.iter_chunks(collection.index_name), num_questions
        )
        if not cases:
            raise InvalidInputError(
                "The LLM did not produce any usable questions. Try another model, "
                "or write the dataset by hand.",
                details={"llm": llm.name},
            )
        log.info(
            "Generated %d/%d questions from %r in %.1fs",
            len(cases),
            num_questions,
            collection.name,
            time.perf_counter() - started,
        )
        return self.create_dataset(
            EvalDataset(
                name=name,
                description=f"Generated from '{collection.name}' with {llm.name}",
                cases=cases,
            )
        )

    # ------------------------------------------------------------------ runs
    def start_run(self, request: EvalRunRequest) -> EvalRun:
        dataset = self.datasets.get(request.dataset_id)
        for cid in request.collection_ids:
            self.collections.get(cid)  # 404 before anything is queued
        for cfg in request.configs:
            if cfg.top_n > cfg.top_k:
                raise InvalidInputError(
                    f"Config '{cfg.label}': top_n ({cfg.top_n}) cannot exceed top_k ({cfg.top_k})"
                )
            # Fail fast on unknown/unavailable components rather than mid-run
            self.registry.retriever(
                cfg.retriever.name, cfg.retriever.params, settings=self.settings
            )
            self.registry.reranker(cfg.reranker.name, cfg.reranker.params, settings=self.settings)
        if request.llm is not None:
            self.registry.llm(request.llm.name, request.llm.params, settings=self.settings)

        run = self.runs.add(
            EvalRun(
                dataset_id=dataset.id,
                dataset_name=dataset.name,
                request=request,
                message="Queued",
            )
        )
        self.runner.submit(run.id, functools.partial(self._execute, run.id))
        log.info(
            "Queued evaluation run %s: %d collection(s) x %d config(s) x %d case(s)",
            run.id,
            len(request.collection_ids),
            len(request.configs),
            len(dataset.cases),
        )
        return run

    def list_runs(self) -> list[EvalRunSummary]:
        return self.runs.list()

    def get_run(self, run_id: str) -> EvalRun:
        return self.runs.get(run_id)

    def delete_run(self, run_id: str) -> None:
        self._cancelled.add(run_id)
        self.runs.delete(run_id)

    # ------------------------------------------------------------------ execution
    def _execute(self, run_id: str) -> None:
        try:
            self._execute_run(run_id)
        except _Cancelled:
            log.info("Evaluation run %s was deleted; stopped", run_id)
        finally:
            self._cancelled.discard(run_id)

    def _check_cancelled(self, run_id: str) -> None:
        if run_id in self._cancelled:
            raise _Cancelled

    def _execute_run(self, run_id: str) -> None:
        try:
            run = self.runs.get(run_id)
            request = run.request
            dataset = self.datasets.get(run.dataset_id)
            total = len(request.collection_ids) * len(request.configs) * len(dataset.cases)
            self.runs.update(run_id, status=JobStatus.RUNNING, message="Starting")
            results: list[CellResult] = []
            done = 0
            last_write = 0.0
            for cid in request.collection_ids:
                for cfg in request.configs:
                    cell, collection = self._new_cell(cid, cfg)
                    pipeline = None
                    if collection is not None:
                        try:
                            pipeline = (
                                PipelineBuilder(self.registry, self.settings)
                                .for_collection(collection)
                                .build_query(
                                    QueryOptions(
                                        retriever=cfg.retriever,
                                        reranker=cfg.reranker,
                                        llm=request.llm,
                                        top_k=cfg.top_k,
                                        top_n=cfg.top_n,
                                    )
                                )
                            )
                        except RAGForgeError as exc:
                            cell.error = exc.message
                    if pipeline is None:
                        done += len(dataset.cases)
                        results.append(cell)
                        self.runs.update(run_id, results=results, progress=done / total)
                        continue

                    matcher = EvidenceMatcher(request.match_threshold)
                    for case in dataset.cases:
                        self._check_cancelled(run_id)
                        try:
                            answer = pipeline.run(case.question)
                            cell.cases.append(score_case(case, answer, request.k_values, matcher))
                        except Exception as exc:  # one bad case must not sink the run
                            message = exc.message if isinstance(exc, RAGForgeError) else str(exc)
                            if not isinstance(exc, RAGForgeError):
                                log.exception("Evaluation case failed: %s", case.question[:80])
                            cell.cases.append(
                                CaseResult(case_id=case.id, question=case.question, error=message)
                            )
                            cell.errors += 1
                        done += 1
                        now = time.monotonic()
                        if now - last_write >= self.progress_interval_s:
                            last_write = now
                            self.runs.update(
                                run_id,
                                progress=round(done / total, 4),
                                message=f"{cell.collection_name} / {cfg.label}: "
                                f"{len(cell.cases)}/{len(dataset.cases)}",
                            )
                    cell.metrics = aggregate_metrics(cell.cases)
                    cell.latency_ms = aggregate_latency(cell.cases)
                    results.append(cell)
                    self.runs.update(run_id, results=results, progress=round(done / total, 4))

            failed_cells = sum(1 for r in results if r.error)
            self.runs.update(
                run_id,
                status=JobStatus.SUCCEEDED,
                error=None,
                progress=1.0,
                message=f"Completed {len(results)} configuration(s)"
                + (f", {failed_cells} could not run" if failed_cells else ""),
            )
            log.info("Evaluation run %s finished (%d cells)", run_id, len(results))
        except _Cancelled:
            raise
        except Exception as exc:
            message = (
                exc.message if isinstance(exc, RAGForgeError) else f"{type(exc).__name__}: {exc}"
            )
            log.exception("Evaluation run %s failed", run_id)
            try:
                self.runs.update(run_id, status=JobStatus.FAILED, error=message)
            except Exception:
                log.warning("Could not mark evaluation run %s failed", run_id, exc_info=True)

    def _new_cell(
        self, collection_id: str, cfg: EvalConfig
    ) -> tuple[CellResult, Collection | None]:
        try:
            collection = self.collections.get(collection_id)
        except RAGForgeError as exc:
            return (
                CellResult(
                    collection_id=collection_id,
                    collection_name="(deleted)",
                    pipeline={},
                    config=cfg,
                    error=exc.message,
                ),
                None,
            )
        c = collection.config
        return (
            CellResult(
                collection_id=collection.id,
                collection_name=collection.name,
                pipeline={
                    "parser": c.parser.name,
                    "chunker": c.chunker.name,
                    "embedder": c.embedder.name,
                    "vector_store": c.vector_store.name,
                },
                config=cfg,
            ),
            collection,
        )
