"""Observer pattern: pipelines publish events; any number of observers react
(persist job progress, log, stream to the browser over SSE...) without the
pipeline knowing who is listening."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from app.core.logging import get_logger

log = get_logger(__name__)


class EventType(StrEnum):
    PIPELINE_STARTED = "pipeline_started"
    STAGE_STARTED = "stage_started"
    STAGE_PROGRESS = "stage_progress"
    STAGE_COMPLETED = "stage_completed"
    PIPELINE_COMPLETED = "pipeline_completed"
    PIPELINE_FAILED = "pipeline_failed"


@dataclass(frozen=True)
class PipelineEvent:
    type: EventType
    stage: str | None = None
    progress: float = 0.0  # overall pipeline progress, 0..1
    message: str = ""
    data: dict[str, Any] = field(default_factory=dict)


Observer = Callable[[PipelineEvent], None]


class EventBus:
    def __init__(self) -> None:
        self._observers: list[Observer] = []
        self._lock = threading.Lock()

    def subscribe(self, observer: Observer) -> Callable[[], None]:
        with self._lock:
            self._observers.append(observer)

        def unsubscribe() -> None:
            with self._lock:
                if observer in self._observers:
                    self._observers.remove(observer)

        return unsubscribe

    def publish(self, event: PipelineEvent) -> None:
        with self._lock:
            observers = list(self._observers)
        for observer in observers:
            try:
                observer(event)
            except Exception:  # an observer bug must never break the pipeline
                log.exception("Observer %r failed handling %s", observer, event.type)


def logging_observer(prefix: str) -> Observer:
    """Observer that writes stage transitions to the application log."""

    def observe(event: PipelineEvent) -> None:
        if event.type == EventType.STAGE_PROGRESS:
            log.debug("%s %s %.0f%% %s", prefix, event.stage, event.progress * 100, event.message)
        elif event.type == EventType.PIPELINE_FAILED:
            log.error("%s failed at stage=%s: %s", prefix, event.stage, event.message)
        else:
            log.info(
                "%s %s%s%s",
                prefix,
                event.type.value,
                f" [{event.stage}]" if event.stage else "",
                f": {event.message}" if event.message else "",
            )

    return observe
