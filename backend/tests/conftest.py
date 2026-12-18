from __future__ import annotations

import os

# Keep test runs from writing log files / picking up a developer's .env values
os.environ.setdefault("RAGFORGE_LOG_TO_FILE", "false")
os.environ.setdefault("RAGFORGE_LOG_LEVEL", "WARNING")

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import ClassVar

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict

from app.components.base import LLM
from app.components.registry import registry
from app.core.config import Settings
from app.domain.models import ChatMessage

FIXTURES = Path(__file__).parent / "fixtures"


class FakeParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reply: str = "The answer is in the sources [1]."


@registry.register("fake-llm", description="Deterministic LLM for tests", demo_safe=True)
class FakeLLM(LLM):
    """Echoes a fixed reply token by token and remembers the last prompt."""

    Params = FakeParams
    last_messages: ClassVar[list[ChatMessage]] = []

    def complete(self, messages: Sequence[ChatMessage]) -> str:
        return "".join(self.stream(messages))

    def stream(self, messages: Sequence[ChatMessage]) -> Iterator[str]:
        FakeLLM.last_messages = list(messages)
        for word in self.params.reply.split(" "):
            yield word + " "


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        log_to_file=False,
        log_level="WARNING",
        ingest_workers=1,
        _env_file=None,  # type: ignore[call-arg]
    )


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    from app.main import create_app

    registry.clear_cache()
    with TestClient(create_app(settings)) as test_client:
        yield test_client
    registry.clear_cache()


@pytest.fixture
def invoice_pdf() -> Path:
    return FIXTURES / "invoice_text.pdf"
