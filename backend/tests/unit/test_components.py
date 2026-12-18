from __future__ import annotations

import numpy as np
import pytest
from pydantic import BaseModel, ConfigDict

from app.components.base import Chunker, ComponentKind
from app.components.embedders.cached import CachedEmbedder
from app.components.llms.llms import ThinkFilter
from app.components.registry import ComponentRegistry, registry
from app.core.config import DeployProfile, Settings
from app.core.exceptions import (
    ComponentNotFoundError,
    ComponentUnavailableError,
    InvalidInputError,
    UnsupportedFileError,
)
from app.domain.models import Chunk, Page, ParsedDocument, ScoredChunk
from app.infra.storage import sniff

# --------------------------------------------------------------------------- registry


class _P(BaseModel):
    model_config = ConfigDict(extra="forbid")
    size: int = 10


def _isolated_registry() -> ComponentRegistry:
    reg = ComponentRegistry()
    reg._discovered = True  # don't import the real components

    @reg.register("dummy", defaults={"size": 5}, demo_safe=True)
    @reg.register("dummy-big", defaults={"size": 99})
    @reg.register("needs-key", secrets=("cohere_api_key",))
    @reg.register("needs-module", requires=("module_that_does_not_exist_123",))
    class Dummy(Chunker):
        Params = _P

        def chunk(self, document, document_id):  # type: ignore[no-untyped-def]
            return []

    return reg


def test_registry_variants_and_defaults(settings: Settings) -> None:
    reg = _isolated_registry()
    small = reg.create("chunker", "dummy", settings=settings)
    big = reg.create("chunker", "dummy-big", settings=settings)
    assert small.params.size == 5 and big.params.size == 99
    assert reg.create("chunker", "dummy", {"size": 7}, settings=settings).params.size == 7


def test_registry_caches_instances(settings: Settings) -> None:
    reg = _isolated_registry()
    a = reg.create("chunker", "dummy", settings=settings)
    assert reg.create("chunker", "dummy", settings=settings) is a
    assert reg.create("chunker", "dummy", {"size": 6}, settings=settings) is not a


def test_registry_errors(settings: Settings) -> None:
    reg = _isolated_registry()
    with pytest.raises(ComponentNotFoundError):
        reg.create("chunker", "nope", settings=settings)
    with pytest.raises(InvalidInputError):
        reg.create("chunker", "dummy", {"unknown": 1}, settings=settings)
    with pytest.raises(ComponentUnavailableError, match="RAGFORGE_COHERE_API_KEY"):
        reg.create("chunker", "needs-key", settings=settings)
    with pytest.raises(ComponentUnavailableError, match="Missing python package"):
        reg.create("chunker", "needs-module", settings=settings)


def test_demo_profile_hides_heavy_components(settings: Settings) -> None:
    reg = _isolated_registry()
    demo = settings.model_copy(update={"deploy_profile": DeployProfile.DEMO})
    by_name = {s["name"]: s for s in reg.catalogue(demo)["chunker"]}
    assert by_name["dummy"]["available"] is True
    assert by_name["dummy-big"]["available"] is False
    assert by_name["dummy"]["params_schema"]["properties"]["size"]["default"] == 5


def test_real_catalogue_has_every_stage(settings: Settings) -> None:
    catalogue = registry.catalogue(settings)
    for kind in ComponentKind:
        assert catalogue[kind.value], f"no components registered for {kind}"
    names = {s["name"] for s in catalogue["reranker"]}
    assert {"none", "cross-encoder-minilm", "flashrank", "mmr", "rrf-ensemble"} <= names


# --------------------------------------------------------------------------- chunkers


def _doc(*pages: str) -> ParsedDocument:
    return ParsedDocument(
        source="t.pdf",
        parser="test",
        pages=[Page(number=i, text=t) for i, t in enumerate(pages, 1)],
    )


@pytest.mark.parametrize(
    "name,params",
    [
        ("fixed", {"chunk_size": 60, "chunk_overlap": 10}),
        ("recursive", {"chunk_size": 60, "chunk_overlap": 10}),
        ("sentence", {"chunk_size": 60}),
        ("markdown", {"chunk_size": 60, "chunk_overlap": 10}),
    ],
)
def test_chunkers_keep_page_numbers(name: str, params: dict, settings: Settings) -> None:
    chunker = registry.chunker(name, params, settings=settings)
    chunks = chunker.chunk(_doc("Page one text. " * 10, "Page two text. " * 10), "doc1")
    assert chunks and {c.page for c in chunks} == {1, 2}
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert all(c.document_id == "doc1" for c in chunks)


def test_chunker_rejects_overlap_ge_size(settings: Settings) -> None:
    with pytest.raises(InvalidInputError):
        registry.chunker("recursive", {"chunk_size": 100, "chunk_overlap": 100}, settings=settings)


# --------------------------------------------------------------------------- embedders


def test_hashing_embedder_is_normalised_and_deterministic(settings: Settings) -> None:
    emb = registry.embedder("hashing", {"dimension": 64}, settings=settings)
    vecs = emb.embed_documents(["total amount due", "total amount due", "weather report"])
    assert vecs.shape == (3, 64)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0)
    assert np.allclose(vecs[0], vecs[1])
    assert vecs[0] @ emb.embed_query("total amount") > vecs[2] @ emb.embed_query("total amount")


def test_cached_embedder_only_computes_new_texts(settings: Settings) -> None:
    inner = registry.embedder("hashing", settings=settings, cache=False)
    calls: list[int] = []
    original = inner.embed_documents

    def spy(texts):  # type: ignore[no-untyped-def]
        calls.append(len(texts))
        return original(texts)

    inner.embed_documents = spy  # type: ignore[method-assign]
    cached = CachedEmbedder(inner)
    first = cached.embed_documents(["a b", "c d"])
    second = cached.embed_documents(["a b", "e f"])
    assert calls == [2, 1]
    assert np.allclose(first[0], second[0])


# --------------------------------------------------------------------------- rerankers


def _scored(texts: list[str]) -> list[ScoredChunk]:
    return [
        ScoredChunk(chunk=Chunk(document_id="d", text=t, index=i), score=1.0 - i * 0.1)
        for i, t in enumerate(texts)
    ]


def test_noop_reranker_truncates(settings: Settings) -> None:
    out = registry.reranker("none", settings=settings).rerank("q", _scored(["a", "b", "c"]), 2)
    assert [c.chunk.text for c in out] == ["a", "b"]


def test_rrf_ensemble_rejects_self_reference(settings: Settings) -> None:
    with pytest.raises(InvalidInputError):
        registry.reranker("rrf-ensemble", {"rerankers": ["rrf-ensemble"]}, settings=settings)


# --------------------------------------------------------------------------- misc


def test_think_filter_handles_split_tags() -> None:
    f = ThinkFilter()
    tokens = ["Hel", "lo <thi", "nk>secret", " reasoning</th", "ink> world"]
    assert "".join(f.feed(t) for t in tokens) == "Hello  world"


@pytest.mark.parametrize(
    "data,ext",
    [
        (b"%PDF-1.7 ...", ".pdf"),
        (b"\x89PNG\r\n\x1a\n....", ".png"),
        (b"\xff\xd8\xff\xe0....", ".jpg"),
        (b"II*\x00....", ".tiff"),
    ],
)
def test_sniff_by_magic_bytes(data: bytes, ext: str) -> None:
    assert sniff(data, "whatever.bin").extension == ext


def test_sniff_rejects_unknown_and_disguised_files() -> None:
    with pytest.raises(UnsupportedFileError):
        sniff(b"MZ\x90\x00 windows exe", "invoice.pdf")  # name says pdf, bytes say exe
    assert sniff(b"plain notes", "notes.txt").extension == ".txt"
