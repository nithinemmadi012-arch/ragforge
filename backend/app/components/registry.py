"""Component registry: Registry + Abstract Factory + Flyweight.

Adding a new parser / vector DB / LLM means writing one class and decorating it::

    @registry.register("pdfplumber", description="...", requires=("pdfplumber",))
    class PdfPlumberParser(Parser): ...

No factory function or ``if/elif`` chain is edited (Open/Closed principle).
The same class can be registered several times under different names with
different default params (e.g. one ``SentenceTransformerEmbedder`` class
backs ``bge-small-en-v1.5``, ``bge-base-en-v1.5``, ``e5-base-v2``...).
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import pkgutil
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, TypeVar, cast

from pydantic import BaseModel, ValidationError

from app.components.base import (
    LLM,
    Chunker,
    Classifier,
    Component,
    ComponentKind,
    Embedder,
    Extractor,
    Parser,
    Reranker,
    Retriever,
    VectorStore,
)
from app.core.config import DeployProfile, Settings, get_settings
from app.core.exceptions import (
    ComponentNotFoundError,
    ComponentUnavailableError,
    InvalidInputError,
)
from app.core.model_cache import ModelCache

C = TypeVar("C", bound=type[Component])

# Components tagged with this talk to a server on the same machine (Ollama)
LOCAL_SERVER_TAG = "ollama"


@dataclass(frozen=True)
class ComponentSpec:
    name: str
    kind: ComponentKind
    cls: type[Component]
    label: str
    description: str = ""
    requires: tuple[str, ...] = ()  # importable python modules
    secrets: tuple[str, ...] = ()  # Settings attributes that must be set
    defaults: dict[str, Any] = field(default_factory=dict)
    demo_safe: bool = False  # lightweight enough for the public CPU demo
    gpu_recommended: bool = False
    tags: tuple[str, ...] = ()
    # Extra availability rule: returns a reason when unusable, else None
    check: Callable[[Settings], str | None] | None = None

    # -- availability ---------------------------------------------------
    def missing_modules(self) -> list[str]:
        return [m for m in self.requires if importlib.util.find_spec(m) is None]

    def missing_secrets(self, settings: Settings) -> list[str]:
        return [s for s in self.secrets if not settings.secret(s)]

    def unavailable_reason(self, settings: Settings) -> str | None:
        if settings.deploy_profile == DeployProfile.DEMO and not self.demo_safe:
            return "Disabled in the hosted demo (run locally to enable)"
        cloud = settings.deploy_profile == DeployProfile.CLOUD
        if cloud and LOCAL_SERVER_TAG in self.tags:
            return "Needs a local Ollama server: run RAGForge locally or with Docker"
        if mods := self.missing_modules():
            if cloud and self.secrets:  # an API client whose package the demo doesn't ship
                return "Not installed on the hosted demo: run RAGForge locally with an API key"
            if cloud:
                return "Runs locally or with Docker (not installed on the hosted demo)"
            return f"Missing python package(s): {', '.join(mods)}"
        if keys := self.missing_secrets(settings):
            env = ", ".join(f"RAGFORGE_{k.upper()}" for k in keys)
            return f"Missing configuration: {env}"
        if self.check is not None:
            return self.check(settings)
        return None

    # -- params ---------------------------------------------------------
    def build_params(self, overrides: dict[str, Any] | None) -> BaseModel:
        try:
            return self.cls.Params(**{**self.defaults, **(overrides or {})})
        except ValidationError as exc:
            raise InvalidInputError(
                f"Invalid parameters for {self.kind.value} '{self.name}'",
                details={"errors": exc.errors(include_url=False, include_context=False)},
            ) from exc

    def params_schema(self) -> dict[str, Any]:
        schema = self.cls.Params.model_json_schema()
        props = schema.get("properties", {})
        for key, value in self.defaults.items():
            if key in props:
                props[key]["default"] = value
        return schema

    def describe(self, settings: Settings) -> dict[str, Any]:
        reason = self.unavailable_reason(settings)
        return {
            "name": self.name,
            "kind": self.kind.value,
            "label": self.label,
            "description": self.description,
            "available": reason is None,
            "unavailable_reason": reason,
            "requires": list(self.requires),
            "requires_api_key": bool(self.secrets),
            "gpu_recommended": self.gpu_recommended,
            "demo_safe": self.demo_safe,
            "tags": list(self.tags),
            "params_schema": self.params_schema(),
        }


class ComponentRegistry:
    def __init__(self) -> None:
        self._specs: dict[tuple[ComponentKind, str], ComponentSpec] = {}
        self._cache = ModelCache()
        self._discovered = False
        self._discover_lock = threading.Lock()

    # ------------------------------------------------------------------ registration
    def register(
        self,
        name: str,
        *,
        label: str | None = None,
        description: str = "",
        requires: Iterable[str] = (),
        secrets: Iterable[str] = (),
        defaults: dict[str, Any] | None = None,
        demo_safe: bool = False,
        gpu_recommended: bool = False,
        tags: Iterable[str] = (),
        check: Callable[[Settings], str | None] | None = None,
    ) -> Callable[[C], C]:
        def decorator(cls: C) -> C:
            kind = cls.kind
            key = (kind, name)
            if key in self._specs and self._specs[key].cls is not cls:
                raise ValueError(f"Duplicate {kind.value} registration: {name!r}")
            spec = ComponentSpec(
                name=name,
                kind=kind,
                cls=cls,
                label=label or name,
                description=description,
                requires=tuple(requires),
                secrets=tuple(secrets),
                defaults=dict(defaults or {}),
                demo_safe=demo_safe,
                gpu_recommended=gpu_recommended,
                tags=tuple(tags),
                check=check,
            )
            spec.build_params(None)  # fail fast on bad defaults at import time
            self._specs[key] = spec
            return cls

        return decorator

    # ------------------------------------------------------------------ discovery
    def discover(self, package: str = "app.components") -> None:
        """Import every module under ``app.components`` so decorators run.
        Component modules import heavy libraries lazily, so this is cheap and
        never fails because an optional dependency is missing."""
        if self._discovered:
            return
        with self._discover_lock:
            if self._discovered:
                return
            pkg = importlib.import_module(package)
            for info in pkgutil.walk_packages(pkg.__path__, prefix=f"{package}."):
                importlib.import_module(info.name)
            self._discovered = True

    # ------------------------------------------------------------------ lookup
    def spec(self, kind: ComponentKind | str, name: str) -> ComponentSpec:
        self.discover()
        kind = ComponentKind(kind)
        try:
            return self._specs[(kind, name)]
        except KeyError:
            known = sorted(n for (k, n) in self._specs if k == kind)
            raise ComponentNotFoundError(
                f"Unknown {kind.value} '{name}'", details={"available": known}
            ) from None

    def specs(self, kind: ComponentKind | str | None = None) -> list[ComponentSpec]:
        self.discover()
        items = list(self._specs.values())
        if kind is not None:
            wanted = ComponentKind(kind)
            items = [s for s in items if s.kind == wanted]
        return sorted(items, key=lambda s: (s.kind.value, s.name))

    def catalogue(self, settings: Settings | None = None) -> dict[str, list[dict[str, Any]]]:
        settings = settings or get_settings()
        out: dict[str, list[dict[str, Any]]] = {k.value: [] for k in ComponentKind}
        for spec in self.specs():
            out[spec.kind.value].append(spec.describe(settings))
        return out

    # ------------------------------------------------------------------ factory
    def create(
        self,
        kind: ComponentKind | str,
        name: str,
        params: dict[str, Any] | None = None,
        *,
        settings: Settings | None = None,
        cache: bool = True,
    ) -> Component:
        """Build (or fetch the cached) component instance.

        Instances are cached per (kind, name, params) because many components
        wrap expensive resources: ML models, OCR engines, DB clients.
        """
        settings = settings or get_settings()
        spec = self.spec(kind, name)
        if reason := spec.unavailable_reason(settings):
            raise ComponentUnavailableError(
                f"{spec.kind.value} '{name}' is unavailable: {reason}",
                details={"component": name, "reason": reason},
            )
        validated = spec.build_params(params)

        def factory() -> Component:
            return spec.cls(validated, settings=settings, name=name)

        if not cache:
            return factory()
        key = (
            spec.kind,
            name,
            json.dumps(validated.model_dump(mode="json"), sort_keys=True),
            id(settings),
        )
        return self._cache.get_or_create(key, factory)

    # Typed convenience wrappers (keep call sites free of casts)
    def parser(self, name: str, params: dict | None = None, **kw: Any) -> Parser:
        return cast(Parser, self.create(ComponentKind.PARSER, name, params, **kw))

    def chunker(self, name: str, params: dict | None = None, **kw: Any) -> Chunker:
        return cast(Chunker, self.create(ComponentKind.CHUNKER, name, params, **kw))

    def embedder(self, name: str, params: dict | None = None, **kw: Any) -> Embedder:
        return cast(Embedder, self.create(ComponentKind.EMBEDDER, name, params, **kw))

    def vector_store(self, name: str, params: dict | None = None, **kw: Any) -> VectorStore:
        return cast(VectorStore, self.create(ComponentKind.VECTOR_STORE, name, params, **kw))

    def retriever(self, name: str, params: dict | None = None, **kw: Any) -> Retriever:
        return cast(Retriever, self.create(ComponentKind.RETRIEVER, name, params, **kw))

    def reranker(self, name: str, params: dict | None = None, **kw: Any) -> Reranker:
        return cast(Reranker, self.create(ComponentKind.RERANKER, name, params, **kw))

    def llm(self, name: str, params: dict | None = None, **kw: Any) -> LLM:
        return cast(LLM, self.create(ComponentKind.LLM, name, params, **kw))

    def classifier(self, name: str, params: dict | None = None, **kw: Any) -> Classifier:
        return cast(Classifier, self.create(ComponentKind.CLASSIFIER, name, params, **kw))

    def extractor(self, name: str, params: dict | None = None, **kw: Any) -> Extractor:
        return cast(Extractor, self.create(ComponentKind.EXTRACTOR, name, params, **kw))

    def clear_cache(self) -> None:
        self._cache.clear()


#: The global registry every component module registers itself into.
registry = ComponentRegistry()
