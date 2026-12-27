"""Collection lifecycle: create (validating every chosen component), list, delete."""

from __future__ import annotations

from app.components.base import ComponentKind
from app.components.registry import ComponentRegistry
from app.components.retrievers.retrievers import invalidate_bm25
from app.core.config import Settings
from app.core.exceptions import InvalidInputError
from app.core.logging import get_logger
from app.domain.models import Collection, CollectionConfig
from app.infra.repositories import CollectionRepository
from app.infra.storage import UploadStorage
from app.pipeline.builder import PipelineBuilder

log = get_logger(__name__)


class CollectionService:
    def __init__(
        self,
        repo: CollectionRepository,
        registry: ComponentRegistry,
        storage: UploadStorage,
        settings: Settings,
    ) -> None:
        self.repo = repo
        self.registry = registry
        self.storage = storage
        self.settings = settings

    def create(self, name: str, config: CollectionConfig, description: str = "") -> Collection:
        name = name.strip()
        if not name:
            raise InvalidInputError("Collection name is required")
        # Fail fast: build every ingestion component now, so a missing package,
        # API key or bad parameter is reported here, not halfway through ingestion.
        for kind, choice in (
            (ComponentKind.PARSER, config.parser),
            (ComponentKind.CHUNKER, config.chunker),
        ):
            self.registry.create(kind, choice.name, choice.params, settings=self.settings)
        embedder = PipelineBuilder(self.registry, self.settings).make_embedder(config.embedder)
        store = self.registry.vector_store(
            config.vector_store.name, config.vector_store.params, settings=self.settings
        )
        dimension = embedder.dimension
        collection = Collection(
            name=name, description=description, config=config, dimension=dimension
        )
        store.create_index(collection.index_name, dimension)
        try:
            self.repo.add(collection)
        except Exception:
            store.drop_index(collection.index_name)  # don't leave an orphan index behind
            raise
        log.info(
            "Created collection %r (%s) parser=%s chunker=%s embedder=%s(%dd) store=%s",
            name,
            collection.id,
            config.parser.name,
            config.chunker.name,
            config.embedder.name,
            dimension,
            config.vector_store.name,
        )
        return collection

    def get(self, collection_id: str) -> Collection:
        return self.repo.get(collection_id)

    def list(self) -> list[Collection]:
        return self.repo.list()

    def delete(self, collection_id: str) -> None:
        collection = self.repo.get(collection_id)
        vs = collection.config.vector_store
        try:
            store = self.registry.vector_store(vs.name, vs.params, settings=self.settings)
            store.drop_index(collection.index_name)
        except Exception:
            log.warning(
                "Could not drop vector index for %s; deleting metadata anyway",
                collection_id,
                exc_info=True,
            )
        invalidate_bm25(collection.index_name)
        self.storage.delete_folder(collection_id, archived=True)
        self.repo.delete(collection_id)
        log.info("Deleted collection %r (%s)", collection.name, collection_id)
