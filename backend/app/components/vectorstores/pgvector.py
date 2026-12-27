"""Postgres + pgvector adapter (Supabase, Neon or any Postgres with the extension).

One table per collection index. Vectors are sent as pgvector text literals
(``'[0.1,0.2,...]'::vector``), so only ``psycopg`` is needed, not the
``pgvector`` Python package. Distance is cosine (``<=>``) behind an HNSW index.
"""

from __future__ import annotations

import atexit
import json
import re
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from app.components.base import VectorStore
from app.components.registry import registry
from app.components.vectorstores._payload import point_id
from app.core.config import Settings
from app.core.exceptions import ComponentUnavailableError, ExternalServiceError, InvalidInputError
from app.core.sanitize import json_dumps_clean, strip_nul
from app.domain.models import Chunk, ScoredChunk

_SAFE_NAME = re.compile(r"[^a-z0-9_]")
MAX_IDENTIFIER = 63  # Postgres truncates longer names

# prepare_threshold=None keeps it compatible with transaction poolers (Supabase)
_CONNECT_KWARGS: dict[str, Any] = {
    "autocommit": True,
    "prepare_threshold": None,
    "connect_timeout": 15,
}
_pools: dict[str, Any] = {}
_pools_lock = threading.Lock()


def _pool_for(url: str) -> Any | None:
    """One small connection pool per database, shared by every collection: a new
    TCP + TLS handshake per query is slow, and poolers cap client connections.
    Returns None (plain connections) when psycopg_pool is not installed."""
    try:
        from psycopg_pool import ConnectionPool
    except ImportError:
        return None
    with _pools_lock:
        pool = _pools.get(url)
        if pool is None:
            pool = ConnectionPool(
                url,
                min_size=1,
                max_size=4,
                timeout=30,
                max_idle=300,
                kwargs=_CONNECT_KWARGS,
                check=ConnectionPool.check_connection,  # poolers drop idle connections
                name="pgvector",
                open=True,
            )
            _pools[url] = pool
        return pool


@atexit.register
def _close_pools() -> None:
    with _pools_lock:
        for pool in _pools.values():
            pool.close()
        _pools.clear()


class PgVectorParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    table_prefix: str = Field("rf_vec_", pattern=r"^[a-z_][a-z0-9_]{0,20}$")
    batch_size: int = Field(200, ge=1, le=5000)
    hnsw_ef_search: int | None = Field(
        None, ge=1, le=1000, description="Search-time HNSW ef (recall vs speed)"
    )


def vector_literal(v: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in np.asarray(v, dtype=np.float32).ravel()) + "]"


def _needs_postgres(settings: Settings) -> str | None:
    if settings.resolved_pgvector_url:
        return None
    return "Missing configuration: RAGFORGE_PGVECTOR_URL (or a Postgres RAGFORGE_DATABASE_URL)"


@registry.register(
    "pgvector",
    label="Postgres pgvector",
    description="pgvector in Postgres (Supabase, Neon...): HNSW cosine search next to your data.",
    requires=("psycopg",),
    demo_safe=True,
    tags=("hnsw", "postgres", "cloud", "self-hosted"),
    check=_needs_postgres,
)
class PgVectorStore(VectorStore):
    Params = PgVectorParams
    params: PgVectorParams

    # ------------------------------------------------------------------ plumbing
    def _table(self, index: str) -> str:
        name = (self.params.table_prefix + _SAFE_NAME.sub("_", index.lower()))[:MAX_IDENTIFIER]
        return name

    @contextmanager
    def _conn(self) -> Iterator[Any]:
        import psycopg

        url = self.settings.resolved_pgvector_url
        if not url:
            raise ComponentUnavailableError(
                "pgvector needs Postgres: set RAGFORGE_PGVECTOR_URL or a Postgres "
                "RAGFORGE_DATABASE_URL"
            )
        try:
            pool = _pool_for(url)
            if pool is not None:
                with pool.connection() as conn:
                    yield conn
            else:
                with psycopg.connect(url, **_CONNECT_KWARGS) as conn:
                    yield conn
        except psycopg.Error as exc:
            raise ExternalServiceError(f"pgvector query failed: {exc}") from exc

    def _ident(self, index: str) -> Any:
        from psycopg import sql

        return sql.Identifier(self._table(index))

    # ------------------------------------------------------------------ interface
    def create_index(self, index: str, dimension: int) -> None:
        from psycopg import sql

        table = self._ident(index)
        hnsw = sql.Identifier(self._table(index)[: MAX_IDENTIFIER - 5] + "_hnsw")
        by_doc = sql.Identifier(self._table(index)[: MAX_IDENTIFIER - 4] + "_doc")
        with self._conn() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(
                sql.SQL(
                    "CREATE TABLE IF NOT EXISTS {} ("
                    " id uuid PRIMARY KEY,"
                    " chunk_id text NOT NULL,"
                    " document_id text NOT NULL,"
                    " chunk_index integer NOT NULL DEFAULT 0,"
                    " page integer,"
                    " text text NOT NULL,"
                    " metadata jsonb NOT NULL DEFAULT '{{}}'::jsonb,"
                    " embedding vector({}) NOT NULL)"
                ).format(table, sql.Literal(int(dimension)))
            )
            conn.execute(
                sql.SQL(
                    "CREATE INDEX IF NOT EXISTS {} ON {} USING hnsw (embedding vector_cosine_ops)"
                ).format(hnsw, table)
            )
            conn.execute(
                sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (document_id)").format(by_doc, table)
            )

    def drop_index(self, index: str) -> None:
        from psycopg import sql

        with self._conn() as conn:
            conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(self._ident(index)))

    def index_exists(self, index: str) -> bool:
        with self._conn() as conn:
            row = conn.execute("SELECT to_regclass(%s)", (self._table(index),)).fetchone()
        return bool(row and row[0])

    def upsert(self, index: str, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        from psycopg import sql

        if len(chunks) != len(vectors):
            raise InvalidInputError("chunks and vectors must have the same length")
        query = sql.SQL(
            "INSERT INTO {} (id, chunk_id, document_id, chunk_index, page, text, metadata,"
            " embedding) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s::vector)"
            " ON CONFLICT (id) DO UPDATE SET text = EXCLUDED.text,"
            " metadata = EXCLUDED.metadata, embedding = EXCLUDED.embedding,"
            " page = EXCLUDED.page, chunk_index = EXCLUDED.chunk_index"
        ).format(self._ident(index))
        rows = [
            (
                point_id(c.id),
                c.id,
                c.document_id,
                c.index,
                c.page,
                strip_nul(c.text),
                json_dumps_clean(c.metadata, ensure_ascii=False, default=str),
                vector_literal(v),
            )
            for c, v in zip(chunks, vectors, strict=True)
        ]
        size = self.params.batch_size
        # one transaction: a failed batch leaves none of the document's vectors behind
        with self._conn() as conn, conn.transaction(), conn.cursor() as cur:
            for start in range(0, len(rows), size):
                cur.executemany(query, rows[start : start + size])

    def delete_document(self, index: str, document_id: str) -> None:
        from psycopg import sql

        with self._conn() as conn:
            conn.execute(
                sql.SQL("DELETE FROM {} WHERE document_id = %s").format(self._ident(index)),
                (document_id,),
            )

    def search(self, index: str, vector: np.ndarray, k: int) -> list[ScoredChunk]:
        from psycopg import sql

        literal = vector_literal(vector)
        query = sql.SQL(
            "SELECT chunk_id, document_id, chunk_index, page, text, metadata,"
            " 1 - (embedding <=> %s::vector) AS score"
            " FROM {} ORDER BY embedding <=> %s::vector LIMIT %s"
        ).format(self._ident(index))
        with self._conn() as conn, conn.transaction():
            if self.params.hnsw_ef_search:
                conn.execute(
                    sql.SQL("SET LOCAL hnsw.ef_search = {}").format(
                        sql.Literal(self.params.hnsw_ef_search)
                    )
                )
            rows = conn.execute(query, (literal, literal, int(k))).fetchall()
        return [ScoredChunk(chunk=_chunk(r), score=float(r[6])) for r in rows]

    def iter_chunks(self, index: str) -> Iterator[Chunk]:
        from psycopg import sql

        # Keyset pagination: stable, and needs no server-side cursor (poolers)
        query = sql.SQL(
            "SELECT chunk_id, document_id, chunk_index, page, text, metadata, id"
            " FROM {} WHERE id > %s ORDER BY id LIMIT %s"
        ).format(self._ident(index))
        last = "00000000-0000-0000-0000-000000000000"
        while True:
            with self._conn() as conn:
                rows = conn.execute(query, (last, self.params.batch_size)).fetchall()
            for r in rows:
                yield _chunk(r)
            if len(rows) < self.params.batch_size:
                return
            last = str(rows[-1][6])

    def count(self, index: str) -> int:
        from psycopg import sql

        with self._conn() as conn:
            row = conn.execute(
                sql.SQL("SELECT count(*) FROM {}").format(self._ident(index))
            ).fetchone()
        return int(row[0]) if row else 0


def _chunk(row: Sequence[Any]) -> Chunk:
    metadata = row[5]
    if isinstance(metadata, str):
        metadata = json.loads(metadata)
    return Chunk(
        id=row[0],
        document_id=row[1],
        index=int(row[2]),
        page=None if row[3] is None else int(row[3]),
        text=row[4],
        metadata=metadata or {},
    )
