"""Durable copies of uploaded originals.

Small cloud hosts (Render's free tier, for example) wipe the local disk on every
restart. The extracted chunks live in the vector store and the metadata in
Postgres, so nothing breaks; the archive keeps the original files as well.

Strategy pattern: ``NullArchive`` (default, local disk only) or
``SupabaseArchive`` (Supabase Storage REST API, private bucket). Archiving is
best-effort: a failure is logged and never fails an upload.
"""

from __future__ import annotations

import threading
from typing import Protocol

import httpx

from app.core.config import Settings
from app.core.logging import get_logger

log = get_logger(__name__)


class FileArchive(Protocol):
    enabled: bool

    def put(self, key: str, data: bytes, content_type: str) -> None: ...

    def delete(self, keys: list[str]) -> None: ...

    def delete_prefix(self, prefix: str) -> None: ...


class NullArchive:
    enabled = False

    def put(self, key: str, data: bytes, content_type: str) -> None:
        return None

    def delete(self, keys: list[str]) -> None:
        return None

    def delete_prefix(self, prefix: str) -> None:
        return None


class SupabaseArchive:
    """Supabase Storage over plain HTTP (no SDK). Creates the bucket on first use."""

    enabled = True
    LIST_PAGE = 1000

    def __init__(self, url: str, key: str, bucket: str, *, timeout: float = 60) -> None:
        self.base = url.rstrip("/") + "/storage/v1"
        self.bucket = bucket
        self.headers = {"apikey": key}
        # Legacy service_role keys are JWTs and also go in Authorization;
        # the newer sb_secret_ keys are sent as apikey only
        if key.startswith("eyJ"):
            self.headers["Authorization"] = f"Bearer {key}"
        self.timeout = timeout
        self._bucket_ready = False
        self._lock = threading.Lock()

    def _request(
        self,
        method: str,
        path: str,
        *,
        json: object = None,
        content: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        return httpx.request(
            method,
            f"{self.base}{path}",
            headers={**self.headers, **(headers or {})},
            json=json,
            content=content,
            timeout=self.timeout,
        )

    def _delete_now(self, keys: list[str]) -> None:
        resp = self._request("DELETE", f"/object/{self.bucket}", json={"prefixes": keys})
        resp.raise_for_status()

    def _ensure_bucket(self) -> None:
        if self._bucket_ready:
            return
        with self._lock:
            if self._bucket_ready:
                return
            resp = self._request("GET", f"/bucket/{self.bucket}")
            if resp.status_code != 200:
                created = self._request(
                    "POST",
                    "/bucket",
                    json={"id": self.bucket, "name": self.bucket, "public": False},
                )
                # 409 / "already exists" = another worker won the race
                if created.status_code >= 400 and "exist" not in created.text.lower():
                    created.raise_for_status()
            self._bucket_ready = True

    def put(self, key: str, data: bytes, content_type: str) -> None:
        try:
            self._ensure_bucket()
            resp = self._request(
                "POST",
                f"/object/{self.bucket}/{key}",
                content=data,
                headers={"Content-Type": content_type, "x-upsert": "true"},
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            log.warning("Could not archive %s to Supabase Storage: %s", key, exc)

    def delete(self, keys: list[str]) -> None:
        if not keys:
            return
        try:
            self._delete_now(keys)
        except httpx.HTTPError as exc:
            log.warning("Could not delete %d archived file(s): %s", len(keys), exc)

    def delete_prefix(self, prefix: str) -> None:
        prefix = prefix.strip("/")
        try:
            while True:
                resp = self._request(
                    "POST",
                    f"/object/list/{self.bucket}",
                    json={"prefix": prefix, "limit": self.LIST_PAGE, "offset": 0},
                )
                if resp.status_code == 404:  # no bucket yet = nothing archived
                    return
                resp.raise_for_status()
                names = [f"{prefix}/{item['name']}" for item in resp.json()]
                if not names:
                    return
                self._delete_now(names)  # raises on failure, so the loop always ends
                if len(names) < self.LIST_PAGE:
                    return
        except httpx.HTTPError as exc:
            log.warning("Could not clear archived folder %s: %s", prefix, exc)


def build_archive(settings: Settings) -> FileArchive:
    key = settings.secret("supabase_service_key")
    if settings.supabase_url and key:
        log.info("Archiving uploaded originals to Supabase bucket %r", settings.supabase_bucket)
        return SupabaseArchive(settings.supabase_url, key, settings.supabase_bucket)
    return NullArchive()
