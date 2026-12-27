"""Upload storage + content sniffing.

Files are identified by their magic bytes, never by the client-supplied name or
Content-Type, and stored under a server-generated name. That closes the path
traversal hole in the IDC_IDP prototype, which accepted any server path.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.core.exceptions import InvalidInputError, UnsupportedFileError
from app.infra.archive import FileArchive, NullArchive


@dataclass(frozen=True)
class FileKind:
    extension: str
    content_type: str


# (magic prefix, offset) -> kind. Checked in order.
_SIGNATURES: list[tuple[bytes, int, FileKind]] = [
    (b"%PDF-", 0, FileKind(".pdf", "application/pdf")),
    (b"\x89PNG\r\n\x1a\n", 0, FileKind(".png", "image/png")),
    (b"\xff\xd8\xff", 0, FileKind(".jpg", "image/jpeg")),
    (b"II*\x00", 0, FileKind(".tiff", "image/tiff")),
    (b"MM\x00*", 0, FileKind(".tiff", "image/tiff")),
    (b"BM", 0, FileKind(".bmp", "image/bmp")),
]
_DOCX = FileKind(".docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
_TEXT = {".txt": FileKind(".txt", "text/plain"), ".md": FileKind(".md", "text/markdown")}


def sniff(data: bytes, filename: str = "") -> FileKind:
    head = data[:16]
    for magic, offset, kind in _SIGNATURES:
        if head[offset : offset + len(magic)] == magic:
            return kind
    if head.startswith(b"PK\x03\x04") and b"word/" in data[:4096]:
        return _DOCX
    suffix = Path(filename).suffix.lower()
    if suffix in _TEXT:
        try:
            data[:4096].decode("utf-8")
            return _TEXT[suffix]
        except UnicodeDecodeError:
            pass
    raise UnsupportedFileError(
        "Unsupported or unrecognised file type",
        details={"supported": ["pdf", "png", "jpg", "tiff", "bmp", "docx", "txt", "md"]},
    )


class UploadStorage:
    """Local upload folder, optionally mirrored to a durable ``FileArchive``.

    Only files saved with ``keep=True`` (collection documents) are archived;
    temporary inputs (parse previews, Document AI) stay local and short-lived.
    """

    def __init__(self, root: Path, max_bytes: int, archive: FileArchive | None = None) -> None:
        self.root = root
        self.max_bytes = max_bytes
        self.archive: FileArchive = archive or NullArchive()

    @staticmethod
    def archive_key(folder: str, path: Path) -> str:
        return f"{folder}/{path.name}"

    def save(
        self, data: bytes, filename: str, *, folder: str, file_id: str, keep: bool = False
    ) -> tuple[Path, FileKind]:
        if not data:
            raise InvalidInputError(f"'{filename}' is empty")
        if len(data) > self.max_bytes:
            raise InvalidInputError(
                f"'{filename}' is {len(data) / 1e6:.1f} MB; the limit is "
                f"{self.max_bytes / 1e6:.0f} MB"
            )
        kind = sniff(data, filename)
        target_dir = self.root / folder
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / f"{file_id}{kind.extension}"
        path.write_bytes(data)
        if keep:
            self.archive.put(self.archive_key(folder, path), data, kind.content_type)
        return path, kind

    def delete_file(self, path: Path, *, folder: str) -> None:
        path.unlink(missing_ok=True)
        self.archive.delete([self.archive_key(folder, path)])

    def delete_folder(self, folder: str, *, archived: bool = False) -> None:
        if archived:
            self.archive.delete_prefix(folder)
        target = self.root / folder
        if target.is_dir():
            for item in target.iterdir():
                item.unlink(missing_ok=True)
            target.rmdir()
