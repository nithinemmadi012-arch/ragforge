"""Logging: colored console output + rotating log files, configured from .env.

Handlers
--------
* console:     human-friendly, colored by level (``RAGFORGE_LOG_TO_CONSOLE``)
* main file:   ``<log_dir>/ragforge.log``, every record >= ``RAGFORGE_LOG_LEVEL``
* error file:  ``<log_dir>/ragforge.error.log``, WARNING and above only, so
  problems are easy to find without scrolling through INFO noise
Files rotate by size (``RAGFORGE_LOG_MAX_MB`` / ``RAGFORGE_LOG_BACKUP_COUNT``)
and can be written as plain text or JSON lines (``RAGFORGE_LOG_FILE_FORMAT``).

Every record carries a ``request_id`` (set per HTTP request by the API
middleware, or per background job) so a whole request can be traced with grep.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from contextvars import ContextVar
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from app.core.config import Settings

#: Correlation id for the current request / job ("-" outside of one).
request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

_TEXT_FORMAT = (
    "%(asctime)s | %(levelname)-8s | %(request_id)-12s | %(name)s:%(lineno)d | %(message)s"
)
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_MARKER = "_ragforge_handler"

_NOISY_LOGGERS = (
    "httpx",
    "httpcore",
    "urllib3",
    "sentence_transformers",
    "multipart",
    "PIL",
    "filelock",
    "huggingface_hub",
    "watchfiles",
)


class RequestIdFilter(logging.Filter):
    """Injects the current request id into every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


class ColorFormatter(logging.Formatter):
    _COLORS: ClassVar[dict[int, str]] = {
        logging.DEBUG: "\033[36m",  # cyan
        logging.INFO: "\033[32m",  # green
        logging.WARNING: "\033[33m",  # yellow
        logging.ERROR: "\033[31m",  # red
        logging.CRITICAL: "\033[1;41m",  # bold, red background
    }
    _DIM, _RESET = "\033[2m", "\033[0m"

    def __init__(self, use_color: bool) -> None:
        super().__init__(_TEXT_FORMAT, _DATE_FORMAT)
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        if not self.use_color:
            return super().format(record)
        color = self._COLORS.get(record.levelno, "")
        original = record.levelname
        record.levelname = f"{color}{original:<8}{self._RESET}"
        try:
            line = super().format(record)
        finally:
            record.levelname = original
        # dim the timestamp so the message stands out
        stamp_end = line.find(" | ")
        return f"{self._DIM}{line[:stamp_end]}{self._RESET}{line[stamp_end:]}"


class JsonFormatter(logging.Formatter):
    """One JSON object per line, for log shippers (Loki, ELK, CloudWatch...)."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "module": record.module,
            "line": record.lineno,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        extra = getattr(record, "data", None)
        if isinstance(extra, dict):
            payload["data"] = extra
        return json.dumps(payload, ensure_ascii=False, default=str)


def _supports_color(stream: object) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    isatty = getattr(stream, "isatty", None)
    if not (isatty and isatty()):
        return False
    if sys.platform == "win32":
        os.system("")  # enables ANSI escape processing in Windows consoles
    return True


def _file_handler(path: Path, level: int, settings: Settings) -> RotatingFileHandler:
    handler = RotatingFileHandler(
        path,
        maxBytes=settings.log_max_mb * 1024 * 1024,
        backupCount=settings.log_backup_count,
        encoding="utf-8",
        delay=True,  # don't create the file until the first record
    )
    handler.setLevel(level)
    if settings.log_file_format == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter(_TEXT_FORMAT, _DATE_FORMAT))
    return handler


def configure_logging(settings: Settings) -> None:
    """(Re)configure the root logger. Safe to call more than once."""
    level = logging.getLevelName(settings.log_level.upper())
    if not isinstance(level, int):
        level = logging.INFO

    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, _MARKER, False):
            root.removeHandler(handler)
            handler.close()

    handlers: list[logging.Handler] = []
    if settings.log_to_console:
        console = logging.StreamHandler(sys.stdout)
        console.setLevel(level)
        console.setFormatter(
            ColorFormatter(settings.log_console_color and _supports_color(sys.stdout))
        )
        handlers.append(console)

    if settings.log_to_file:
        log_dir = Path(settings.log_dir).expanduser()
        log_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(_file_handler(log_dir / settings.log_file_name, level, settings))
        handlers.append(
            _file_handler(log_dir / settings.log_error_file_name, logging.WARNING, settings)
        )

    request_filter = RequestIdFilter()
    for handler in handlers:
        handler.addFilter(request_filter)
        setattr(handler, _MARKER, True)
        root.addHandler(handler)
    root.setLevel(level)

    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(max(level, logging.WARNING))
    # Let uvicorn's loggers flow through our handlers instead of its own
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uv_logger = logging.getLogger(name)
        uv_logger.handlers.clear()
        uv_logger.propagate = True
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)  # our middleware logs requests

    logging.getLogger(__name__).info(
        "Logging configured: level=%s console=%s file=%s",
        settings.log_level.upper(),
        settings.log_to_console,
        (Path(settings.log_dir) / settings.log_file_name).resolve()
        if settings.log_to_file
        else "off",
    )


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
