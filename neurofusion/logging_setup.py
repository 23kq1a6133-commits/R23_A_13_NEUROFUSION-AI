"""Logging with automatic credential redaction and an in-memory ring buffer.

Every handler uses :class:`RedactingFormatter`, which runs the *final* text
(message and traceback) through ``redact_text``. Even if some library or
future code logs a raw RTSP URL, the password never reaches a file or the UI.
"""
from __future__ import annotations

import logging
import threading
from collections import deque
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path

from neurofusion.camera_sources.url_utils import redact_text

ROOT_LOGGER_NAME = "neurofusion"
_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_setup_lock = threading.Lock()
_memory_handler: "MemoryLogHandler | None" = None


class RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:  # noqa: A003
        return redact_text(super().format(record))


@dataclass(frozen=True)
class LogEntry:
    timestamp: float
    level: str
    levelno: int
    logger: str
    message: str  # already formatted and redacted

    def line(self) -> str:
        return self.message


class MemoryLogHandler(logging.Handler):
    """Keeps the most recent log records for the dashboard."""

    def __init__(self, capacity: int = 500):
        super().__init__()
        self._entries: deque[LogEntry] = deque(maxlen=capacity)
        self.setFormatter(RedactingFormatter(_FORMAT))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._entries.append(
                LogEntry(record.created, record.levelname, record.levelno, record.name, self.format(record))
            )
        except Exception:  # noqa: BLE001
            self.handleError(record)

    def get_entries(self, min_level: int = logging.NOTSET, limit: int = 100) -> list[LogEntry]:
        entries = [e for e in list(self._entries) if e.levelno >= min_level]
        return entries[-limit:]

    def get_errors(self, limit: int = 20) -> list[LogEntry]:
        return self.get_entries(logging.WARNING, limit)

    def clear(self) -> None:
        self._entries.clear()


def setup_logging(
    level: str = "INFO",
    log_file: str | Path | None = None,
    memory_capacity: int = 500,
) -> MemoryLogHandler:
    """Configure the ``neurofusion`` logger once; later calls return the same handler."""
    global _memory_handler
    with _setup_lock:
        logger = logging.getLogger(ROOT_LOGGER_NAME)
        if _memory_handler is not None:
            logger.setLevel(level.upper())
            return _memory_handler
        logger.setLevel(level.upper())
        logger.propagate = False
        formatter = RedactingFormatter(_FORMAT)

        console = logging.StreamHandler()
        console.setFormatter(formatter)
        logger.addHandler(console)

        if log_file:
            path = Path(log_file)
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                file_handler = RotatingFileHandler(path, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
                file_handler.setFormatter(formatter)
                logger.addHandler(file_handler)
            except OSError as exc:
                logger.warning("Log file %s is not writable (%s); logging to console only.", path.name, exc.__class__.__name__)

        _memory_handler = MemoryLogHandler(memory_capacity)
        logger.addHandler(_memory_handler)
        return _memory_handler


def get_memory_handler() -> MemoryLogHandler | None:
    return _memory_handler
