"""
Logging setup for latency, token usage, and query-level observability.

Two things happen here:
1. A human-readable rotating log file via loguru (or stdlib logging if
   loguru isn't installed — see the fallback below).
2. A structured JSONL "query log" (results/logs/query_log.jsonl) with one
   line per /query request, used later for p50/p95 latency & cost analysis.
"""
from __future__ import annotations

import json
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Iterator

from src.config import get_settings

try:
    from loguru import logger as _loguru_logger

    _HAS_LOGURU = True
except ImportError:  # pragma: no cover - fallback keeps the module import-safe
    import logging as _stdlib_logging

    _loguru_logger = _stdlib_logging.getLogger("cost_efficient_rag")
    _HAS_LOGURU = False


def get_logger():
    """Return a configured logger. Call once at process start; safe to call repeatedly."""
    settings = get_settings()
    if _HAS_LOGURU:
        _loguru_logger.remove()
        _loguru_logger.add(sys.stderr, level=settings.log_level)
        _loguru_logger.add(
            settings.log_path / "app.log",
            rotation="10 MB",
            retention=5,
            level=settings.log_level,
        )
    else:  # pragma: no cover
        _stdlib_logging.basicConfig(level=settings.log_level)
    return _loguru_logger


@dataclass
class QueryMetrics:
    """One record per /query call. Serialized to JSONL for later cost/latency analysis."""

    query: str
    top_k: int
    num_chunks_retrieved: int
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    used_fallback: bool
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class QueryLogger:
    """Appends QueryMetrics records to a JSONL file for downstream analysis."""

    def __init__(self, path: Path | None = None):
        settings = get_settings()
        self.path = path or (settings.log_path / "query_log.jsonl")

    def log(self, metrics: QueryMetrics) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(metrics.to_dict()) + "\n")

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with open(self.path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]


@contextmanager
def timed() -> Iterator[dict[str, float]]:
    """Usage: with timed() as t: ...; t['ms'] holds elapsed milliseconds after the block."""
    start = time.perf_counter()
    box: dict[str, float] = {}
    try:
        yield box
    finally:
        box["ms"] = (time.perf_counter() - start) * 1000.0
