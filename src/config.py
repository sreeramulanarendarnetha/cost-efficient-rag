"""
Environment variable loading & application configuration.

All tunables live here and are sourced from `.env` (see .env.example).
Nothing is hardcoded elsewhere in the codebase.

Implemented with a plain dataclass + python-dotenv rather than
pydantic-settings so the project has one less hard dependency; if
pydantic-settings is installed, feel free to swap this for the
BaseSettings version noted in the README for stricter validation.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover - .env loading is a convenience, not a hard requirement
    pass


def _env_str(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _env_int(key: str, default: int) -> int:
    val = os.environ.get(key)
    return int(val) if val is not None and val != "" else default


def _env_float(key: str, default: float) -> float:
    val = os.environ.get(key)
    return float(val) if val is not None and val != "" else default


@dataclass
class Settings:
    # --- LLM provider ---
    openai_api_key: str
    google_api_key: str
    generation_model: str
    judge_model: str

    # --- Vector store ---
    vector_store_path: str
    vector_store_table: str

    # --- Embeddings ---
    embedding_backend: str
    embedding_model_name: str
    embedding_dim: int

    # --- Chunking ---
    default_chunk_size: int
    default_chunk_overlap: int

    # --- Retrieval ---
    default_top_k: int
    fallback_similarity_threshold: float

    # --- App ---
    log_level: str
    log_dir: str

    @property
    def vector_store_dir(self) -> Path:
        p = Path(self.vector_store_path)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def log_path(self) -> Path:
        p = Path(self.log_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p


def _build_settings() -> Settings:
    return Settings(
        openai_api_key=_env_str("OPENAI_API_KEY", ""),
        google_api_key=_env_str("GOOGLE_API_KEY", _env_str("GEMINI_API_KEY", "")),
        generation_model=_env_str("GENERATION_MODEL", "gpt-4o-mini"),
        judge_model=_env_str("JUDGE_MODEL", "gpt-4o-mini"),
        vector_store_path=_env_str("VECTOR_STORE_PATH", "./data/lancedb_store"),
        vector_store_table=_env_str("VECTOR_STORE_TABLE", "rag_chunks"),
        embedding_backend=_env_str("EMBEDDING_BACKEND", "local"),
        embedding_model_name=_env_str("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2"),
        embedding_dim=_env_int("EMBEDDING_DIM", 384),
        default_chunk_size=_env_int("DEFAULT_CHUNK_SIZE", 500),
        default_chunk_overlap=_env_int("DEFAULT_CHUNK_OVERLAP", 50),
        default_top_k=_env_int("DEFAULT_TOP_K", 5),
        fallback_similarity_threshold=_env_float("FALLBACK_SIMILARITY_THRESHOLD", 0.25),
        log_level=_env_str("LOG_LEVEL", "INFO"),
        log_dir=_env_str("LOG_DIR", "./results/logs"),
    )


_settings: Settings | None = None


def get_settings() -> Settings:
    """Singleton accessor so the whole app shares one config instance."""
    global _settings
    if _settings is None:
        _settings = _build_settings()
    return _settings


def reload_settings() -> Settings:
    """Force re-read of environment (useful in tests that monkeypatch os.environ)."""
    global _settings
    _settings = _build_settings()
    return _settings
