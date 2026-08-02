"""
Document ingestion pipeline.

Responsibilities:
  1. Load raw text out of PDF / HTML / Markdown files.
  2. Split text into overlapping chunks (recursive character splitting).
  3. Compute a deterministic SHA-256 chunk ID so re-ingesting the same
     file never creates duplicate vectors (idempotence).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from src.config import get_settings

# ----------------------------------------------------------------------------
# File loaders
# ----------------------------------------------------------------------------

SUPPORTED_EXTENSIONS = {".pdf", ".html", ".htm", ".md", ".markdown", ".txt"}


def load_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def load_html(path: Path) -> str:
    from bs4 import BeautifulSoup

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        soup = BeautifulSoup(f.read(), "html.parser")
    # Strip script/style noise before extracting visible text.
    for tag in soup(["script", "style"]):
        tag.decompose()
    return soup.get_text(separator="\n")


def load_markdown(path: Path) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    try:
        import markdown as md_lib
        from bs4 import BeautifulSoup

        html = md_lib.markdown(raw)
        return BeautifulSoup(html, "html.parser").get_text(separator="\n")
    except ImportError:  # pragma: no cover - degrade gracefully to raw markdown
        return raw


def load_text(path: Path) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


_LOADERS = {
    ".pdf": load_pdf,
    ".html": load_html,
    ".htm": load_html,
    ".md": load_markdown,
    ".markdown": load_markdown,
    ".txt": load_text,
}


def load_document(path: Path) -> str:
    ext = path.suffix.lower()
    if ext not in _LOADERS:
        raise ValueError(f"Unsupported file type: {ext} ({path}). Supported: {SUPPORTED_EXTENSIONS}")
    return _LOADERS[ext](path)


def file_type_of(path: Path) -> str:
    ext = path.suffix.lower()
    return {"pdf": "pdf", "html": "html", "htm": "html", "md": "md", "markdown": "md", "txt": "txt"}.get(
        ext.lstrip("."), ext.lstrip(".")
    )


# ----------------------------------------------------------------------------
# Chunking (recursive character splitter)
# ----------------------------------------------------------------------------

# Separators tried in priority order — paragraph, then line, then sentence, then word.
_DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def recursive_character_split(
    text: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    separators: list[str] | None = None,
) -> list[str]:
    """
    Split `text` into chunks of at most `chunk_size` characters, trying to
    break on the largest available separator first, with `chunk_overlap`
    characters repeated between consecutive chunks for context continuity.
    """
    settings = get_settings()
    chunk_size = chunk_size or settings.default_chunk_size
    chunk_overlap = chunk_overlap or settings.default_chunk_overlap
    separators = separators or _DEFAULT_SEPARATORS

    text = text.strip()
    if not text:
        return []

    def _split(text: str, seps: list[str]) -> list[str]:
        if len(text) <= chunk_size:
            return [text] if text.strip() else []
        if not seps:
            # No separator left small enough: hard-cut.
            return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

        sep, rest_seps = seps[0], seps[1:]
        parts = text.split(sep) if sep else list(text)

        chunks: list[str] = []
        current = ""
        for part in parts:
            candidate = (current + sep + part) if current else part
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                if len(part) > chunk_size:
                    # This single part is still too big — recurse with a finer separator.
                    chunks.extend(_split(part, rest_seps))
                    current = ""
                else:
                    current = part
        if current:
            chunks.append(current)
        return chunks

    raw_chunks = _split(text, separators)

    if chunk_overlap <= 0 or len(raw_chunks) <= 1:
        return raw_chunks

    # Apply overlap: prepend the tail of the previous chunk to the next one.
    overlapped = [raw_chunks[0]]
    for prev, cur in zip(raw_chunks, raw_chunks[1:]):
        tail = prev[-chunk_overlap:] if len(prev) > chunk_overlap else prev
        overlapped.append((tail + " " + cur).strip())
    return overlapped


# ----------------------------------------------------------------------------
# Idempotent chunk ID + deduplication
# ----------------------------------------------------------------------------


def generate_chunk_id(source_path: str, chunk_index: int, text: str) -> str:
    """Deterministic content hash: same file + same chunk position + same text -> same ID."""
    raw_identifier = f"{source_path}_{chunk_index}_{text}"
    return hashlib.sha256(raw_identifier.encode("utf-8")).hexdigest()


@dataclass
class ChunkRecord:
    id: str
    text: str
    source: str
    chunk_index: int
    file_type: str


def process_and_deduplicate(
    chunks: Iterable[str],
    source_path: str,
    file_type: str,
    existing_ids: set[str],
) -> list[ChunkRecord]:
    """Build ChunkRecords for chunks whose ID is not already present in the vector store."""
    new_records: list[ChunkRecord] = []
    for idx, text in enumerate(chunks):
        chunk_id = generate_chunk_id(source_path, idx, text)
        if chunk_id not in existing_ids:
            new_records.append(
                ChunkRecord(id=chunk_id, text=text, source=source_path, chunk_index=idx, file_type=file_type)
            )
    return new_records


def ingest_file(
    path: Path,
    existing_ids: set[str],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[ChunkRecord]:
    """Load, chunk, hash, and deduplicate a single file. Returns only NEW chunk records."""
    text = load_document(path)
    chunks = recursive_character_split(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return process_and_deduplicate(chunks, source_path=str(path), file_type=file_type_of(path), existing_ids=existing_ids)


def ingest_directory(
    directory: Path,
    existing_ids: set[str],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[ChunkRecord]:
    """Ingest every supported file under `directory` (non-recursive dedup state shared across files)."""
    all_records: list[ChunkRecord] = []
    seen = set(existing_ids)  # local copy so within-batch duplicates are also caught
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            records = ingest_file(path, existing_ids=seen, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            for r in records:
                seen.add(r.id)
            all_records.extend(records)
    return all_records
