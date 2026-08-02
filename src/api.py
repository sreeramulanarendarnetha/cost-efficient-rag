"""
FastAPI application exposing /ingest and /query.

Run with:
    uvicorn src.api:app --reload
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import get_settings
from src.ingestion import ingest_directory, ingest_file
from src.logger import get_logger
from src.rag_pipeline import RagPipeline
from src.vector_store import get_vector_store

app = FastAPI(title="Cost-Efficient RAG", version="1.0.0")
logger = get_logger()

_pipeline: RagPipeline | None = None


def get_pipeline() -> RagPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RagPipeline()
    return _pipeline


class IngestRequest(BaseModel):
    path: str = Field(..., description="Path to a file or directory under data/raw_documents/")
    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None


class IngestResponse(BaseModel):
    files_processed: int
    new_chunks_ingested: int
    total_vectors_in_store: int


class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    metadata_filter: Optional[dict[str, Any]] = None


class Citation(BaseModel):
    id: str
    source: str
    chunk_index: int
    file_type: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    used_fallback: bool
    citations: list[Citation]
    retrieval_latency_ms: float
    generation_latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float


@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest) -> IngestResponse:
    pipeline = get_pipeline()
    target = Path(req.path)
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Path not found: {req.path}")

    existing_ids = pipeline.vector_store.existing_ids()
    if target.is_dir():
        records = ingest_directory(target, existing_ids, req.chunk_size, req.chunk_overlap)
        files_processed = sum(1 for p in target.rglob("*") if p.is_file())
    else:
        records = ingest_file(target, existing_ids, req.chunk_size, req.chunk_overlap)
        files_processed = 1

    if records:
        embeddings = pipeline.embedder.embed([r.text for r in records])
        rows = [
            {
                "id": r.id,
                "vector": embeddings[i],
                "text": r.text,
                "source": r.source,
                "chunk_index": r.chunk_index,
                "file_type": r.file_type,
            }
            for i, r in enumerate(records)
        ]
        pipeline.vector_store.upsert(rows)

    return IngestResponse(
        files_processed=files_processed,
        new_chunks_ingested=len(records),
        total_vectors_in_store=pipeline.vector_store.count(),
    )


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    pipeline = get_pipeline()
    result = pipeline.query(req.query, top_k=req.top_k, metadata_filter=req.metadata_filter)
    return QueryResponse(
        answer=result.answer,
        used_fallback=result.used_fallback,
        citations=[
            Citation(id=c.id, source=c.source, chunk_index=c.chunk_index, file_type=c.file_type, score=c.score)
            for c in result.retrieved_chunks
        ],
        retrieval_latency_ms=result.retrieval_latency_ms,
        generation_latency_ms=result.generation_latency_ms,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        estimated_cost_usd=result.estimated_cost_usd,
    )


@app.get("/health")
def health() -> dict[str, Any]:
    settings = get_settings()
    return {
        "status": "ok",
        "embedding_backend": settings.embedding_backend,
        "vector_store_path": settings.vector_store_path,
    }
