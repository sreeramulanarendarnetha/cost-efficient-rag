"""
Zero-extra-dependency CLI, useful for local testing or environments where
FastAPI/uvicorn aren't installed. Mirrors the /ingest and /query endpoints.

Usage:
    python -m src.cli ingest data/raw_documents
    python -m src.cli query "What is idempotent ingestion?" --top-k 3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.ingestion import ingest_directory, ingest_file
from src.rag_pipeline import RagPipeline


def cmd_ingest(args: argparse.Namespace) -> None:
    pipeline = RagPipeline()
    target = Path(args.path)
    if not target.exists():
        raise SystemExit(f"Path not found: {args.path}")

    existing_ids = pipeline.vector_store.existing_ids()
    if target.is_dir():
        records = ingest_directory(target, existing_ids, args.chunk_size, args.chunk_overlap)
    else:
        records = ingest_file(target, existing_ids, args.chunk_size, args.chunk_overlap)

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

    print(
        json.dumps(
            {
                "new_chunks_ingested": len(records),
                "total_vectors_in_store": pipeline.vector_store.count(),
            },
            indent=2,
        )
    )


def cmd_query(args: argparse.Namespace) -> None:
    pipeline = RagPipeline()
    result = pipeline.query(args.query, top_k=args.top_k)
    print(
        json.dumps(
            {
                "answer": result.answer,
                "used_fallback": result.used_fallback,
                "citations": [
                    {"id": c.id, "source": c.source, "chunk_index": c.chunk_index, "score": round(c.score, 4)}
                    for c in result.retrieved_chunks
                ],
                "retrieval_latency_ms": round(result.retrieval_latency_ms, 2),
                "generation_latency_ms": round(result.generation_latency_ms, 2),
                "estimated_cost_usd": round(result.estimated_cost_usd, 6),
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Cost-Efficient RAG CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest a file or directory")
    p_ingest.add_argument("path")
    p_ingest.add_argument("--chunk-size", type=int, default=None)
    p_ingest.add_argument("--chunk-overlap", type=int, default=None)
    p_ingest.set_defaults(func=cmd_ingest)

    p_query = sub.add_parser("query", help="Ask a question")
    p_query.add_argument("query")
    p_query.add_argument("--top-k", type=int, default=5)
    p_query.set_defaults(func=cmd_query)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
