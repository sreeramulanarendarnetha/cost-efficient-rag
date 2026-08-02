"""
Retrieval evaluation: Hit Rate / Recall@k, MRR, nDCG@k, and Context Precision,
computed over the fixed benchmark set in data/eval_dataset.json.

Run:
    python -m eval.evaluate_retrieval --top-k 5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag_pipeline import RagPipeline  # noqa: E402

EVAL_DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "eval_dataset.json"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def load_eval_dataset(path: Path = EVAL_DATASET_PATH) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------
# Per-query metrics
# ----------------------------------------------------------------------------


def compute_recall_at_k(retrieved_ids: list[str], gold_ids: list[str], k: int) -> float:
    """Fraction of gold-relevant chunks that appear in the top-k retrieved results."""
    top_k_retrieved = set(retrieved_ids[:k])
    relevant_set = set(gold_ids)
    if not relevant_set:
        return 0.0
    hits = len(top_k_retrieved.intersection(relevant_set))
    return hits / len(relevant_set)


def compute_hit_rate(retrieved_ids: list[str], gold_ids: list[str], k: int) -> float:
    """1.0 if at least one relevant chunk is in the top-k, else 0.0."""
    top_k_retrieved = set(retrieved_ids[:k])
    relevant_set = set(gold_ids)
    if not relevant_set:
        return 0.0
    return 1.0 if top_k_retrieved.intersection(relevant_set) else 0.0


def compute_mrr(retrieved_ids: list[str], gold_ids: list[str]) -> float:
    """Reciprocal rank of the first relevant chunk in the retrieved list (0 if none found)."""
    relevant_set = set(gold_ids)
    for index, item_id in enumerate(retrieved_ids):
        if item_id in relevant_set:
            return 1.0 / (index + 1)
    return 0.0


def compute_ndcg_at_k(retrieved_ids: list[str], gold_ids: list[str], k: int) -> float:
    """
    Binary-relevance nDCG@k: relevance is 1 if a retrieved chunk is in the gold
    set, else 0. DCG is normalized by the ideal DCG (all relevant chunks ranked
    first) to produce a score in [0, 1].
    """
    relevant_set = set(gold_ids)
    top_k = retrieved_ids[:k]
    dcg = sum((1.0 if doc_id in relevant_set else 0.0) / np.log2(i + 2) for i, doc_id in enumerate(top_k))
    ideal_hits = min(len(relevant_set), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def compute_context_precision(retrieved_ids: list[str], gold_ids: list[str], k: int) -> float:
    """Fraction of the top-k retrieved chunks that are actually relevant (precision, not recall)."""
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    relevant_set = set(gold_ids)
    relevant_count = sum(1 for doc_id in top_k if doc_id in relevant_set)
    return relevant_count / len(top_k)


# ----------------------------------------------------------------------------
# Full benchmark run
# ----------------------------------------------------------------------------


def evaluate_retrieval(top_k: int = 5, dataset_path: Path = EVAL_DATASET_PATH) -> dict[str, Any]:
    dataset = load_eval_dataset(dataset_path)
    pipeline = RagPipeline()

    per_query_results = []
    for item in dataset:
        chunks, retrieval_ms = pipeline.retrieve(item["question"], top_k=top_k)
        retrieved_ids = [c.id for c in chunks]
        gold_ids = item["relevant_chunk_ids"]

        per_query_results.append(
            {
                "question": item["question"],
                "recall_at_k": compute_recall_at_k(retrieved_ids, gold_ids, top_k),
                "hit_rate": compute_hit_rate(retrieved_ids, gold_ids, top_k),
                "mrr": compute_mrr(retrieved_ids, gold_ids),
                "ndcg_at_k": compute_ndcg_at_k(retrieved_ids, gold_ids, top_k),
                "context_precision": compute_context_precision(retrieved_ids, gold_ids, top_k),
                "retrieval_latency_ms": retrieval_ms,
            }
        )

    def _avg(key: str) -> float:
        return float(np.mean([r[key] for r in per_query_results])) if per_query_results else 0.0

    summary = {
        "top_k": top_k,
        "num_questions": len(dataset),
        "avg_recall_at_k": round(_avg("recall_at_k"), 4),
        "avg_hit_rate": round(_avg("hit_rate"), 4),
        "avg_mrr": round(_avg("mrr"), 4),
        "avg_ndcg_at_k": round(_avg("ndcg_at_k"), 4),
        "avg_context_precision": round(_avg("context_precision"), 4),
        "avg_retrieval_latency_ms": round(_avg("retrieval_latency_ms"), 3),
        "per_query": per_query_results,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality against the fixed benchmark set.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--dataset", type=str, default=str(EVAL_DATASET_PATH))
    parser.add_argument("--output", type=str, default=str(RESULTS_DIR / "retrieval_eval_results.json"))
    args = parser.parse_args()

    summary = evaluate_retrieval(top_k=args.top_k, dataset_path=Path(args.dataset))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Evaluated {summary['num_questions']} questions @ top_k={summary['top_k']}")
    print(f"  Hit Rate:          {summary['avg_hit_rate']}")
    print(f"  Recall@k:          {summary['avg_recall_at_k']}")
    print(f"  MRR:               {summary['avg_mrr']}")
    print(f"  nDCG@k:            {summary['avg_ndcg_at_k']}")
    print(f"  Context Precision: {summary['avg_context_precision']}")
    print(f"  Avg retrieval latency (ms): {summary['avg_retrieval_latency_ms']}")
    print(f"Full results written to {out_path}")


if __name__ == "__main__":
    main()
