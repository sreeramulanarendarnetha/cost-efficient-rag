"""
Cost estimation & theoretical scaling model: embedded/self-hosted vector
store vs. a managed cloud vector database, at 100K / 1M / 10M vector scales.

Also aggregates the query log (results/logs/query_log.jsonl) written by
RagPipeline into real p50/p95 latency and per-query cost figures.

Run:
    python -m eval.cost_analysis
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
QUERY_LOG_PATH = Path(__file__).resolve().parent.parent / "results" / "logs" / "query_log.jsonl"

# ----------------------------------------------------------------------------
# Assumptions (see README for full justification)
# ----------------------------------------------------------------------------
BYTES_PER_FLOAT32 = 4
METADATA_BYTES_PER_VECTOR = 500  # ~0.5 KB: doc_id, chunk_id, file_type, source text pointer, etc.
DISK_COST_PER_GB_MONTH = 0.08  # typical cloud block storage (EBS/S3-class), USD
DEFAULT_QUERY_VOLUME_PER_MONTH = 50_000

# Managed vector DB base pod pricing tiers (USD/month), always-on regardless of query volume.
MANAGED_DB_PRICING_TIERS = {
    100_000: 70.00,  # minimal standard pod
    1_000_000: 280.00,  # multiple pods / higher RAM tier
    10_000_000: 1200.00,  # multi-node cluster
}

SCALES = [100_000, 1_000_000, 10_000_000]


def estimate_monthly_cost(vector_count: int, dim: int = 384) -> dict[str, Any]:
    """Estimate disk/RAM cost for the embedded vector DB vs. a managed DB at a given scale."""
    raw_vector_bytes = vector_count * dim * BYTES_PER_FLOAT32
    metadata_bytes = vector_count * METADATA_BYTES_PER_VECTOR
    total_gb = (raw_vector_bytes + metadata_bytes) / (1024**3)

    embedded_storage_cost = total_gb * DISK_COST_PER_GB_MONTH

    if vector_count <= 100_000:
        managed_cost = MANAGED_DB_PRICING_TIERS[100_000]
    elif vector_count <= 1_000_000:
        managed_cost = MANAGED_DB_PRICING_TIERS[1_000_000]
    else:
        managed_cost = MANAGED_DB_PRICING_TIERS[10_000_000]

    savings_pct = (1 - (embedded_storage_cost / managed_cost)) * 100 if managed_cost > 0 else 0.0

    return {
        "vector_count": vector_count,
        "embedding_dim": dim,
        "storage_size_gb": round(total_gb, 4),
        "embedded_db_monthly_cost_usd": round(embedded_storage_cost, 4),
        "managed_db_monthly_cost_usd": managed_cost,
        "savings_usd": round(managed_cost - embedded_storage_cost, 2),
        "savings_percentage": round(savings_pct, 2),
    }


def build_cost_table(dim: int = 384, scales: list[int] = SCALES) -> list[dict[str, Any]]:
    return [estimate_monthly_cost(n, dim=dim) for n in scales]


# ----------------------------------------------------------------------------
# Real latency/cost from the query log
# ----------------------------------------------------------------------------


def load_query_log(path: Path = QUERY_LOG_PATH) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def analyze_query_log(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {
            "num_queries": 0,
            "p50_total_latency_ms": None,
            "p95_total_latency_ms": None,
            "avg_estimated_cost_usd": None,
            "total_estimated_cost_usd": None,
            "fallback_rate": None,
        }
    total_latencies = [r["total_latency_ms"] for r in records]
    costs = [r["estimated_cost_usd"] for r in records]
    fallback_flags = [r["used_fallback"] for r in records]
    return {
        "num_queries": len(records),
        "p50_total_latency_ms": round(float(np.percentile(total_latencies, 50)), 3),
        "p95_total_latency_ms": round(float(np.percentile(total_latencies, 95)), 3),
        "avg_estimated_cost_usd": round(float(np.mean(costs)), 6),
        "total_estimated_cost_usd": round(float(np.sum(costs)), 4),
        "fallback_rate": round(sum(fallback_flags) / len(fallback_flags), 4),
    }


def project_monthly_query_cost(avg_cost_per_query: float, monthly_queries: int = DEFAULT_QUERY_VOLUME_PER_MONTH) -> float:
    return round(avg_cost_per_query * monthly_queries, 2)


# ----------------------------------------------------------------------------
# Markdown report
# ----------------------------------------------------------------------------


def render_markdown_table(cost_rows: list[dict[str, Any]], log_summary: dict[str, Any]) -> str:
    lines = [
        "# Cost & Latency Benchmark",
        "",
        "## Storage cost: embedded vector store vs. managed vector DB",
        "",
        "| Vectors | Storage (GB) | Embedded DB $/mo | Managed DB $/mo | Savings | Savings % |",
        "|---|---|---|---|---|---|",
    ]
    for row in cost_rows:
        lines.append(
            f"| {row['vector_count']:,} | {row['storage_size_gb']} | "
            f"${row['embedded_db_monthly_cost_usd']} | ${row['managed_db_monthly_cost_usd']} | "
            f"${row['savings_usd']} | {row['savings_percentage']}% |"
        )

    lines += [
        "",
        "**Assumptions:** 384-dim float32 vectors (~1.54 KB/vector) + ~0.5 KB metadata/vector; "
        f"disk storage at ${DISK_COST_PER_GB_MONTH}/GB/month; managed DB base pod pricing of "
        f"${MANAGED_DB_PRICING_TIERS[100_000]}/mo, ${MANAGED_DB_PRICING_TIERS[1_000_000]}/mo, and "
        f"${MANAGED_DB_PRICING_TIERS[10_000_000]}/mo at the 100K/1M/10M tiers respectively "
        "(these exclude the managed DB's own read/write-unit charges, which would widen the gap further).",
        "",
        "## Query latency & generation cost (from results/logs/query_log.jsonl)",
        "",
    ]
    if log_summary["num_queries"] == 0:
        lines.append("_No queries logged yet — run some `/query` calls or the eval harness first._")
    else:
        lines += [
            f"- Queries logged: **{log_summary['num_queries']}**",
            f"- p50 total latency: **{log_summary['p50_total_latency_ms']} ms**",
            f"- p95 total latency: **{log_summary['p95_total_latency_ms']} ms**",
            f"- Avg cost/query: **${log_summary['avg_estimated_cost_usd']}**",
            f"- Total cost so far: **${log_summary['total_estimated_cost_usd']}**",
            f"- Fallback rate: **{log_summary['fallback_rate']}**",
            "",
            f"Projected at {DEFAULT_QUERY_VOLUME_PER_MONTH:,} queries/month: "
            f"**${project_monthly_query_cost(log_summary['avg_estimated_cost_usd'] or 0, DEFAULT_QUERY_VOLUME_PER_MONTH)}/month** "
            "in LLM generation cost (embedding + retrieval cost is ~$0 with the embedded store).",
        ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cost & scale analysis for the RAG vector store and query pipeline.")
    parser.add_argument("--dim", type=int, default=384)
    parser.add_argument("--output-json", type=str, default=str(RESULTS_DIR / "cost_benchmark.json"))
    parser.add_argument("--output-md", type=str, default=str(RESULTS_DIR / "cost_benchmark_table.md"))
    args = parser.parse_args()

    cost_rows = build_cost_table(dim=args.dim)
    log_records = load_query_log()
    log_summary = analyze_query_log(log_records)

    combined = {"cost_by_scale": cost_rows, "query_log_summary": log_summary}

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)

    out_md = Path(args.output_md)
    out_md.write_text(render_markdown_table(cost_rows, log_summary), encoding="utf-8")

    for row in cost_rows:
        print(
            f"{row['vector_count']:>10,} vectors -> embedded ${row['embedded_db_monthly_cost_usd']}/mo "
            f"vs managed ${row['managed_db_monthly_cost_usd']}/mo ({row['savings_percentage']}% savings)"
        )
    print(f"\nJSON written to {out_json}")
    print(f"Markdown table written to {out_md}")


if __name__ == "__main__":
    main()
