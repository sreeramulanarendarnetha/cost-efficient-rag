# Cost & Latency Benchmark

## Storage cost: embedded vector store vs. managed vector DB

| Vectors | Storage (GB) | Embedded DB $/mo | Managed DB $/mo | Savings | Savings % |
|---|---|---|---|---|---|
| 100,000 | 0.1896 | $0.0152 | $70.0 | $69.98 | 99.98% |
| 1,000,000 | 1.8962 | $0.1517 | $280.0 | $279.85 | 99.95% |
| 10,000,000 | 18.9617 | $1.5169 | $1200.0 | $1198.48 | 99.87% |

**Assumptions:** 384-dim float32 vectors (~1.54 KB/vector) + ~0.5 KB metadata/vector; disk storage at $0.08/GB/month; managed DB base pod pricing of $70.0/mo, $280.0/mo, and $1200.0/mo at the 100K/1M/10M tiers respectively (these exclude the managed DB's own read/write-unit charges, which would widen the gap further).

## Query latency & generation cost (from results/logs/query_log.jsonl)

- Queries logged: **31**
- p50 total latency: **198.46 ms**
- p95 total latency: **9596.812 ms**
- Avg cost/query: **$7.2e-05**
- Total cost so far: **$0.0022**
- Fallback rate: **0.5161**

Projected at 50,000 queries/month: **$3.6/month** in LLM generation cost (embedding + retrieval cost is ~$0 with the embedded store).