# Cost-Efficient RAG Application

A Retrieval-Augmented Generation system built around one core constraint:
**no always-on, paid vector database.** Everything runs on an embedded,
disk-backed vector store, with idempotent ingestion, grounded citation-based
answers, and a full evaluation harness (retrieval quality, answer quality,
cost, and latency).

## 1. Architecture

```
                ┌─────────────┐      ┌───────────────┐      ┌──────────────┐
  PDF/HTML/MD ─▶│  ingestion  │─────▶│ embedder      │─────▶│ vector_store │
                │ (chunk+hash)│      │ (local/OpenAI)│      │  (LanceDB /  │
                └─────────────┘      └───────────────┘      │  NumPy flat) │
                                                             └──────┬───────┘
                                                                    │ top-k
  query ────────▶ embedder ─────────────────────────────────────────┘
                                                                    ▼
                                                          ┌───────────────────┐
                                                          │  rag_pipeline      │
                                                          │  threshold check   │
                                                          │  prompt + citation │
                                                          │  LLM generation    │
                                                          └─────────┬─────────┘
                                                                    ▼
                                                     answer + citations + metrics
                                                     (logged to query_log.jsonl)
```

Two entry points sit on top of `RagPipeline`: a FastAPI service (`src/api.py`,
`POST /ingest`, `POST /query`) and a dependency-free CLI (`src/cli.py`).

## 2. Why an embedded vector store

Managed vector databases (Pinecone, Weaviate Cloud, etc.) charge a base pod
fee just to stay running — commonly $70–$300+/month before a single query is
served. This project uses **LanceDB**, an embedded, disk-backed vector store
that runs inside the application process: zero idle compute cost, storage
billed only for what's actually stored (~$0.08/GB/month on typical cloud
block storage). See `results/cost_benchmark_table.md` for the full
100K/1M/10M comparison — the embedded store is >99% cheaper at every scale
tested, before even counting the managed DB's read/write-unit charges.

## 3. Idempotent ingestion

Every chunk gets a deterministic ID:

```
chunk_id = SHA256(source_path + chunk_index + chunk_text)
```

Before upserting, the pipeline checks this ID against the vector store's
existing IDs and skips anything already present. Re-running ingestion on the
same files is always a no-op after the first pass — verified in
`tests/test_ingestion_and_metrics.py` and by hand:

```
$ python -m src.cli ingest data/raw_documents
{"new_chunks_ingested": 20, "total_vectors_in_store": 20}
$ python -m src.cli ingest data/raw_documents   # run again
{"new_chunks_ingested": 0, "total_vectors_in_store": 20}
```

## 4. Grounded QA & fallback

The system prompt requires every claim to be cited as
`[Doc: <source>, Chunk: <chunk_index>]`. If the top retrieved chunk's
cosine similarity falls below `FALLBACK_SIMILARITY_THRESHOLD` (default
0.25), or nothing is retrieved at all, the pipeline **never calls the LLM**
and returns a fixed message instead — this is a hard gate in
`rag_pipeline.py`, not something the model is merely asked to do.

## 5. Running it offline (no API keys, no network)

This repo is fully runnable without `OPENAI_API_KEY`, `lancedb`, or
`sentence-transformers` installed — every external dependency has a
documented, swappable fallback:

| Component | Production backend | Offline fallback | Where |
|---|---|---|---|
| Vector store | `LanceDBVectorStore` | `NumpyFlatVectorStore` (pickle-backed, brute-force cosine) | `src/vector_store.py` |
| Embeddings | `LocalSentenceTransformerEmbedder` / `OpenAIEmbedder` / `GeminiEmbedder` | `DeterministicHashEmbedder` (hashing-trick bag-of-words) | `src/vector_store.py` |
| Generation | OpenAI or Gemini chat completion | extractive stub (returns best-matching chunk) | `src/rag_pipeline.py` |
| Judge (faithfulness/relevance) | OpenAI or Gemini chat completion | lexical-overlap heuristic | `eval/evaluate_answer.py` |
| Config | — | plain dataclass + `python-dotenv` (no `pydantic` required) | `src/config.py` |

**Swap to production**: install `sentence-transformers`/`lancedb`/`openai`/`google-genai`,
set `EMBEDDING_BACKEND=local` (or `openai`/`gemini`) and `OPENAI_API_KEY` **or**
`GOOGLE_API_KEY` (alias `GEMINI_API_KEY`) in `.env`. If a Google key is set,
generation and judging use Gemini ahead of OpenAI automatically — see
`RagPipeline._default_llm_call` and `eval/evaluate_answer.py:_call_judge`.
No application code changes needed — the factories in `vector_store.py` and
`rag_pipeline.py` pick the real backend automatically once it's importable
and configured.

⚠️ The offline fallbacks exist so the pipeline is testable end-to-end
without credentials. The hash embedder is lexical, not semantic — real
retrieval-quality numbers require a real embedding model. The eval numbers
in `results/` were produced with the offline fallbacks and should be
re-run with real backends before drawing conclusions about actual RAG
quality.

## 6. Setup

```bash
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env           # fill in OPENAI_API_KEY or GOOGLE_API_KEY for production use
```

> ⚠️ Never commit `.env` or paste a real key into a chat/issue/PR — treat any
> key that leaks that way as compromised and rotate it immediately in the
> provider's console.

## 7. Usage

**CLI (works with zero extra dependencies beyond numpy/pandas):**

```bash
python -m src.cli ingest data/raw_documents
python -m src.cli query "How is a chunk ID computed?" --top-k 3
```

**FastAPI (requires fastapi/uvicorn/pydantic):**

```bash
uvicorn src.api:app --reload
curl -X POST localhost:8000/ingest -H "Content-Type: application/json" \
     -d '{"path": "data/raw_documents"}'
curl -X POST localhost:8000/query -H "Content-Type: application/json" \
     -d '{"query": "What retrieval metrics does this project use?", "top_k": 5}'
```

## 8. Evaluation

```bash
python -m eval.evaluate_retrieval --top-k 5   # Recall@k, Hit Rate, MRR, nDCG@k, Context Precision
python -m eval.evaluate_answer --top-k 5      # Faithfulness, Relevance (LLM-as-judge)
python -m eval.cost_analysis                  # 100K/1M/10M cost table + real p50/p95 latency
python -m unittest discover -s tests -v       # 21 unit tests, no network/keys required
```

`data/eval_dataset.json` holds 15 fixed questions with gold answers and gold
`relevant_chunk_ids`, generated against the sample corpus in
`data/raw_documents/` (one markdown, one HTML, one PDF file). Results land in
`results/eval_results.json`, `results/retrieval_eval_results.json`,
`results/answer_eval_results.json`, and `results/cost_benchmark_table.md`.

### Current results (offline fallback embedder/judge — see §5 caveat)

| Metric | Value |
|---|---|
| Hit Rate @5 | 0.667 |
| Recall@5 | 0.578 |
| MRR | 0.319 |
| nDCG@5 | 0.373 |
| Context Precision @5 | 0.147 |
| Avg Faithfulness (heuristic judge) | 0.713 |
| Avg Relevance (heuristic judge) | 0.042 |
| Fallback rate | 0.40 |

These numbers reflect the **lexical hash embedder**, not a real semantic
model — they're a smoke test proving the harness computes each metric
correctly (see `tests/`), not a claim about retrieval quality. Re-run with
`EMBEDDING_BACKEND=local` and a real judge model for meaningful numbers.

## 9. Project structure

```
cost-efficient-rag/
├── data/
│   ├── raw_documents/          # sample PDF, HTML, MD corpus
│   └── eval_dataset.json       # 15-question fixed benchmark set
├── src/
│   ├── config.py               # env loading (dataclass + dotenv, no pydantic dependency)
│   ├── ingestion.py            # loaders, recursive chunking, SHA-256 hashing, dedup
│   ├── vector_store.py         # Embedder + VectorStore interfaces, LanceDB/NumPy backends
│   ├── rag_pipeline.py         # retrieval, prompt building, generation, fallback
│   ├── logger.py               # latency/token/cost query logging (JSONL)
│   ├── api.py                  # FastAPI /ingest, /query
│   └── cli.py                  # dependency-free CLI equivalent
├── eval/
│   ├── evaluate_retrieval.py   # Recall@k, Hit Rate, MRR, nDCG@k, Context Precision
│   ├── evaluate_answer.py      # LLM-as-judge faithfulness & relevance
│   └── cost_analysis.py        # cost model + real query-log latency analysis
├── tests/                      # stdlib unittest, no network/API keys required
├── results/                    # eval outputs, cost table, query logs
├── .env.example
├── requirements.txt
└── README.md
```

## 10. Known limitations / next steps

- `NumpyFlatVectorStore` is brute-force O(n) search — fine to a few hundred
  thousand vectors, but LanceDB's ANN index should be used past that (it's
  the default backend whenever `lancedb` is installed).
- Token counts are estimated via a `len(text)//4` heuristic, not a real
  tokenizer — swap in `tiktoken` for exact prompt/completion token counts
  before trusting the cost-per-query figures precisely.
- `Context Precision` is currently binary-relevance; a graded-relevance
  version (partial credit for "somewhat relevant" chunks) would need the
  eval dataset to carry relevance scores instead of a flat relevant-ID list.
#   c o s t - e f f i c i e n t - r a g  
 