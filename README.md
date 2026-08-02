# Cost-Efficient RAG Application

A **Retrieval-Augmented Generation (RAG)** system designed around one core constraint:

> **No always-on, paid vector database.**

This project provides a production-oriented RAG pipeline using an **embedded, disk-backed vector store** with:

* Idempotent document ingestion
* Grounded citation-based answers
* Retrieval and answer quality evaluation
* Cost and latency benchmarking
* Offline development support
* FastAPI and CLI interfaces

---

# 1. Architecture

```
                    ┌─────────────┐
                    │ PDF/HTML/MD  │
                    └──────┬──────┘
                           │
                           ▼
                  ┌────────────────┐
                  │   ingestion    │
                  │ chunk + hash   │
                  └───────┬────────┘
                          │
                          ▼
                  ┌────────────────┐
                  │   embedder     │
                  │ Local/OpenAI   │
                  │ Gemini         │
                  └───────┬────────┘
                          │
                          ▼
                  ┌────────────────┐
                  │ vector_store   │
                  │ LanceDB /      │
                  │ NumPy Flat     │
                  └───────┬────────┘
                          │
                    top-k retrieval
                          │
                          ▼
                  ┌────────────────┐
                  │ rag_pipeline   │
                  │ threshold      │
                  │ citation       │
                  │ LLM generation │
                  └───────┬────────┘
                          │
                          ▼
             Answer + citations + metrics

             Logged into query_log.jsonl
```

The system provides two entry points:

* **FastAPI Service**

  * `POST /ingest`
  * `POST /query`

* **CLI Interface**

  * Dependency-free command execution

---

# 2. Why an Embedded Vector Store?

Traditional managed vector databases require always-running infrastructure.

Examples:

* Pinecone
* Weaviate Cloud
* Other hosted vector services

These introduce fixed infrastructure costs even when the application receives no traffic.

This project uses:

## LanceDB

An embedded, disk-backed vector database running inside the application.

Benefits:

* No always-on server
* No idle compute cost
* Local persistence
* Application-controlled lifecycle

Storage cost is limited to actual disk usage.

---

# 3. Idempotent Document Ingestion

Every chunk receives a deterministic ID:

```text
chunk_id =
SHA256(source_path + chunk_index + chunk_text)
```

Before inserting:

1. The pipeline checks whether the chunk already exists.
2. Existing chunks are skipped.
3. Only new content is embedded and stored.

Example:

```bash
python -m src.cli ingest data/raw_documents
```

First run:

```json
{
 "new_chunks_ingested": 20,
 "total_vectors_in_store": 20
}
```

Second run:

```json
{
 "new_chunks_ingested": 0,
 "total_vectors_in_store": 20
}
```

---

# 4. Grounded Question Answering

The RAG pipeline enforces grounded responses.

The system prompt requires citations:

```
[Doc: <document_name>, Chunk: <chunk_id>]
```

The pipeline includes a similarity threshold:

```
FALLBACK_SIMILARITY_THRESHOLD = 0.25
```

If:

* No relevant chunks are retrieved
* Similarity score is below threshold

The system:

* Does not call the LLM
* Returns a fallback response

This prevents hallucinated answers.

---

# 5. Offline Mode Support

The project can run without API keys or external services.

| Component        | Production Backend                     | Offline Fallback            |
| ---------------- | -------------------------------------- | --------------------------- |
| Vector Store     | LanceDB                                | NumPy Flat Vector Store     |
| Embeddings       | Sentence Transformer / OpenAI / Gemini | Deterministic Hash Embedder |
| Generation       | OpenAI / Gemini                        | Extractive Answer Stub      |
| Evaluation Judge | OpenAI / Gemini                        | Lexical Similarity Judge    |
| Configuration    | Environment Config                     | Dataclass Config            |

---

## Production Setup

Install:

```bash
pip install sentence-transformers lancedb openai google-genai
```

Configure:

```env
EMBEDDING_BACKEND=local

OPENAI_API_KEY=<your_key>

# OR

GOOGLE_API_KEY=<your_key>
GEMINI_API_KEY=<your_key>
```

The system automatically selects available providers.

---

# 6. Installation

Create virtual environment:

```bash
python -m venv venv
```

Activate:

### Windows

```bash
venv\Scripts\activate
```

### Linux/Mac

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create environment file:

```bash
cp .env.example .env
```

---

# 7. Usage

## CLI

### Ingest documents

```bash
python -m src.cli ingest data/raw_documents
```

### Query

```bash
python -m src.cli query \
"How is a chunk ID computed?" \
--top-k 3
```

---

# FastAPI Service

Start server:

```bash
uvicorn src.api:app --reload
```

## Ingest API

```bash
curl -X POST localhost:8000/ingest \
-H "Content-Type: application/json" \
-d '{"path":"data/raw_documents"}'
```

## Query API

```bash
curl -X POST localhost:8000/query \
-H "Content-Type: application/json" \
-d '{"query":"What retrieval metrics are used?","top_k":5}'
```

---

# 8. Evaluation Framework

The project includes a complete evaluation harness.

## Retrieval Evaluation

```bash
python -m eval.evaluate_retrieval --top-k 5
```

Metrics:

* Hit Rate
* Recall@K
* MRR
* nDCG@K
* Context Precision

---

## Answer Evaluation

```bash
python -m eval.evaluate_answer --top-k 5
```

Metrics:

* Faithfulness
* Relevance

---

## Cost Analysis

```bash
python -m eval.cost_analysis
```

Provides:

* Cost comparison
* Latency analysis
* Scaling estimates

---

# 9. Current Results

Results generated using offline fallback components:

| Metric               | Score |
| -------------------- | ----: |
| Hit Rate @5          | 0.667 |
| Recall@5             | 0.578 |
| MRR                  | 0.319 |
| nDCG@5               | 0.373 |
| Context Precision @5 | 0.147 |
| Faithfulness         | 0.713 |
| Relevance            | 0.042 |
| Fallback Rate        |  0.40 |

> These results validate the evaluation pipeline.
> They are not representative of production retrieval quality because the offline embedder is lexical rather than semantic.

For meaningful benchmarks:

```bash
EMBEDDING_BACKEND=local
```

with a real embedding model.

---

# 10. Project Structure

```
cost-efficient-rag/

├── data/
│   ├── raw_documents/
│   └── eval_dataset.json
│
├── src/
│   ├── config.py
│   ├── ingestion.py
│   ├── vector_store.py
│   ├── rag_pipeline.py
│   ├── logger.py
│   ├── api.py
│   └── cli.py
│
├── eval/
│   ├── evaluate_retrieval.py
│   ├── evaluate_answer.py
│   └── cost_analysis.py
│
├── tests/
│
├── results/
│
├── requirements.txt
├── .env.example
└── README.md
```

---

# 11. Running Tests

Run:

```bash
python -m unittest discover -s tests -v
```

The test suite runs without:

* API keys
* Network access
* External services

---

# 12. Limitations and Future Improvements

## Current Limitations

* NumPy vector search uses brute-force O(n) similarity search.
* Token counting uses estimation instead of exact tokenizers.
* Context Precision uses binary relevance scoring.

## Future Improvements

* Add ANN indexing for very large datasets.
* Integrate `tiktoken` for accurate cost calculation.
* Add graded relevance scoring.
* Add streaming responses.
* Add multi-user document isolation.

