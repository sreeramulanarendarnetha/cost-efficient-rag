# 🚀 Cost-Efficient RAG Application

<p align="center">

### A Production-Ready Retrieval-Augmented Generation System Without Expensive Vector Infrastructure

**Zero always-on vector database cost • Offline-first • Citation-grounded answers • Built-in evaluation**

</p>

---

## 🌟 Overview

**Cost-Efficient RAG** is a Retrieval-Augmented Generation (RAG) framework designed with one mission:

> Build a scalable AI knowledge system without paying for idle cloud vector databases.

Instead of relying on expensive managed vector services, this project uses an **embedded, disk-backed vector store** that runs directly inside the application.

The system provides:

✅ Document ingestion with duplicate detection
✅ Semantic retrieval pipeline
✅ Citation-based grounded answers
✅ Hallucination prevention
✅ Retrieval evaluation framework
✅ Answer quality evaluation
✅ Cost and latency benchmarking
✅ Offline development mode

---

# 🏗️ System Architecture

```mermaid
flowchart TD

A[PDF / HTML / Markdown Documents]
-->B[Document Ingestion]

B-->C[Chunking + SHA256 Hashing]

C-->D[Embedding Layer]

D-->E[Embedded Vector Store]

E-->F[Top-K Retrieval]

F-->G[RAG Pipeline]

G-->H{Similarity Threshold}

H-- Low Confidence -->I[Fallback Response]

H-- Relevant Context -->J[LLM Generation]

J-->K[Answer + Citations + Metrics]

K-->L[query_log.jsonl]
```

---

# 💡 Why This Project?

## The Problem

Traditional vector databases require:

* Always-running servers
* Monthly infrastructure cost
* Operational overhead

Example:

| Solution          | Cost Model                   |
| ----------------- | ---------------------------- |
| Managed Vector DB | Fixed monthly infrastructure |
| Self-hosted DB    | Server maintenance           |
| This Project      | Pay only for storage         |

---

# ⚡ Key Features

## 🔹 Intelligent Document Ingestion

Every document chunk receives a deterministic identity:

```text
chunk_id =
SHA256(source_path + chunk_index + chunk_text)
```

Benefits:

* Duplicate prevention
* Safe re-ingestion
* Reproducible indexing

Example:

```bash
python -m src.cli ingest data/raw_documents
```

Output:

```json
{
 "new_chunks_ingested":20,
 "total_vectors_in_store":20
}
```

Running again:

```json
{
 "new_chunks_ingested":0,
 "total_vectors_in_store":20
}
```

---

# 🔍 Grounded RAG Pipeline

The system prevents unsupported answers.

Every generated response must include:

```
[Doc: filename, Chunk: id]
```

If retrieval confidence is low:

```
Similarity < 0.25
```

The pipeline:

❌ Does not call the LLM
✅ Returns a safe fallback response

This reduces hallucination risk.

---

# 🧠 Flexible AI Backend Support

| Component       | Production                             | Offline              |
| --------------- | -------------------------------------- | -------------------- |
| Vector Database | LanceDB                                | NumPy Flat Store     |
| Embeddings      | Sentence Transformer / OpenAI / Gemini | Hash Embedder        |
| Generation      | GPT / Gemini                           | Extractive Generator |
| Evaluation      | LLM Judge                              | Rule-based Judge     |

---

# 🛠️ Tech Stack

<p align="center">

Python • FastAPI • LanceDB • NumPy • OpenAI • Gemini • Sentence Transformers • Pandas

</p>

---

# 📦 Installation

```bash
git clone https://github.com/<username>/cost-efficient-rag.git

cd cost-efficient-rag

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

Install:

```bash
pip install -r requirements.txt
```

Create environment:

```bash
cp .env.example .env
```

---

# 🚀 Running the Application

## CLI Mode

### Ingest documents

```bash
python -m src.cli ingest data/raw_documents
```

### Ask questions

```bash
python -m src.cli query \
"What retrieval metrics are supported?" \
--top-k 5
```

---

## API Mode

Start server:

```bash
uvicorn src.api:app --reload
```

Endpoints:

| Method | Endpoint  | Purpose       |
| ------ | --------- | ------------- |
| POST   | `/ingest` | Add documents |
| POST   | `/query`  | Ask questions |

---

# 📊 Evaluation Framework

The project includes a complete RAG evaluation suite.

## Retrieval Metrics

Measures:

* Recall@K
* Hit Rate
* MRR
* nDCG
* Context Precision

## Answer Metrics

Measures:

* Faithfulness
* Relevance

Run:

```bash
python -m eval.evaluate_retrieval

python -m eval.evaluate_answer
```

---

# 📈 Benchmark Results

*(Offline fallback model evaluation)*

| Metric        | Score |
| ------------- | ----: |
| Hit Rate @5   | 66.7% |
| Recall@5      | 57.8% |
| MRR           | 31.9% |
| nDCG@5        | 37.3% |
| Faithfulness  | 71.3% |
| Fallback Rate |   40% |

> Results demonstrate pipeline correctness.
> Production-quality retrieval requires real embedding models.

---

# 📁 Project Structure

```
cost-efficient-rag/

├── src/
│   ├── ingestion.py
│   ├── vector_store.py
│   ├── rag_pipeline.py
│   ├── api.py
│   └── cli.py
│
├── eval/
│   ├── evaluate_retrieval.py
│   ├── evaluate_answer.py
│   └── cost_analysis.py
│
├── data/
│   ├── raw_documents/
│   └── eval_dataset.json
│
├── tests/
├── results/
├── requirements.txt
└── README.md
```

---

# 🧪 Testing

Run:

```bash
python -m unittest discover -s tests -v
```

The test suite works without:

* API keys
* Internet
* External services

---

# 🔮 Future Roadmap

* [ ] Hybrid search (BM25 + embeddings)
* [ ] Streaming responses
* [ ] Multi-user document isolation
* [ ] ANN indexing optimization
* [ ] Better evaluation datasets
* [ ] Production monitoring dashboard

---

# 🤝 Contribution

Contributions are welcome.

Steps:

```bash
git checkout -b feature-name

git commit -m "Add feature"

git push origin feature-name
```

Create a Pull Request.

---

# ⭐ Why This Project Matters

This project demonstrates how to build a **cost-aware, production-style RAG system** while maintaining:

* Reliability
* Explainability
* Evaluation discipline
* Infrastructure efficiency

---

<p align="center">

⭐ If you find this useful, consider starring the repository!

</p>
