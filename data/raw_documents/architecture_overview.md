# Cost-Efficient RAG: Architecture Overview

## Ingestion Pipeline

Documents are loaded from PDF, HTML, and Markdown sources. Text is split using a
recursive character splitter with a default chunk size of 500 characters and a
50-character overlap between consecutive chunks, so context is not lost at chunk
boundaries.

Every chunk is assigned a deterministic ID computed as the SHA-256 hash of the
source path, the chunk index, and the chunk's text content. Before a chunk is
upserted into the vector store, its ID is checked against the set of existing IDs;
if it is already present, the chunk is skipped. This makes re-ingestion idempotent:
running the ingestion job twice on the same file never creates duplicate vectors.

## Vector Store Choice

The system avoids always-on managed vector database pods such as Pinecone or
Weaviate Cloud, which typically cost between $70 and $300 per month just to stay
running even at low query volume. Instead, it uses an embedded, disk-backed vector
store (LanceDB), which incurs zero base compute cost when idle and only accrues
storage cost, roughly $0.08 per GB per month on typical cloud block storage.

The default embedding model is sentence-transformers/all-MiniLM-L6-v2, which
produces 384-dimensional vectors. Each vector is stored alongside mandatory
metadata: a doc_id/source, chunk_id, file_type (pdf, html, or md), the raw text,
and optional custom filter tags such as category or date_created.

## Grounded Answer Generation

At query time, the system embeds the user's question and retrieves the top-k most
similar chunks from the vector store, optionally filtered by metadata such as
file_type. Retrieved chunks are inserted into a system prompt that instructs the
model to answer using only the provided context and to cite every factual claim
using a bracketed tag showing the source document and chunk index, for example
[Doc: architecture_overview.md, Chunk: 2].

If the top retrieved chunk's similarity score falls below a configured threshold,
or if no chunks are retrieved at all, the system does not call the language model.
Instead it returns a fixed fallback message: "I do not have sufficient information
in the provided context to answer this question." This prevents ungrounded,
hallucinated answers when the corpus simply does not cover the question.

## API Surface

The service is exposed over FastAPI with two endpoints. POST /ingest triggers
ingestion of documents from a given path. POST /query accepts a JSON body with a
query string, a top_k integer, and an optional metadata_filter object, and returns
the generated answer along with citations and retrieval metadata. Every request is
logged with retrieval latency, generation latency, chunk count, prompt and
completion token counts, and an estimated dollar cost.
