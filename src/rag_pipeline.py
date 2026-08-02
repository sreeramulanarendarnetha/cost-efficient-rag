"""
Top-k retrieval, grounded prompt construction, LLM generation, and
similarity-threshold fallback.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from .config import get_settings
from .logger import QueryLogger, QueryMetrics, timed
from .vector_store import Embedder, VectorStore, get_embedder, get_vector_store

FALLBACK_MESSAGE = "I do not have sufficient information in the provided context to answer this question."

SYSTEM_PROMPT_TEMPLATE = """You are a precise QA assistant. Answer the user question using ONLY the context provided below.
For every factual claim, cite the source using the chunk ID in brackets [Doc: <source>, Chunk: <chunk_index>].
If the provided context does not contain enough information to answer the question, output exactly:
"{fallback_message}"

Context:
{context_block}
"""

# Rough per-1K-token pricing for cost estimation/logging (USD). Update to match your provider.
_PRICE_PER_1K_PROMPT_TOKENS = 0.00015   # e.g. gpt-4o-mini input
_PRICE_PER_1K_COMPLETION_TOKENS = 0.0006  # e.g. gpt-4o-mini output


def _estimate_tokens(text: str) -> int:
    """Cheap, dependency-free token estimate (~4 chars/token for English)."""
    return max(1, len(text) // 4)


@dataclass
class RetrievedChunk:
    id: str
    text: str
    source: str
    chunk_index: int
    file_type: str
    score: float


@dataclass
class RagAnswer:
    answer: str
    used_fallback: bool
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0


def build_prompt(query: str, retrieved_chunks: list[RetrievedChunk]) -> str | None:
    """Returns None (signalling the caller to fall back) if there's no context to ground on."""
    if not retrieved_chunks:
        return None
    formatted = [f"[Doc: {c.source}, Chunk: {c.chunk_index}]\n{c.text}" for c in retrieved_chunks]
    context_block = "\n\n".join(formatted)
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(fallback_message=FALLBACK_MESSAGE, context_block=context_block)
    return f"{system_prompt}\n\nQuestion: {query}\nAnswer:"


class RagPipeline:
    def __init__(
        self,
        embedder: Embedder | None = None,
        vector_store: VectorStore | None = None,
        llm_call: Any | None = None,
    ):
        self.settings = get_settings()
        self.embedder = embedder or get_embedder()
        self.vector_store = vector_store or get_vector_store()
        self.query_logger = QueryLogger()
        # Injectable so tests/offline runs can swap in a stub instead of a real OpenAI call.
        self._llm_call = llm_call or self._default_llm_call

    # ------------------------------------------------------------------
    # Generation backend
    # ------------------------------------------------------------------
    def _default_llm_call(self, prompt: str) -> str:
        """
        Calls the configured generation backend with automatic retry for
        Gemini rate-limit (429 RESOURCE_EXHAUSTED) errors.
        """

        if self.settings.google_api_key:
            try:
                from google import genai
                from google.genai import types
                import importlib

                exceptions_module = importlib.import_module("google.api_core.exceptions")
                ClientError = getattr(exceptions_module, "ClientError")

                client = genai.Client(api_key=self.settings.google_api_key)

                max_retries = 5

                for attempt in range(max_retries):
                    try:
                        resp = client.models.generate_content(
                            model=self.settings.generation_model,
                            contents=prompt,
                            config=types.GenerateContentConfig(
                                temperature=0.0
                            ),
                        )

                        return resp.text or ""

                    except ClientError as e:
                        if "RESOURCE_EXHAUSTED" in str(e):
                            wait_time = 20

                            print(
                                f"Gemini quota reached. "
                                f"Waiting {wait_time} seconds "
                                f"({attempt + 1}/{max_retries})..."
                            )

                            time.sleep(wait_time)
                            continue

                        raise

                raise RuntimeError(
                    "Gemini API quota exceeded after multiple retries."
                )

            except ImportError:
                pass

        if self.settings.openai_api_key:
            try:
                from openai import OpenAI

                client = OpenAI(api_key=self.settings.openai_api_key)

                resp = client.chat.completions.create(
                    model=self.settings.generation_model,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                    temperature=0.0,
                )

                return resp.choices[0].message.content or ""

            except ImportError:
                pass

        return self._extractive_stub(prompt)

    @staticmethod
    def _extractive_stub(prompt: str) -> str:
        """
        Zero-dependency stand-in generator: pulls the context block back out
        of the prompt and returns the first context chunk verbatim with its
        citation tag. Only used when no LLM backend is configured — real
        faithfulness/relevance eval numbers require a real generation model.
        """
        marker = "Context:\n"
        if marker not in prompt:
            return FALLBACK_MESSAGE
        context_block = prompt.split(marker, 1)[1].split("\n\nQuestion:")[0]
        first_chunk = context_block.split("\n\n")[0].strip()
        return f"[offline stub — no LLM configured] Best-matching context:\n{first_chunk}"

    # ------------------------------------------------------------------
    # Core query path
    # ------------------------------------------------------------------
    def retrieve(
        self, query: str, top_k: int | None = None, file_type_filter: str | None = None
    ) -> tuple[list[RetrievedChunk], float]:
        top_k = top_k or self.settings.default_top_k
        with timed() as t:
            query_vector = self.embedder.embed_one(query)
            raw_results = self.vector_store.search(query_vector, top_k=top_k, file_type_filter=file_type_filter)
        chunks = [
            RetrievedChunk(
                id=r["id"],
                text=r["text"],
                source=r["source"],
                chunk_index=r["chunk_index"],
                file_type=r.get("file_type", ""),
                score=r.get("score", 0.0),
            )
            for r in raw_results
        ]
        return chunks, t["ms"]

    def query(
        self,
        query: str,
        top_k: int | None = None,
        file_type_filter: str | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> RagAnswer:
        """Full RAG turn: retrieve -> threshold check -> prompt -> generate -> log."""
        file_type_filter = file_type_filter or (metadata_filter or {}).get("file_type")
        chunks, retrieval_ms = self.retrieve(query, top_k=top_k, file_type_filter=file_type_filter)

        # Fallback trigger: no chunks OR best score below threshold.
        best_score = chunks[0].score if chunks else 0.0
        below_threshold = best_score < self.settings.fallback_similarity_threshold
        used_fallback = (not chunks) or below_threshold

        if used_fallback:
            result = RagAnswer(
                answer=FALLBACK_MESSAGE,
                used_fallback=True,
                retrieved_chunks=chunks,
                retrieval_latency_ms=retrieval_ms,
                generation_latency_ms=0.0,
                prompt_tokens=0,
                completion_tokens=0,
                estimated_cost_usd=0.0,
            )
        else:
            prompt = build_prompt(query, chunks)
            with timed() as t:
                answer_text = self._llm_call(prompt)
            prompt_tokens = _estimate_tokens(prompt)
            completion_tokens = _estimate_tokens(answer_text)
            cost = (prompt_tokens / 1000) * _PRICE_PER_1K_PROMPT_TOKENS + (
                completion_tokens / 1000
            ) * _PRICE_PER_1K_COMPLETION_TOKENS
            result = RagAnswer(
                answer=answer_text,
                used_fallback=False,
                retrieved_chunks=chunks,
                retrieval_latency_ms=retrieval_ms,
                generation_latency_ms=t["ms"],
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                estimated_cost_usd=cost,
            )

        self.query_logger.log(
            QueryMetrics(
                query=query,
                top_k=top_k or self.settings.default_top_k,
                num_chunks_retrieved=len(chunks),
                retrieval_latency_ms=result.retrieval_latency_ms,
                generation_latency_ms=result.generation_latency_ms,
                total_latency_ms=result.retrieval_latency_ms + result.generation_latency_ms,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                estimated_cost_usd=result.estimated_cost_usd,
                used_fallback=result.used_fallback,
            )
        )
        return result
