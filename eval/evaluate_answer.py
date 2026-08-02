"""
Answer-quality evaluation: Faithfulness/Groundedness and Answer Relevance,
scored via LLM-as-a-Judge.

Run:
    python -m eval.evaluate_answer --top-k 5
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_settings  # noqa: E402
from src.rag_pipeline import RagPipeline  # noqa: E402

EVAL_DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "eval_dataset.json"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

FAITHFULNESS_JUDGE_PROMPT = """You are an evaluation judge. Given a CONTEXT and an ANSWER, determine whether
every factual claim in the ANSWER is directly supported by the CONTEXT.

Respond with ONLY a JSON object of the form:
{{"score": <float between 0 and 1>, "reasoning": "<one sentence>"}}
A score of 1.0 means fully grounded (no unsupported claims). A score of 0.0 means
entirely unsupported or fabricated.

CONTEXT:
{context}

ANSWER:
{answer}
"""

RELEVANCE_JUDGE_PROMPT = """You are an evaluation judge. Given a QUESTION and an ANSWER, determine whether
the ANSWER directly and completely addresses the QUESTION, regardless of whether
it is factually correct.

Respond with ONLY a JSON object of the form:
{{"score": <float between 0 and 1>, "reasoning": "<one sentence>"}}
A score of 1.0 means the answer fully addresses the question. A score of 0.0
means it is off-topic or non-responsive.

QUESTION:
{question}

ANSWER:
{answer}
"""


def _call_judge_llm_openai(prompt: str, model: str, api_key: str) -> dict[str, Any]:
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    text = resp.choices[0].message.content or "{}"
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return json.loads(match.group(0)) if match else {"score": 0.0, "reasoning": "unparseable judge output"}


def _call_judge_llm_gemini(prompt: str, model: str, api_key: str) -> dict[str, Any]:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model=model, contents=prompt, config=types.GenerateContentConfig(temperature=0.0)
    )
    text = resp.text or "{}"
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return json.loads(match.group(0)) if match else {"score": 0.0, "reasoning": "unparseable judge output"}


def _heuristic_judge_fallback(reference_text: str, answer: str) -> dict[str, Any]:
    """
    Zero-dependency stand-in for the LLM judge, used when no judge API key /
    package is configured. Scores lexical token overlap between the
    answer and the reference text (context for faithfulness, question for
    relevance) as a rough proxy. Swap in a real judge model for trustworthy
    faithfulness/relevance numbers — this heuristic exists only so the eval
    harness runs end-to-end offline.
    """
    ref_tokens = set(re.findall(r"\w+", reference_text.lower()))
    ans_tokens = set(re.findall(r"\w+", answer.lower()))
    if not ans_tokens:
        return {"score": 0.0, "reasoning": "empty answer (heuristic fallback)"}
    overlap = len(ref_tokens & ans_tokens) / len(ans_tokens)
    return {"score": round(min(overlap, 1.0), 4), "reasoning": "lexical overlap heuristic (no judge LLM configured)"}


def _call_judge(prompt: str, model: str, google_api_key: str, openai_api_key: str) -> dict[str, Any]:
    """Tries Gemini first (if a Google key is set), then OpenAI, then the offline heuristic."""
    if google_api_key:
        try:
            return _call_judge_llm_gemini(prompt, model, google_api_key)
        except ImportError:
            pass
    if openai_api_key:
        try:
            return _call_judge_llm_openai(prompt, model, openai_api_key)
        except ImportError:
            pass
    return None


def judge_faithfulness(context: str, answer: str, model: str, google_api_key: str = "", openai_api_key: str = "") -> dict[str, Any]:
    result = _call_judge(FAITHFULNESS_JUDGE_PROMPT.format(context=context, answer=answer), model, google_api_key, openai_api_key)
    return result if result is not None else _heuristic_judge_fallback(context, answer)


def judge_relevance(question: str, answer: str, model: str, google_api_key: str = "", openai_api_key: str = "") -> dict[str, Any]:
    result = _call_judge(RELEVANCE_JUDGE_PROMPT.format(question=question, answer=answer), model, google_api_key, openai_api_key)
    return result if result is not None else _heuristic_judge_fallback(question, answer)


def evaluate_answers(top_k: int = 5, dataset_path: Path = EVAL_DATASET_PATH) -> dict[str, Any]:
    settings = get_settings()
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    pipeline = RagPipeline()
    per_query_results = []

    for item in dataset:
        result = pipeline.query(item["question"], top_k=top_k)
        context = "\n\n".join(c.text for c in result.retrieved_chunks)

        if result.used_fallback:
            per_query_results.append(
                {
                    "question": item["question"],
                    "answer": result.answer,
                    "used_fallback": True,
                    "faithfulness": None,
                    "relevance": None,
                }
            )
            continue

        faithfulness = judge_faithfulness(context, result.answer, settings.judge_model, settings.google_api_key, settings.openai_api_key)
        relevance = judge_relevance(item["question"], result.answer, settings.judge_model, settings.google_api_key, settings.openai_api_key)

        per_query_results.append(
            {
                "question": item["question"],
                "answer": result.answer,
                "used_fallback": False,
                "faithfulness": faithfulness["score"],
                "relevance": relevance["score"],
                "faithfulness_reasoning": faithfulness["reasoning"],
                "relevance_reasoning": relevance["reasoning"],
            }
        )

    scored = [r for r in per_query_results if r["faithfulness"] is not None]
    avg_faithfulness = round(sum(r["faithfulness"] for r in scored) / len(scored), 4) if scored else None
    avg_relevance = round(sum(r["relevance"] for r in scored) / len(scored), 4) if scored else None
    fallback_rate = round(sum(1 for r in per_query_results if r["used_fallback"]) / len(per_query_results), 4)

    return {
        "top_k": top_k,
        "num_questions": len(dataset),
        "judge_model": settings.judge_model,
        "judge_backend": "gemini" if settings.google_api_key else ("openai" if settings.openai_api_key else "heuristic_fallback"),
        "avg_faithfulness": avg_faithfulness,
        "avg_relevance": avg_relevance,
        "fallback_rate": fallback_rate,
        "per_query": per_query_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate answer quality (faithfulness, relevance) via LLM-as-judge.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--dataset", type=str, default=str(EVAL_DATASET_PATH))
    parser.add_argument("--output", type=str, default=str(RESULTS_DIR / "answer_eval_results.json"))
    args = parser.parse_args()

    summary = evaluate_answers(top_k=args.top_k, dataset_path=Path(args.dataset))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Evaluated {summary['num_questions']} questions (judge backend: {summary['judge_backend']})")
    print(f"  Avg Faithfulness: {summary['avg_faithfulness']}")
    print(f"  Avg Relevance:    {summary['avg_relevance']}")
    print(f"  Fallback rate:    {summary['fallback_rate']}")
    print(f"Full results written to {out_path}")


if __name__ == "__main__":
    main()
