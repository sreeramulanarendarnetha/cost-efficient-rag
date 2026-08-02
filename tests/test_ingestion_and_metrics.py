"""
Zero-dependency unit tests (stdlib unittest only) covering the parts of the
system that don't require network access or paid API keys:
  - deterministic chunk hashing & idempotent deduplication
  - recursive character splitting
  - retrieval metric formulas (Recall@k, Hit Rate, MRR, nDCG@k, Context Precision)
  - cost model arithmetic

Run:
    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.cost_analysis import estimate_monthly_cost  # noqa: E402
from eval.evaluate_retrieval import (  # noqa: E402
    compute_context_precision,
    compute_hit_rate,
    compute_mrr,
    compute_ndcg_at_k,
    compute_recall_at_k,
)
from src.ingestion import (  # noqa: E402
    generate_chunk_id,
    process_and_deduplicate,
    recursive_character_split,
)


class TestChunkHashing(unittest.TestCase):
    def test_same_input_produces_same_id(self):
        id1 = generate_chunk_id("doc.md", 0, "hello world")
        id2 = generate_chunk_id("doc.md", 0, "hello world")
        self.assertEqual(id1, id2)

    def test_different_index_produces_different_id(self):
        id1 = generate_chunk_id("doc.md", 0, "hello world")
        id2 = generate_chunk_id("doc.md", 1, "hello world")
        self.assertNotEqual(id1, id2)

    def test_different_source_produces_different_id(self):
        id1 = generate_chunk_id("doc_a.md", 0, "hello world")
        id2 = generate_chunk_id("doc_b.md", 0, "hello world")
        self.assertNotEqual(id1, id2)

    def test_id_is_deterministic_sha256_hex(self):
        chunk_id = generate_chunk_id("doc.md", 0, "hello")
        self.assertEqual(len(chunk_id), 64)  # sha256 hex digest length
        int(chunk_id, 16)  # raises if not valid hex


class TestIdempotentDeduplication(unittest.TestCase):
    def test_reingesting_same_chunks_yields_zero_new_records(self):
        chunks = ["chunk one text", "chunk two text"]
        first_pass = process_and_deduplicate(chunks, "doc.md", "md", existing_ids=set())
        self.assertEqual(len(first_pass), 2)

        already_seen = {r.id for r in first_pass}
        second_pass = process_and_deduplicate(chunks, "doc.md", "md", existing_ids=already_seen)
        self.assertEqual(len(second_pass), 0)

    def test_new_chunk_among_existing_is_still_added(self):
        existing = process_and_deduplicate(["a", "b"], "doc.md", "md", existing_ids=set())
        existing_ids = {r.id for r in existing}
        mixed = process_and_deduplicate(["a", "b", "c"], "doc.md", "md", existing_ids=existing_ids)
        self.assertEqual(len(mixed), 1)
        self.assertEqual(mixed[0].text, "c")


class TestRecursiveCharacterSplit(unittest.TestCase):
    def test_short_text_returns_single_chunk(self):
        chunks = recursive_character_split("short text", chunk_size=500, chunk_overlap=50)
        self.assertEqual(chunks, ["short text"])

    def test_long_text_is_split_into_multiple_chunks(self):
        text = "word " * 300  # 1500 chars
        chunks = recursive_character_split(text, chunk_size=200, chunk_overlap=20)
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            self.assertLessEqual(len(c), 250)  # allow small overlap slack

    def test_empty_text_returns_no_chunks(self):
        self.assertEqual(recursive_character_split("   ", chunk_size=500, chunk_overlap=50), [])


class TestRetrievalMetrics(unittest.TestCase):
    def setUp(self):
        self.retrieved = ["c3", "c1", "c5", "c2", "c4"]
        self.gold = ["c1", "c2"]

    def test_hit_rate_true_when_any_relevant_present(self):
        self.assertEqual(compute_hit_rate(self.retrieved, self.gold, k=5), 1.0)

    def test_hit_rate_false_when_none_relevant_present(self):
        self.assertEqual(compute_hit_rate(["x", "y"], self.gold, k=2), 0.0)

    def test_recall_at_k_partial(self):
        # top-2 = [c3, c1] -> only c1 of the 2 gold chunks found -> 0.5
        self.assertAlmostEqual(compute_recall_at_k(self.retrieved, self.gold, k=2), 0.5)

    def test_recall_at_k_full(self):
        self.assertAlmostEqual(compute_recall_at_k(self.retrieved, self.gold, k=5), 1.0)

    def test_mrr_first_hit_rank(self):
        # first relevant item (c1) is at index 1 -> rank 2 -> MRR = 1/2
        self.assertAlmostEqual(compute_mrr(self.retrieved, self.gold), 0.5)

    def test_mrr_zero_when_no_hit(self):
        self.assertEqual(compute_mrr(["x", "y"], self.gold), 0.0)

    def test_ndcg_perfect_ordering_is_one(self):
        perfect = ["c1", "c2", "x", "y", "z"]
        self.assertAlmostEqual(compute_ndcg_at_k(perfect, self.gold, k=5), 1.0)

    def test_ndcg_no_hits_is_zero(self):
        self.assertEqual(compute_ndcg_at_k(["x", "y"], self.gold, k=2), 0.0)

    def test_context_precision(self):
        # top-2 = [c3, c1] -> 1 of 2 retrieved is relevant -> precision 0.5
        self.assertAlmostEqual(compute_context_precision(self.retrieved, self.gold, k=2), 0.5)


class TestCostModel(unittest.TestCase):
    def test_cost_increases_with_scale(self):
        c1 = estimate_monthly_cost(100_000)
        c2 = estimate_monthly_cost(1_000_000)
        c3 = estimate_monthly_cost(10_000_000)
        self.assertLess(c1["embedded_db_monthly_cost_usd"], c2["embedded_db_monthly_cost_usd"])
        self.assertLess(c2["embedded_db_monthly_cost_usd"], c3["embedded_db_monthly_cost_usd"])

    def test_embedded_is_always_cheaper_than_managed_at_these_scales(self):
        for n in (100_000, 1_000_000, 10_000_000):
            row = estimate_monthly_cost(n)
            self.assertLess(row["embedded_db_monthly_cost_usd"], row["managed_db_monthly_cost_usd"])

    def test_storage_scales_linearly_with_vector_count(self):
        c1 = estimate_monthly_cost(100_000)
        c2 = estimate_monthly_cost(1_000_000)
        # 10x the vectors -> ~10x the storage GB
        ratio = c2["storage_size_gb"] / c1["storage_size_gb"]
        self.assertAlmostEqual(ratio, 10.0, delta=0.01)


if __name__ == "__main__":
    unittest.main()
