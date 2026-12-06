"""Unit tests for deterministic retrieval evaluation metrics."""

import unittest
from types import SimpleNamespace

from evaluation.metrics import (
    aggregate_metrics,
    calculate_metrics,
    hit_rate_at_k,
    precision_at_k,
    reciprocal_rank,
)


def doc(source, text="some page content"):
    return SimpleNamespace(
        metadata={"source": source},
        page_content=text,
    )


class RetrievalMetricTests(unittest.TestCase):
    def setUp(self):
        self.expected = ["https://example.com/relevant"]

    def test_hit_rate_when_relevant_source_is_present(self):
        results = [doc("https://example.com/other"), doc(self.expected[0])]
        self.assertEqual(hit_rate_at_k(results, self.expected), 1.0)

    def test_hit_rate_when_no_relevant_source_is_present(self):
        self.assertEqual(hit_rate_at_k([doc("https://example.com/other")], self.expected), 0.0)

    def test_precision_uses_returned_result_count(self):
        results = [doc(self.expected[0]), doc("https://example.com/other")]
        self.assertEqual(precision_at_k(results, self.expected), 0.5)

    def test_reciprocal_rank_uses_first_relevant_position(self):
        results = [doc("https://example.com/other"), doc(self.expected[0])]
        self.assertEqual(reciprocal_rank(results, self.expected), 0.5)

    def test_empty_results_score_zero(self):
        self.assertEqual(calculate_metrics([], self.expected), {
            "hit_rate": 0.0, "precision": 0.0,
            "reciprocal_rank": 0.0, "phrase_hit": 0.0,
        })

    def test_source_trailing_slash_is_normalized(self):
        results = [doc("https://example.com/relevant/")]
        self.assertEqual(hit_rate_at_k(results, self.expected), 1.0)

    def test_aggregate_metrics_macro_average(self):
        results = [
            {"hit_rate": 1.0, "precision": 0.5, "reciprocal_rank": 1.0, "phrase_hit": 1.0},
            {"hit_rate": 0.0, "precision": 0.0, "reciprocal_rank": 0.0, "phrase_hit": 0.0},
        ]
        self.assertEqual(aggregate_metrics(results), {
            "hit_rate": 0.5, "precision": 0.25, "mrr": 0.5,
            "phrase_hit_rate": 0.5, "questions": 2,
        })


if __name__ == "__main__":
    unittest.main()
