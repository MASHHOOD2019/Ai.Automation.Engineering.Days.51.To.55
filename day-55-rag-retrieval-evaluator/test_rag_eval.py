"""Tests for rag_eval. Run with: python3 -m unittest -v"""

import math
import unittest

from rag_eval import (
    QueryCase,
    context_precision_at_k,
    dcg_at_k,
    evaluate,
    evaluate_query,
    format_report,
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    regression_gate,
)


def case(retrieved, relevance, **kwargs):
    return QueryCase(
        query_id=kwargs.pop("query_id", "q1"),
        retrieved=tuple(retrieved),
        relevance=dict(relevance),
        **kwargs,
    )


class TestSetMetrics(unittest.TestCase):
    def test_precision_at_k_counts_relevant_over_k(self):
        c = case(["a", "x", "b", "y"], {"a": 2, "b": 1})
        self.assertAlmostEqual(precision_at_k(c, 4), 0.5)
        self.assertAlmostEqual(precision_at_k(c, 2), 0.5)
        self.assertAlmostEqual(precision_at_k(c, 1), 1.0)

    def test_precision_denominator_stays_k_for_short_list(self):
        c = case(["a"], {"a": 3})
        self.assertAlmostEqual(precision_at_k(c, 5), 0.2)

    def test_recall_at_k_fraction_of_all_relevant(self):
        c = case(["a", "x", "b"], {"a": 2, "b": 1, "c": 1, "d": 1})
        self.assertAlmostEqual(recall_at_k(c, 3), 0.5)
        self.assertAlmostEqual(recall_at_k(c, 1), 0.25)

    def test_recall_zero_when_no_relevant_labelled(self):
        c = case(["x", "y"], {})
        self.assertEqual(recall_at_k(c, 2), 0.0)

    def test_hit_at_k(self):
        c = case(["x", "y", "a"], {"a": 1})
        self.assertEqual(hit_at_k(c, 2), 0.0)
        self.assertEqual(hit_at_k(c, 3), 1.0)

    def test_threshold_excludes_weak_grades(self):
        c = case(["a", "b"], {"a": 1, "b": 3})
        self.assertAlmostEqual(precision_at_k(c, 2, threshold=2), 0.5)
        self.assertAlmostEqual(recall_at_k(c, 2, threshold=2), 1.0)


class TestRankMetrics(unittest.TestCase):
    def test_reciprocal_rank_first_relevant_position(self):
        c = case(["x", "y", "a", "b"], {"a": 2, "b": 2})
        self.assertAlmostEqual(reciprocal_rank(c), 1.0 / 3.0)

    def test_reciprocal_rank_zero_when_none_in_top_k(self):
        c = case(["x", "y", "a"], {"a": 2})
        self.assertEqual(reciprocal_rank(c, k=2), 0.0)
        self.assertAlmostEqual(reciprocal_rank(c, k=3), 1.0 / 3.0)

    def test_dcg_uses_exponential_gain_and_log_discount(self):
        expected = (2 ** 3 - 1) / math.log2(2) + (2 ** 1 - 1) / math.log2(3)
        self.assertAlmostEqual(dcg_at_k([3, 1], 2), expected)

    def test_ndcg_perfect_ranking_is_one(self):
        c = case(["a", "b", "x"], {"a": 3, "b": 1})
        self.assertAlmostEqual(ndcg_at_k(c, 3), 1.0)

    def test_ndcg_penalises_buried_best_chunk(self):
        good = case(["a", "b"], {"a": 3, "b": 1})
        bad = case(["b", "a"], {"a": 3, "b": 1})
        self.assertLess(ndcg_at_k(bad, 2), ndcg_at_k(good, 2))
        self.assertGreater(ndcg_at_k(bad, 2), 0.0)

    def test_ndcg_zero_when_no_positive_grades(self):
        c = case(["x", "y"], {"x": 0})
        self.assertEqual(ndcg_at_k(c, 2), 0.0)

    def test_context_precision_rewards_relevant_first(self):
        front = case(["a", "b", "x"], {"a": 1, "b": 1})
        buried = case(["x", "a", "b"], {"a": 1, "b": 1})
        self.assertAlmostEqual(context_precision_at_k(front, 3), 1.0)
        # Binary Ragas form: (1/2 + 2/3) / 2.
        self.assertAlmostEqual(
            context_precision_at_k(buried, 3), (0.5 + 2.0 / 3.0) / 2.0
        )

    def test_context_precision_graded_weights(self):
        c = case(["x", "a", "b"], {"a": 3, "b": 1})
        expected = ((1 / 2) * 3 + (2 / 3) * 1) / 4.0
        self.assertAlmostEqual(context_precision_at_k(c, 3), expected)

    def test_context_precision_zero_without_relevant_in_top_k(self):
        c = case(["x", "y", "a"], {"a": 3})
        self.assertEqual(context_precision_at_k(c, 2), 0.0)


class TestEvaluateAndAbstention(unittest.TestCase):
    def test_evaluate_query_reports_counts_and_first_rank(self):
        c = case(["x", "a", "b"], {"a": 2, "b": 1, "c": 1})
        result = evaluate_query(c, k=3)
        self.assertEqual(result.relevant_in_top_k, 2)
        self.assertEqual(result.total_relevant, 3)
        self.assertEqual(result.first_relevant_rank, 2)

    def test_aggregate_is_mean_over_answerable_only(self):
        good = case(["a"], {"a": 3}, query_id="good")
        bad = case(["x"], {"a": 3}, query_id="bad")
        unanswerable = case(
            ["x"], {}, query_id="none", answerable=False, abstained=True
        )
        report = evaluate([good, bad, unanswerable], k=1)
        self.assertEqual(report.answerable_count, 2)
        self.assertEqual(report.unanswerable_count, 1)
        self.assertAlmostEqual(report.aggregate["hit_rate_at_k"], 0.5)
        self.assertAlmostEqual(report.aggregate["mrr"], 0.5)
        self.assertAlmostEqual(report.aggregate["recall_at_k"], 0.5)

    def test_correct_abstention_scored_separately(self):
        c = case(["x"], {}, answerable=False, abstained=True)
        report = evaluate([c], k=1)
        self.assertEqual(report.correct_abstentions, 1)
        self.assertAlmostEqual(report.abstention_accuracy, 1.0)
        self.assertAlmostEqual(report.aggregate["recall_at_k"], 0.0)

    def test_missed_abstention_when_system_answers_anyway(self):
        c = case(["x"], {}, answerable=False, abstained=False)
        report = evaluate([c], k=1)
        self.assertEqual(report.missed_abstentions, 1)
        self.assertAlmostEqual(report.abstention_accuracy, 0.0)

    def test_false_abstention_lowers_coverage(self):
        answered = case(["a"], {"a": 2}, query_id="a1")
        refused = case(["a"], {"a": 2}, query_id="a2", abstained=True)
        report = evaluate([answered, refused], k=1)
        self.assertEqual(report.false_abstentions, 1)
        self.assertAlmostEqual(report.false_abstention_rate, 0.5)
        self.assertAlmostEqual(report.coverage, 0.5)

    def test_format_report_mentions_aggregate_and_abstention(self):
        report = evaluate(
            [case(["a", "x"], {"a": 2})], k=2
        )
        text = format_report(report)
        self.assertIn("aggregate", text)
        self.assertIn("MRR=", text)
        self.assertIn("abstention_accuracy=", text)


class TestRegressionGate(unittest.TestCase):
    def setUp(self):
        self.report = evaluate(
            [
                case(["a", "x"], {"a": 3}, query_id="q1"),
                case(["x", "b"], {"b": 3}, query_id="q2"),
            ],
            k=2,
        )

    def test_gate_passes_when_thresholds_met(self):
        gate = regression_gate(
            self.report, thresholds={"recall_at_k": 0.9, "mrr": 0.7}
        )
        self.assertTrue(gate.passed)
        self.assertTrue(bool(gate))
        self.assertEqual(gate.failures, ())

    def test_gate_fails_with_named_reason_below_threshold(self):
        gate = regression_gate(
            self.report, thresholds={"precision_at_k": 0.9}
        )
        self.assertFalse(gate.passed)
        self.assertEqual(len(gate.failures), 1)
        self.assertIn("precision_at_k", gate.failures[0])
        self.assertIn("below threshold", gate.failures[0])

    def test_gate_baseline_max_drop(self):
        ok = regression_gate(
            self.report, baseline={"mrr": 0.80}, max_drop=0.10
        )
        self.assertTrue(ok.passed)
        bad = regression_gate(
            self.report, baseline={"mrr": 0.80}, max_drop=0.01
        )
        self.assertFalse(bad.passed)
        self.assertIn("baseline", bad.failures[0])

    def test_gate_can_check_abstention_accuracy(self):
        report = evaluate(
            [case(["x"], {}, answerable=False, abstained=False)], k=1
        )
        gate = regression_gate(
            report, thresholds={"abstention_accuracy": 0.5}
        )
        self.assertFalse(gate.passed)


class TestValidation(unittest.TestCase):
    def test_invalid_k_rejected(self):
        c = case(["a"], {"a": 1})
        with self.assertRaises(ValueError):
            precision_at_k(c, 0)
        with self.assertRaises(ValueError):
            evaluate([c], k=-1)

    def test_negative_grade_rejected(self):
        with self.assertRaises(ValueError):
            case(["a"], {"a": -1})

    def test_duplicate_retrieved_ids_rejected(self):
        with self.assertRaises(ValueError):
            case(["a", "a"], {"a": 1})

    def test_empty_golden_set_and_duplicate_query_ids_rejected(self):
        with self.assertRaises(ValueError):
            evaluate([], k=3)
        dup = [case(["a"], {"a": 1}), case(["a"], {"a": 1})]
        with self.assertRaises(ValueError):
            evaluate(dup, k=1)

    def test_unknown_gate_metric_rejected(self):
        report = evaluate([case(["a"], {"a": 1})], k=1)
        with self.assertRaises(ValueError):
            regression_gate(report, thresholds={"faithfulness": 0.5})
        with self.assertRaises(ValueError):
            regression_gate(report, baseline={"nope": 0.5})


if __name__ == "__main__":
    unittest.main()
