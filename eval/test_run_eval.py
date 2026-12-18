"""Offline regression tests for the retrieval benchmark."""

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from eval import run_eval


class RetrievalMetricsTest(unittest.TestCase):
    def evaluate(self, *results):
        dataset = [
            {"question": str(i), "expected_sources": ["target"]}
            for i in range(len(results))
        ]
        output = io.StringIO()
        with (
            patch.object(run_eval, "retrieve_sources", side_effect=results),
            patch.object(run_eval.time, "perf_counter", side_effect=[0, 1, 2, 9]),
            redirect_stdout(output),
        ):
            rows = run_eval.evaluate_retrieval(None, dataset, "baseline", None, False, "test")
            summary = run_eval.summarize(rows, {})
            run_eval.print_table([("baseline", summary)], with_answers=False)
        return summary, rows, output.getvalue()

    def test_timeout_and_empty_response_keep_the_same_denominator(self):
        empty, normal_rows, _ = self.evaluate(["target"], [])
        failed, rows, _ = self.evaluate(["target"], TimeoutError("private details"))
        for summary in (empty, failed):
            self.assertEqual(summary["n"], 2)
            self.assertEqual(summary["source_hit"], 0.5)
            self.assertEqual(summary["mrr"], 0.5)
            self.assertEqual(summary["recall"], {1: 0.5, 3: 0.5, 5: 0.5})
        self.assertEqual((empty["n_success"], empty["n_failed"]), (2, 0))
        self.assertEqual(empty["source_hit_success"], 0.5)
        self.assertEqual(empty["retrieval_latency"], 4)
        self.assertIsNone(normal_rows[1]["retrieval_error"])
        self.assertEqual((failed["n_success"], failed["n_failed"]), (1, 1))
        self.assertEqual(failed["source_hit_success"], 1)
        self.assertEqual(failed["retrieval_latency"], 1)
        self.assertEqual([row["question"] for row in rows], ["0", "1"])
        self.assertEqual(rows[1]["retrieval_error"], "TimeoutError")
        self.assertIsNone(rows[1]["retrieval_latency"])
        self.assertNotIn("private details", json.dumps(rows))

    def test_all_failed_has_no_success_rate_or_average_latency(self):
        summary, rows, table = self.evaluate(RuntimeError(), TimeoutError())
        self.assertEqual((summary["n"], summary["n_success"], summary["n_failed"]), (2, 0, 2))
        self.assertEqual(summary["source_hit"], 0)
        self.assertEqual(summary["mrr"], 0)
        self.assertIsNone(summary["source_hit_success"])
        self.assertIsNone(summary["retrieval_latency"])
        self.assertNotIn("ms", table)
        json.dumps([summary, rows], allow_nan=False)

    def test_success_preserves_ranking_and_cutoff(self):
        summary, _, _ = self.evaluate(["other", "target", "target"], ["x"] * 5 + ["target"])
        self.assertEqual(summary["source_hit"], 0.5)
        self.assertEqual(summary["mrr"], 0.25)
        self.assertEqual(summary["recall"], {1: 0, 3: 0.5, 5: 0.5})
        self.assertEqual(summary["n_failed"], 0)

    def test_no_samples(self):
        self.assertEqual(self.evaluate()[0], {})
