#!/usr/bin/env python3
"""Unit tests for tools/benchmark/scorer.py (hand-computed Gouyon et al. cases)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scorer import (
    TrackResult,
    abs_pct_error,
    aggregate,
    aggregate_by_genre,
    is_acc1,
    is_acc2,
    score_track,
    worst_disagreements,
)


class TestScorer(unittest.TestCase):
    def test_exact_match(self):
        self.assertTrue(is_acc1(120.0, 120.0))
        self.assertTrue(is_acc2(120.0, 120.0))
        self.assertAlmostEqual(abs_pct_error(120.0, 120.0), 0.0, places=6)

    def test_within_3_percent_passes_acc1_and_acc2(self):
        # 120 * 1.03 = 123.6, 120 * 0.97 = 116.4
        self.assertTrue(is_acc1(123.6, 120.0))
        self.assertTrue(is_acc1(116.4, 120.0))
        self.assertTrue(is_acc2(123.6, 120.0))
        self.assertTrue(is_acc2(116.4, 120.0))
        self.assertAlmostEqual(abs_pct_error(123.6, 120.0), 3.0, places=6)

    def test_at_5_percent_fails_both_acc1_and_acc2(self):
        # 120 * 1.05 = 126.0, 120 * 0.95 = 114.0
        self.assertFalse(is_acc1(126.0, 120.0))
        self.assertFalse(is_acc1(114.0, 120.0))
        self.assertFalse(is_acc2(126.0, 120.0))
        self.assertFalse(is_acc2(114.0, 120.0))
        self.assertAlmostEqual(abs_pct_error(126.0, 120.0), 5.0, places=6)

    def test_octave_and_triple_factors_for_acc2(self):
        # ×2 (240 vs 120), ×½ (60 vs 120), ×3 (360 vs 120), ×⅓ (40 vs 120)
        for est in (240.0, 240.0 * 1.03, 60.0, 60.0 * 0.97, 360.0, 40.0):
            self.assertFalse(is_acc1(est, 120.0), f"expected Acc1 False for {est}")
            self.assertTrue(is_acc2(est, 120.0), f"expected Acc2 True for {est}")

        # 5% off ×2 (252 vs 240) and ×3/2 (180 vs 120) must fail Acc2.
        self.assertFalse(is_acc2(252.0, 120.0))
        self.assertFalse(is_acc2(180.0, 120.0))

    def test_abstention_counts_as_miss_on_all_and_excluded_on_answered(self):
        rows = [
            TrackResult("a.wav", "rock", 120.0, 120.0, "locked", 0.1),  # Acc1 + Acc2
            TrackResult("b.wav", "rock", 120.0, 240.0, "locked", 0.1),  # Acc2 only (100% err)
            TrackResult("c.wav", "jazz", 100.0, 120.0, "locked", 0.1),  # Miss (20% err)
            TrackResult("d.wav", "jazz", 100.0, None, "abstain", 0.1),  # Abstain
            TrackResult("e.wav", "jazz", None, None, "error", 0.0),     # Unannotated -> excluded
        ]
        m, verdicts = aggregate(rows)
        self.assertEqual(m.total_scorable, 4)
        self.assertEqual(m.answered, 3)
        self.assertEqual(m.abstained, 1)
        self.assertEqual(m.acc1_hits, 1)
        self.assertEqual(m.acc2_hits, 2)

        # Over all 4 scorable tracks: Acc1 = 1/4 = 25%, Acc2 = 2/4 = 50%
        self.assertAlmostEqual(m.acc1_all, 25.0, places=6)
        self.assertAlmostEqual(m.acc2_all, 50.0, places=6)

        # Over 3 answered tracks: Acc1 = 1/3 = 33.333%, Acc2 = 2/3 = 66.667%
        self.assertAlmostEqual(m.acc1_answered, 100.0 / 3.0, places=6)
        self.assertAlmostEqual(m.acc2_answered, 200.0 / 3.0, places=6)

        # MAPE over answered: (0% + 100% + 20%) / 3 = 40%
        self.assertAlmostEqual(m.mape_answered, 40.0, places=6)
        self.assertAlmostEqual(m.median_ape_answered, 20.0, places=6)

        # Worst disagreements exclude abstentions and sort descending by abs % error.
        worst = worst_disagreements(verdicts, n=2)
        self.assertEqual([w.file for w in worst], ["b.wav", "c.wav"])

        # Per-genre breakdown.
        by_genre = aggregate_by_genre(rows)
        self.assertEqual(set(by_genre.keys()), {"jazz", "rock"})
        self.assertAlmostEqual(by_genre["rock"].acc1_all, 50.0, places=6)
        self.assertAlmostEqual(by_genre["rock"].acc2_all, 100.0, places=6)
        self.assertEqual(by_genre["jazz"].abstained, 1)
        self.assertAlmostEqual(by_genre["jazz"].acc1_all, 0.0, places=6)

    def test_abstention_verdict_is_not_acc1_or_acc2(self):
        v = score_track(TrackResult("x.wav", "pop", 120.0, None, "abstain", 0.2))
        self.assertIsNotNone(v)
        assert v is not None
        self.assertFalse(v.answered)
        self.assertFalse(v.acc1)
        self.assertFalse(v.acc2)
        self.assertIsNone(v.abs_pct_error)

    def test_corrupt_error_and_unannotated_excluded_from_scorable_not_abstention(self):
        rows = [
            TrackResult("ok.wav", "blues", 100.0, 100.0, "locked", 0.1),
            TrackResult("corrupt.wav", "jazz", 107.8, None, "error", 0.0),
            TrackResult("no_annot.wav", "reggae", None, 90.0, "locked", 0.1),
        ]
        m, verdicts = aggregate(rows)
        self.assertEqual(m.total_rows, 3)
        self.assertEqual(m.total_scorable, 1)
        self.assertEqual(m.errored, 1)
        self.assertEqual(m.unannotated, 1)
        self.assertEqual(m.abstained, 0)
        self.assertEqual(len(verdicts), 1)
        self.assertAlmostEqual(m.acc1_all, 100.0, places=6)


if __name__ == "__main__":
    unittest.main()
