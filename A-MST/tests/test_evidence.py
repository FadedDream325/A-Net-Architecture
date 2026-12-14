from copy import deepcopy
import json
from pathlib import Path
import unittest

from experiments.evidence import analyze, compare_summary, read_archive, sign_flip, window_overlap


ROOT = Path(__file__).resolve().parents[1]


class EvidenceChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.compact = json.loads((ROOT / "data/final_rows.json").read_text(encoding="utf-8"))

    def test_missing_pair_is_rejected(self):
        compact = deepcopy(self.compact)
        compact["rows"].pop()
        with self.assertRaisesRegex(ValueError, "配对缺失"):
            analyze(compact)

    def test_duplicate_is_rejected(self):
        compact = deepcopy(self.compact)
        compact["rows"].append(compact["rows"][0])
        with self.assertRaisesRegex(ValueError, "配对记录重复"):
            analyze(compact)

    def test_inconsistent_macro_is_rejected(self):
        compact = deepcopy(self.compact)
        compact["rows"][0]["bits_per_byte_mean"] += 0.01
        with self.assertRaisesRegex(ValueError, "数值不一致"):
            analyze(compact)

    def test_paired_values_checkpoints_and_seed_order(self):
        result = analyze(self.compact)
        pairs = result["paired_differences"]
        self.assertAlmostEqual(pairs["8+4 - Transformer"]["domain_macro"]["mean"], -0.10522340097469766)
        self.assertAlmostEqual(pairs["10+2 - Transformer"]["file_macro_code"]["mean"], -0.08070167032616367)
        self.assertAlmostEqual(pairs["10+2 - 8+4"]["code"]["mean"], 0.03505292202422202)
        self.assertAlmostEqual(result["groups"]["8+4"]["domain_macro_by_checkpoint"]["192"]["mean"], 3.180641633012823)
        self.assertEqual(pairs["10+2 - 8+4"]["domain_macro"]["two_sided_sign_flip_p"], 0.5)
        self.assertEqual(result, analyze({**self.compact, "rows": self.compact["rows"][::-1]}))

    def test_exact_two_sided_sign_flip(self):
        self.assertEqual(sign_flip((1, 2, 3)), 0.25)
        self.assertEqual(sign_flip((1, 2, -3)), 1.0)
        self.assertEqual(sign_flip((0, 0, 1)), 1.0)

    def test_window_overlap_counts_heldout_positions(self):
        self.assertEqual(window_overlap(b"aba\nca", b"ababa", 2), {"overlapping_windows": 4, "total_windows": 4})
        self.assertEqual(window_overlap(b"abababa", b"abb", 2), {"overlapping_windows": 1, "total_windows": 2})
        self.assertEqual(window_overlap(b"ab", b"abc", 4), {"overlapping_windows": 0, "total_windows": 0})

    def test_compact_preserves_archive_history_and_timing(self):
        result = analyze(self.compact)
        self.assertEqual(result["archive_verification"], self.compact["archive_verification"])
        overlap = result["archive_verification"]["final_code_holdout_overlap"]
        self.assertEqual(overlap["total_by_width"], {
            "64": {"overlapping_windows": 878, "total_windows": 236276},
            "128": {"overlapping_windows": 37, "total_windows": 236084},
            "256": {"overlapping_windows": 0, "total_windows": 235700},
        })
        self.assertEqual(overlap["total_across_widths"], {"overlapping_windows": 915, "total_windows": 708060})
        timing = result["groups"]["8+4"]["timing"]
        self.assertAlmostEqual(timing["median_train_seconds"], 56.7799692999688)
        self.assertAlmostEqual(timing["median_text_batch1_p50_ms"], 3.503664016723633)
        self.assertAlmostEqual(timing["median_text_batch16_p50_ms"], 13.404608249664307)

    @unittest.skipUnless((ROOT / ".audit/source.zip").is_file(), "本地固定提交 ZIP 未提供")
    def test_archive_matches_compact_and_summary(self):
        compact, checks, upstream = read_archive(ROOT / ".audit/source.zip")
        self.assertEqual(compact, self.compact)
        self.assertEqual(checks["evidence_files_verified"], 86)
        self.assertEqual(checks["corpus_files_verified"], 12)
        self.assertEqual(checks["training_rows_total"], 97)
        self.assertEqual(checks["final_rows"], 9)
        compare_summary(analyze(compact), upstream)


if __name__ == "__main__":
    unittest.main()
