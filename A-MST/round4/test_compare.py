import unittest

import compare


class CompareTest(unittest.TestCase):
    def test_paired_difference_and_interval(self):
        pair = compare.paired((1.0, 2.0, 3.0), (1.5, 1.0, 1.0))
        self.assertEqual(pair["differences_t_minus_anet"], [-0.5, 1.0, 2.0])
        self.assertEqual(pair["anet_wins"], 2)
        self.assertEqual(pair["transformer_wins"], 1)
        self.assertAlmostEqual(pair["mean"], 5 / 6)
        self.assertAlmostEqual(pair["ci95_t"][0], -2.2924714065365657)
        self.assertAlmostEqual(pair["ci95_t"][1], 3.9591380732032327)
        with self.assertRaises(ValueError):
            compare.paired((1.0, 2.0), (1.0, 2.0))

    def test_progress_resources_and_matching(self):
        keys = [(512, 3072, a) for a in compare.ARCHS] + [(592, 3072, "T")]
        cells, records = {}, {}
        for key in keys:
            width, m, arch = key
            cells[key] = {"bytes_per_domain_train": m * 129, "phase": "fit" if width == 512 else "equal"}
            params = {"active_parameters_one_forward": width, "unique_trainable": width + 80,
                      "reference_parameters": width + 160, "dense_forward_mac_per_sequence": width * 50}
            record = {
                "params": params, "warmup_seen_positions": 4096, "config": {"batch": 16, "seq": 128},
                "timing_seconds": {f"train_to_{p}": i + 1 for i, p in enumerate(compare.STEPS)},
                "memory": {f"train_to_{p}": {"peak_allocated_bytes": 10 + i, "peak_reserved_bytes": 20 + i}
                           for i, p in enumerate(compare.STEPS)},
                "checkpoints": {
                    str(p): {"evaluation_mean_bpc": {"macro": 2.0 if arch != "a8" else 2.2 - p / 1000},
                             "train_seen_positions": p * 2048} for p in compare.STEPS},
            }
            records[key] = [record] * 3
        result = compare.comparisons({"seeds": [2091, 2092, 2093], "active_match_relative_tolerance": 0.01},
                                     cells, records)
        summary = result["matched_activity"][0]["checkpoints"][-1]
        self.assertEqual(summary["best_shared_depth"], [8])
        self.assertAlmostEqual(summary["t_minus_anet"]["a8"]["change_from_225"], 0.675)
        self.assertEqual(summary["models"]["T"]["mean_train_seconds"], 6)
        self.assertEqual(summary["models"]["T"]["mean_peak_allocated_bytes"], 12)
        self.assertEqual(summary["models"]["T"]["mean_positions_per_second"], 307_200)
        self.assertIn("近似等唯一存储", compare.markdown(result).decode())
