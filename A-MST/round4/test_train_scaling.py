import copy
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from round4 import train_scaling as r4


class ScalingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.torch = torch
        torch.set_num_threads(1)
        cls.module, source = r4.r2.pinned_model(r4.r2.SOURCE)
        cls.design = r4.make_design(torch, cls.module, source)

    def test_design(self):
        self.assertEqual(len(self.design["cells"]), 41)
        self.assertEqual(self.design["fit_widths"], [256, 384, 512])
        for phase, expected in (("fit", 105), ("equal", 3), ("holdout", 15)):
            runs = list(r4.runs_for_phase(self.design, phase))
            self.assertEqual(len(runs), expected)
            self.assertEqual(len({r4.result_name(seed, cell) for seed, cell in runs}), expected)
        self.assertLess(abs(self.design["equal_storage_control"]["signed_relative_error"]), 0.01)

    def test_pair_sampling(self):
        config = r4.configuration("formal")
        plans = [r4.batch_plan(self.torch, seed, m, config) for seed, m in
                 ((2091, 1024), (2091, 1024), (2092, 1024), (2091, 2048))]
        self.assertEqual(plans[0][1], plans[1][1])
        self.assertEqual(len({plan[1] for plan in plans}), 3)
        self.assertEqual(len(plans[0][0]), 902)
        self.assertTrue(all(0 <= int(ids.min()) <= int(ids.max()) < 1024 for ids in plans[0][0]))

    def test_training_and_validation(self):
        torch = self.torch
        config = r4.configuration("cpu-test")
        rng = random.Random(12)
        test_m = 13
        window = config["seq"] + 1
        data = (
            {f"m{test_m}_{name}.bin": rng.randbytes(test_m * window) for name in r4.r2.DOMAINS},
            {f"eval_{name}.bin": rng.randbytes(config["windows_per_domain"] * window)
             for name in r4.r2.DOMAINS},
        )
        for architecture in ("a12", "a6", "T"):
            with self.subTest(architecture=architecture):
                cell = r4.model_cell(torch, self.module, "cpu-test", 8, test_m, architecture, config, ffn=16)
                plan, expected = r4.expected_record(torch, 2091, cell, config, {}, {"device": "cpu"})
                record = r4.train(torch, self.module, data, plan, expected, torch.device("cpu"), {})
                r4.validate_record(record, expected)
                self.assertEqual(set(record["checkpoints"]), {"1", "2"})
                self.assertEqual(record["warmup_seen_positions"], 32)
                self.assertEqual(record["checkpoints"]["2"]["train_seen_positions"], 32)
                self.assertNotEqual(record["checkpoints"]["1"]["weight_sha256"],
                                    record["checkpoints"]["2"]["weight_sha256"])
                self.assertEqual(len(record["checkpoints"]["2"]["evaluation"]["text"]), 4)
                invalid = copy.deepcopy(record)
                invalid["checkpoints"]["2"]["evaluation"]["math"].pop()
                with self.assertRaises(ValueError):
                    r4.validate_record(invalid, expected)

    def test_predictions_gate(self):
        fit = next(cell for cell in self.design["cells"] if cell["phase"] == "fit")
        design = {"cells": [fit, *[cell for cell in self.design["cells"] if cell["phase"] == "holdout"]],
                  "seeds": [2091]}
        design_sha = "a" * 64
        with tempfile.TemporaryDirectory() as directory, patch.object(r4, "HERE", Path(directory)):
            root = Path(directory)
            (root / "fit_scaling.py").write_bytes(b"fit code")
            results = root / "results"
            (results / "fit").mkdir(parents=True)
            fit_result = results / "fit" / r4.result_name(2091, fit)
            fit_result.write_bytes(b"frozen fit result")
            prediction = {
                "schema_version": 1, "design_sha256": design_sha,
                "fit_script_sha256": r4.r3.file_digest(root / "fit_scaling.py"),
                "fit_records_sha256": {fit_result.relative_to(root).as_posix(): r4.r3.file_digest(fit_result)},
                "holdout_predictions": [
                    {"width": 768, "windows_per_domain_train": 3072, "architecture": arch, "step": step}
                    for arch in r4.ARCHITECTURES if arch != "T" for step in r4.CHECKPOINT_STEPS
                ],
            }
            raw = json.dumps(prediction).encode()
            (results / "predictions.json").write_bytes(raw)
            digest = r4.r2.sha256(raw)
            (results / "predictions.sha256").write_bytes(f"{digest}\n".encode())
            self.assertEqual(r4.verify_predictions(design, design_sha), digest)
            fit_result.write_bytes(b"changed result")
            with self.assertRaisesRegex(ValueError, "changed fit record"):
                r4.verify_predictions(design, design_sha)

    def test_smoke_inputs_are_independent_of_workspace_data(self):
        config = r4.configuration("smoke")
        with tempfile.TemporaryDirectory() as directory, patch.object(r4, "HERE", Path(directory)):
            train, evaluation, info = r4.load_inputs(config, smoke=True)
        self.assertEqual(info["data_kind"], "synthetic_smoke_only")
        self.assertEqual(len(train["m1024_text.bin"]), 1024 * 129)
        self.assertEqual(len(evaluation["eval_text.bin"]), 4 * 129)


if __name__ == "__main__":
    unittest.main()
