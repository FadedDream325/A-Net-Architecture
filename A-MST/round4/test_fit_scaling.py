import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from round4 import fit_scaling as scaling
from round4 import train_scaling as trainer


ENVIRONMENT = {
    "device": "cuda:0", "gpu": "isolated-test", "gpu_compute_capability": [8, 9],
    "gpu_total_memory_bytes": 2**34, "python": "3.12", "os": "test", "torch": "test", "cuda": "test",
    "cudnn": 1, "cpu_threads": 1, "float32_matmul_precision": "high",
    "cuda_matmul_allow_tf32": True, "cudnn_allow_tf32": True,
}
PROVENANCE = {"test_origin": "isolated"}


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def design_fixture():
    cfg = trainer.configuration("formal")
    cells = []
    for phase, shapes, architectures in (
        ("fit", scaling.FIT_SHAPES, trainer.ARCHITECTURES),
        ("holdout", ((768, 3072),), trainer.ARCHITECTURES),
        ("equal", ((592, 3072),), ("T",)),
    ):
        for d, m in shapes:
            for a in architectures:
                entry = {
                    "phase": phase, "width": d, "windows_per_domain_train": m, "architecture": a,
                    "ffn": trainer.FFN[d], "bytes_per_domain_train": m * 129,
                }
                cells.append({**entry, "params": trainer.analytical_params(entry, cfg)})
    return {
        "schema_version": 1, "seeds": list(scaling.SEEDS), "fit_widths": [256, 384, 512],
        "holdout_width": 768, "windows_per_domain": [1024, 2048, 3072], "cells": cells, "config": cfg,
    }


def fake_result(seed, cell, cfg, provenance):
    key = scaling.cell_id(cell)
    points = {}
    for step in scaling.STEPS:
        z = np.log((step + 2) / 452)
        active = cell["params"]["active_parameters_one_forward"]
        u = cell["params"]["unique_trainable"] / active - 1
        macro = float(3 + .01 * (seed - 2092) - .13 * np.log(active / 37_501_632)
                      - .06 * np.log(key[1] / 2048) - .18 * z + .01 * z**2 + .38 * u)
        state_hash = digest(f"state/{seed}/{key}/{step}")
        item = {
            "evaluation": {name: [macro] * 160 for name in scaling.DOMAINS},
            "evaluation_mean_bpc": {"domains": dict.fromkeys(scaling.DOMAINS, macro), "macro": macro},
            "weight_sha256": state_hash, "weight_sha256_after_eval": state_hash,
            "state_dict": None, "train_seen_positions": step * 2048,
        }
        if trainer.needs_state({**cell, "seed": seed}, step):
            stem = trainer.result_name(seed, cell).removesuffix(".json")
            item["state_dict"] = {"path": f"checkpoints/{stem}_t{step}_{state_hash}.pt", "sha256": digest(stem)}
        points[str(step)] = item
    phases = ["initialize", "warmup", *(f"eval_{step}" for step in scaling.STEPS),
              *(f"train_to_{step}" for step in scaling.STEPS)]
    return {
        **cell, "round": 4, "schema_version": 1, "seed": seed, "config": cfg, "provenance": provenance,
        "environment": ENVIRONMENT, "train_starts_sha256": digest(f"{seed}/{key[1]}"),
        "initial_weight_sha256": digest(f"initial/{seed}/{key}"), "checkpoints": points,
        "warmup_loss": [{"step": step, "domain": "text", "loss": 4.0} for step in (-1, 0)],
        "training_loss": [
            {"step": step, "domain": scaling.DOMAINS[(step - 1) % 3], "loss": 3.0} for step in range(1, 901)
        ],
        "timing_seconds": dict.fromkeys(phases, 1.0),
        "memory": {phase: {"peak_allocated_bytes": 2**30, "peak_reserved_bytes": 2**31} for phase in phases},
        "warmup_seen_positions": 4096, "train_seconds": 3.0, "train_positions_per_second": 900 * 2048 / 3,
    }


class ScalingTest(unittest.TestCase):
    def test_analytic_jacobian(self):
        logs = np.array([[0.2, -0.4, 0.6], [-0.1, 0.3, 0.8]])
        organization = np.array([0.2, 0.4])
        candidate = np.array([2.3, 0.7, 0.5, 0.4, 0.8, 0.3, 0.2, -0.5, 0.4])
        _, jac = scaling.power_terms(logs, organization, candidate, "B")
        eps = 1e-6
        for index, unit in enumerate(np.eye(len(candidate))):
            high, _ = scaling.power_terms(logs, organization, candidate + eps * unit, "B")
            low, _ = scaling.power_terms(logs, organization, candidate - eps * unit, "B")
            np.testing.assert_allclose(jac[:, index], (high - low) / (2 * eps), atol=1e-8)

    def test_mean_intervals_use_three_independent_seed_values(self):
        result = scaling.estimate([1.0, 2.0, 3.0])
        self.assertEqual(result["mean"], 2)
        self.assertAlmostEqual(result["t95_mean_ci"][1], 2 + scaling.DF2_T_CRITICAL / np.sqrt(3))
        with self.assertRaisesRegex(ValueError, "三条"):
            scaling.estimate([1.0, 2.0] * 3)

    def test_prediction_gate_and_independent_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            design = design_fixture()
            design_file = root / "design.json"
            design_file.write_bytes(scaling.json_bytes(design))
            (root / "fit_scaling.py").write_bytes(b"synthetic fit code\n")
            (root / "results" / "fit").mkdir(parents=True)
            fit_path = root / "results" / "predictions.json"

            def write_record(cell, seed, provenance=PROVENANCE):
                result = fake_result(seed, cell, design["config"], provenance)
                path = root / "results" / cell["phase"] / trainer.result_name(seed, cell)
                path.write_bytes(scaling.json_bytes(result))
                return path

            with (patch.object(scaling, "load_provenance", return_value=PROVENANCE),
                  patch.object(trainer, "HERE", root)):
                with self.assertRaisesRegex(ValueError, "0/105"):
                    scaling.execute(root, "predict", portable=True)
                self.assertFalse(fit_path.exists())
                fit_paths = [
                    write_record(cell, seed) for cell in design["cells"] if cell["phase"] == "fit" for seed in scaling.SEEDS
                ]
                with patch.object(scaling, "read_phase", wraps=scaling.read_phase) as reads:
                    scaling.execute(root, "predict", portable=True)
                    self.assertEqual([call.args[1] for call in reads.call_args_list], ["fit"])
                predicted = json.loads(fit_path.read_bytes())
                self.assertEqual(len(predicted["holdout_predictions"]), 12)
                self.assertEqual(predicted["fit_rows_per_seed"], 84)
                self.assertEqual(len(predicted["fit_records_sha256"]), 105)
                sha = trainer.verify_predictions(design, scaling.sha256(design_file))
                frozen = fit_path.read_bytes()
                old_fit_bytes = fit_paths[0].read_bytes()
                tampered = json.loads(old_fit_bytes)
                tampered["checkpoints"]["225"]["weight_sha256_after_eval"] = digest("mismatched")
                fit_paths[0].write_bytes(scaling.json_bytes(tampered))
                with self.assertRaisesRegex(ValueError, "changed weight digest"):
                    scaling.execute(root, "evaluate", portable=True)
                self.assertEqual(fit_path.read_bytes(), frozen)
                fit_paths[0].write_bytes(old_fit_bytes)
                (root / "results" / "holdout").mkdir()
                for cell in design["cells"]:
                    if cell["phase"] == "holdout":
                        for seed in scaling.SEEDS:
                            write_record(cell, seed, {**PROVENANCE, "predictions_sha256": sha})
                scaling.execute(root, "evaluate", portable=True)
                evaluated_path = root / "results" / "scaling_evaluation.json"
                evaluated = json.loads(evaluated_path.read_bytes())
                self.assertEqual(len(evaluated["comparison"]), 12)
                self.assertEqual(evaluated["primary_900_step_verdict"]["prediction_model_supported"], "B")
                self.assertLess(evaluated["mae_by_step"]["900"]["B"]["mae_across_cell_means_bpc"], 1e-12)
                scaling.execute(root, "verify", portable=True)
                self.assertEqual(fit_path.read_bytes(), frozen)


if __name__ == "__main__":
    unittest.main()
