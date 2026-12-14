import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from round2 import train_pair
from round3 import analyze
from round3 import train_eval


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


ENV = {
    "device": "cuda:0", "gpu": "test", "gpu_compute_capability": [8, 9],
    "gpu_total_memory_bytes": 2**33, "python": "3.12", "os": "test",
    "torch": "test", "cuda": "test", "cudnn": 1, "cpu_threads": 1,
    "float32_matmul_precision": "high", "cuda_matmul_allow_tf32": True,
    "cudnn_allow_tf32": True,
}
PROVENANCE = {"test": digest("frozen")}


def fake_record(seed, variant):
    config = analyze.r2.expected_config(variant)
    _, starts = train_pair.batch_plan(torch, seed, config)
    spec = analyze.expected_record(seed, variant, PROVENANCE, ENV, starts)
    delta = (seed - analyze.SEEDS[0]) / 1000
    old = 2.9 + delta if variant == "d8" else 3.0
    new = 3.15 if variant == "d8" else 3.05
    means = {"old": old, "new": new}
    trained = digest(f"{seed}/{variant}/trained")
    row = {
        **spec,
        "warmup_loss": [{"step": step, "domain": "text", "loss": 5.0} for step in (-1, 0)],
        "training_loss": [
            {"step": step, "domain": analyze.DOMAINS[(step - 1) % 3], "loss": 3.0}
            for step in range(1, 901)
        ],
        "timing_seconds": dict.fromkeys(train_eval.PHASES, 1.0),
        "memory": {
            phase: {"peak_allocated_bytes": 2**30, "peak_reserved_bytes": 2**31}
            for phase in train_eval.PHASES
        },
        "training_positions": 900 * 16 * 128,
        "train_positions_per_second": 900 * 16 * 128,
        "evaluation": {
            pool: {domain: [value] * analyze.WINDOWS for domain in analyze.DOMAINS}
            for pool, value in means.items()
        },
        "evaluation_mean_bpc": {
            pool: {"domains": dict.fromkeys(analyze.DOMAINS, value), "macro": value}
            for pool, value in means.items()
        },
        "weight_sha256": {
            "initial": digest(f"{seed}/{variant}/init"),
            "before_eval": trained, "after_old": trained, "after_new": trained,
        },
        "checkpoint": None,
    }
    if seed == analyze.SEEDS[0]:
        row["checkpoint"] = {"path": f"checkpoints/{train_eval.checkpoint_name(row)}", "sha256": digest("checkpoint")}
    return spec, row


class TestAnalysis(unittest.TestCase):
    def test_sign_flip_and_interval(self):
        identical = analyze.paired_statistics([0.5] * 10)
        self.assertEqual(identical["seed_t_ci95_bpc"], [0.5, 0.5])
        self.assertEqual(identical["two_sided_sign_flip_p"], 2 / 1024)
        self.assertEqual(analyze.paired_statistics([0.0] * 10)["two_sided_sign_flip_p"], 1.0)

    def test_window_se_preserves_code_strata_and_architecture_pairing(self):
        # 固定来源之间的水平断点不会贡献分层来源内部的抽窗方差。
        windows = {pool: {domain: [0.0] * 160 for domain in analyze.DOMAINS} for pool in analyze.POOLS}
        windows["new"]["code"] = [1.0] * 54 + [2.0] * 53 + [3.0] * 53
        windows["old"]["text"] = [0.0, 2.0] * 80
        diagnostic = analyze.window_diagnostic(windows)
        self.assertEqual(diagnostic["new"]["code"], 0)
        self.assertAlmostEqual(diagnostic["old"]["text"], 159**-0.5)
        self.assertAlmostEqual(diagnostic["did"]["macro"], diagnostic["old"]["text"] / 3)

    def test_tampered_record_rejected(self):
        spec, row = fake_record(2072, "d8")
        cases = (
            ("状态", ("weight_sha256", "after_new"), digest("different"), "state digests"),
            ("采样", ("train_starts_sha256",), digest("different"), "train_starts_sha256"),
            ("数据", ("provenance", "test"), digest("different"), "provenance"),
            ("窗口", ("evaluation", "old", "math"), [3.0] * 159, "window BPC"),
            ("均值", ("evaluation_mean_bpc", "new", "macro"), 7, "macro BPC"),
            ("曲线", ("training_loss",), [], "training_loss"),
            ("吞吐", ("train_positions_per_second",), -1, "train throughput"),
            ("显存", ("memory", "train", "peak_reserved_bytes"), 2**34, "超过设备总量"),
        )
        for name, keys, value, error in cases:
            with self.subTest(name=name):
                modified = copy.deepcopy(row)
                target = modified
                for key in keys[:-1]:
                    target = target[key]
                target[keys[-1]] = value
                with self.assertRaisesRegex(ValueError, error):
                    analyze.validate_evidence(Path("."), modified, spec, torch)

    def test_checkpoint_state_is_verified(self):
        spec, row = fake_record(2071, "d8")
        checkpoint = {"weight": torch.arange(2)}
        digest_value = train_eval.state_digest(checkpoint)
        row["weight_sha256"].update(dict.fromkeys(("before_eval", "after_old", "after_new"), digest_value))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "checkpoints" / train_eval.checkpoint_name(row)
            path.parent.mkdir()
            torch.save(checkpoint, path)
            row["checkpoint"] = {"path": path.relative_to(root).as_posix(), "sha256": analyze.r2.sha256(path)}
            analyze.validate_evidence(root, row, spec, torch)
            torch.save({"weight": torch.arange(3)}, path)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                analyze.validate_evidence(root, row, spec, torch)
            row["checkpoint"]["sha256"] = analyze.r2.sha256(path)
            with self.assertRaisesRegex(ValueError, "state digest mismatch"):
                analyze.validate_evidence(root, row, spec, torch)

    def test_partial_never_publishes_and_full_is_reproducible(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "round3"
            out = root / "results" / "lm"
            out.mkdir(parents=True)
            (root.parent / "round2").mkdir()
            for source in (root / "analyze.py", root / "prepare_data.py", root.parent / "round2" / "analyze_lm.py"):
                source.write_text("synthetic script\n", encoding="utf-8")
            json_path = root / "results" / "did.json"
            md_path = root / "DID_RESULTS.md"

            def write(seed, variant):
                _, row = fake_record(seed, variant)
                (out / f"s{seed}_{variant}.json").write_text(json.dumps(row), encoding="utf-8")

            with (patch.object(analyze, "verify_provenance", return_value=PROVENANCE),
                  contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())):
                write(2071, "d8")
                self.assertEqual(analyze.run(root, portable=True), 2)
                self.assertFalse(json_path.exists())
                self.assertFalse(md_path.exists())
                for seed in analyze.SEEDS:
                    for variant in analyze.VARIANTS:
                        write(seed, variant)
                self.assertEqual(analyze.run(root), 1)  # 缺少本地检查点的严格模式失败。
                self.assertEqual(analyze.run(root, portable=True), 0)
                report = json.loads(json_path.read_bytes())
                macro = report["summary"]["paired_differences_bpc"]["did"]["macro"]
                self.assertAlmostEqual(macro["mean_bpc"], 0.1955)
                self.assertAlmostEqual(report["summary"]["leave_one_pair_out"][0]["did_mean_bpc"]["macro"], 0.195)
                self.assertEqual(report["summary"]["reversals"]["macro"]["old_d8_new_d10"], 10)
                self.assertEqual(analyze.run(root, verify=True, portable=True), 0)
                md_path.write_text("changed", encoding="utf-8")
                self.assertEqual(analyze.run(root, verify=True, portable=True), 1)
                self.assertEqual(md_path.read_text(encoding="utf-8"), "changed")


if __name__ == "__main__":
    unittest.main()
