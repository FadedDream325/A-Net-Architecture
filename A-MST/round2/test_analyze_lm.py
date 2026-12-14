from contextlib import redirect_stderr, redirect_stdout
import copy
import hashlib
import io
import json
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from round2 import analyze_lm as analysis


ENV = {
    "device": "cuda:0", "gpu": "test device", "gpu_compute_capability": [8, 6],
    "gpu_total_memory_bytes": 8 * 2**30, "python": "3.12.10", "os": "test OS",
    "torch": "2.9.1+cu128", "cuda": "12.8", "cudnn": 91002, "cpu_threads": 1,
    "float32_matmul_precision": "high", "cuda_matmul_allow_tf32": True, "cudnn_allow_tf32": True,
}


class AnalyzeLMTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        parent = Path(temp.name)
        self.root = parent / "round2"
        self.data = self.root / "data"
        self.output = self.root / "results" / "lm"
        self.output.mkdir(parents=True)
        self.data.mkdir()
        trainer = self.root / "train_pair.py"
        trainer.write_bytes(b"# fixture")
        archive_path = parent / ".audit" / "source.zip"
        archive_path.parent.mkdir()
        source = b"# fixture model"
        with zipfile.ZipFile(archive_path, "w") as archive:
            archive.comment = analysis.SOURCE_COMMIT.encode()
            archive.writestr(
                f"A-Net-Architecture-{analysis.SOURCE_COMMIT}/experiments/anet_v2/lang50m/model.py", source
            )
        hashes = {}
        for split, size in (("train", 1_350_000), ("eval", 160 * 129)):
            for domain in analysis.DOMAINS:
                path = self.data / f"{split}_{domain}.bin"
                path.write_bytes(b"x" * size)
                hashes[path.name] = analysis.sha256(path)
        self.manifest = self.data / "manifest.json"
        self.manifest.write_text(json.dumps({"files": hashes}), encoding="utf-8")
        self.provenance = {
            "source_commit": analysis.SOURCE_COMMIT,
            "source_archive_sha256": analysis.sha256(archive_path),
            "model_sha256": hashlib.sha256(source).hexdigest(),
            "trainer_sha256": analysis.sha256(trainer),
            "data_manifest_sha256": analysis.sha256(self.manifest),
            "data_files": hashes,
        }
        pins = patch.multiple(
            analysis, SOURCE_ARCHIVE_SHA=self.provenance["source_archive_sha256"],
            DATA_MANIFEST_SHA=self.provenance["data_manifest_sha256"],
            MODEL_SHA=self.provenance["model_sha256"],
        )
        pins.start()
        self.addCleanup(pins.stop)

    def record(self, seed, variant):
        cfg = analysis.expected_config(variant)
        params = analysis.expected_params(variant)
        means = {
            domain: base - (0.02 + (seed - 2041) / 1000 if variant == "d8" else 0.0)
            for domain, base in zip(analysis.DOMAINS, (2.0, 3.0, 1.5))
        }
        return {
            "schema_version": 1, "mode": "formal", "seed": seed, "shared_depth_config": cfg["shared_depth_config"],
            "config": cfg, "provenance": copy.deepcopy(self.provenance), "environment": ENV.copy(),
            "params": params, "train_starts_sha256": hashlib.sha256(str(seed).encode()).hexdigest(),
            "train_seconds": 35.0, "eval_seconds": 3.1,
            "train_peak_allocated_bytes": 3 * 2**30, "train_peak_reserved_bytes": 4 * 2**30,
            "train_loss_curve": [
                {"step": step, "domain": analysis.DOMAINS[(step - 1) % 3], "loss": 3.0}
                for step in (1, 2, 100, 300, 600, 900)
            ],
            "bits_per_byte": means, "bits_per_byte_mean": statistics.mean(means.values()),
            "window_bpc": {name: [means[name]] * 160 for name in analysis.DOMAINS},
        }

    def write(self, seed, variant, row=None):
        path = self.output / f"s{seed}_{variant}.json"
        path.write_text(json.dumps(row if row is not None else self.record(seed, variant)), encoding="utf-8")
        return path

    def run_quiet(self, verify=False):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            status = analysis.run(self.root, verify=verify)
        return status, out.getvalue()

    def test_complete_results_and_read_only_verification(self):
        for seed in analysis.SEEDS:
            for variant in analysis.VARIANTS:
                self.write(seed, variant)
        self.assertEqual(self.run_quiet(verify=True)[0], 1)
        self.assertFalse((self.root / "results" / "lm_analysis.json").exists())
        self.assertEqual(self.run_quiet()[0], 0)
        output = self.root / "results" / "lm_analysis.json"
        result = json.loads(output.read_bytes())
        self.assertEqual(len(result["pairs"]), 10)
        macro = result["summary"]["macro_difference_bpc"]
        self.assertAlmostEqual(macro["mean"], -0.0245)
        self.assertEqual(macro["point_verdict"], "pass")
        self.assertEqual(macro["interval_verdict"], "support_threshold")
        self.assertEqual(macro["two_sided_sign_flip_p_zero"], 2 / 1024)
        self.assertEqual(self.run_quiet(verify=True)[0], 0)
        output.write_text("{}", encoding="utf-8")
        self.assertEqual(self.run_quiet(verify=True)[0], 1)
        self.assertEqual(output.read_bytes(), b"{}")

    def test_missing_pairs_never_write_results(self):
        for variant in analysis.VARIANTS:
            self.write(2041, variant)
        status, message = self.run_quiet()
        self.assertEqual(status, 2)
        self.assertIn("2/20", message)
        self.assertIn("1/10", message)
        self.assertFalse((self.root / "results" / "lm_analysis.json").exists())
        self.assertFalse((self.root / "LM_RESULTS.md").exists())

    def test_pair_hash_environment_seed_and_duplicate_checks(self):
        self.write(2041, "d8")
        other = self.record(2041, "d10")
        other["train_starts_sha256"] = "0" * 64
        d10 = self.write(2041, "d10", other)
        self.assertIn("SHA-256", self.run_quiet()[1])
        other = self.record(2041, "d10")
        other["environment"]["cpu_threads"] = 2
        self.write(2041, "d10", other)
        self.assertIn("环境不一致", self.run_quiet()[1])
        self.write(2041, "d10", self.record(2042, "d10"))
        self.assertIn("seed", self.run_quiet()[1])
        d10.unlink()
        (self.output / "duplicate.json").write_bytes(b"{}")
        self.assertIn("重复文件", self.run_quiet()[1])

    def test_wrong_config_and_bad_windows_are_rejected(self):
        row = self.record(2041, "d8")
        row["config"]["optimizer"] = "SGD"
        self.write(2041, "d8", row)
        self.assertIn("config", self.run_quiet()[1])
        row = self.record(2041, "d8")
        row["window_bpc"]["text"][0] += 1
        self.write(2041, "d8", row)
        self.assertIn("重算平均不符", self.run_quiet()[1])
        row["window_bpc"]["math"].pop()
        row["window_bpc"]["text"] = [row["bits_per_byte"]["text"]] * 160
        self.write(2041, "d8", row)
        self.assertIn("评价窗口数", self.run_quiet()[1])
        self.write(2041, "d8").write_bytes(b'{"seed":2041,"seed":2041}')
        self.assertIn("重复 JSON", self.run_quiet()[1])

    def test_frozen_data_and_manifest_are_checked(self):
        self.write(2041, "d8")
        path = self.data / "eval_text.bin"
        path.write_bytes(b"y" * path.stat().st_size)
        self.assertIn(path.name, self.run_quiet()[1])
        self.manifest.write_bytes(self.manifest.read_bytes() + b"\n")
        self.assertIn("冻结数据清单 SHA-256", self.run_quiet()[1])


class StatisticalThresholdTests(unittest.TestCase):
    def test_threshold_boundaries_and_inconclusive(self):
        for deltas, point, interval in (
            ([-0.01] * 10, "pass", "support_threshold"),
            ([-0.005] * 10, "fail", "reject_threshold"),
            ([-0.024] * 5 + [0.008] * 5, "fail", "inconclusive"),
            ([-0.028] * 5 + [0.004] * 5, "pass", "inconclusive"),
        ):
            with self.subTest(deltas=deltas):
                pairs = [
                    {"seed": seed, "difference_bpc": dict.fromkeys((*analysis.DOMAINS, "macro"), delta)}
                    for seed, delta in zip(analysis.SEEDS, deltas)
                ]
                stats = analysis.summarize_pairs(pairs)["macro_difference_bpc"]
                self.assertEqual(stats["point_verdict"], point)
                self.assertEqual(stats["interval_verdict"], interval)
        self.assertEqual(analysis.sign_flip_p([0.0] * 10), 1.0)


if __name__ == "__main__":
    unittest.main()
