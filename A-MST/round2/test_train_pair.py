"""Protocol and artifact checks. PyTorch checks are skipped if unavailable."""

import copy
import importlib.util
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

try:
    from . import train_pair as runner
except ImportError:
    import train_pair as runner


class ProtocolTests(unittest.TestCase):
    def test_balanced_launch_order_and_schedule(self):
        order = runner.run_order()
        self.assertEqual(len(order), 20)
        self.assertEqual(len(set(order)), 20)
        self.assertEqual(order[:4], [(2041, 8), (2041, 10), (2042, 10), (2042, 8)])
        self.assertEqual(order[-2:], [(2050, 10), (2050, 8)])
        config = runner.configuration("formal", 10)
        self.assertEqual((config["steps"], config["batch"], config["seq"]), (900, 16, 128))
        self.assertEqual(config["shared_depth_config"]["private_blocks"], 2)
        self.assertEqual(runner.checkpoints(config["steps"]), [1, 2, 100, 300, 600, 900])

    def test_frozen_data_verifies_raw_manifest_and_rejects_changes(self):
        sizes = runner.data_sizes(17, 3, 2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = {name: bytes([index]) * size for index, (name, size) in enumerate(sizes.items())}
            hashes = {name: runner.sha256(content) for name, content in files.items()}
            for name, content in files.items():
                (root / name).write_bytes(content)
            manifest = json.dumps({"files": hashes}, indent=2).encode()
            (root / "manifest.json").write_bytes(manifest)
            raw, info = runner.load_data(root, sizes)
            self.assertEqual(raw, files)
            self.assertEqual(info, {"data_files": hashes, "data_manifest_sha256": runner.sha256(manifest)})
            (root / "eval_code.bin").write_bytes(b"x" * sizes["eval_code.bin"])
            with self.assertRaisesRegex(ValueError, "eval_code.bin"):
                runner.load_data(root, sizes)
            (root / "manifest.json").write_bytes(b'{"files":{},"files":{}}')
            with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                runner.load_data(root, sizes)

    def test_results_are_create_only_and_reject_corruption(self):
        expected = {
            "seed": 2061, "mode": "cpu-test", "config": runner.configuration("cpu-test", 8),
            "provenance": {"trainer_sha256": "f" * 64},
        }
        result = {
            **expected,
            "train_seconds": 0.1,
            "eval_seconds": 0.1,
            "train_peak_allocated_bytes": 0,
            "train_peak_reserved_bytes": 0,
            "train_loss_curve": [
                {"step": 1, "domain": "text", "loss": 3.0},
                {"step": 2, "domain": "code", "loss": 4.0},
            ],
            "bits_per_byte": dict(zip(runner.DOMAINS, [3.0, 4.0, 5.0])),
            "bits_per_byte_mean": 4.0,
            "window_bpc": dict(zip(runner.DOMAINS, [[3.0] * 4, [4.0] * 4, [5.0] * 4])),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            runner.atomic_json(path, result)
            runner.read_result(path, expected)
            changed = {**result, "bits_per_byte_mean": 8}
            with self.assertRaises(FileExistsError):
                runner.atomic_json(path, changed)
            self.assertEqual(runner.read_json(path.read_bytes()), result)
            self.assertEqual(list(path.parent.iterdir()), [path])
            mismatches = [
                {**result, "seed": 2062},
                {**result, "provenance": {"trainer_sha256": "a" * 64}},
                {**result, "train_seconds": math.inf},
                {**result, "unknown": 0},
                {**result, "bits_per_byte_mean": 5},
                {**result, "window_bpc": dict.fromkeys(runner.DOMAINS, [3.0] * 4)},
            ]
            for mismatch in mismatches:
                with self.subTest(mismatch=mismatch):
                    with self.assertRaises(ValueError):
                        runner.validate_record(mismatch, expected)
            corrupted = copy.deepcopy(result)
            corrupted["train_loss_curve"][0]["step"] = True
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                runner.validate_record(corrupted, expected)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
class TorchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.torch = torch
        torch.set_num_threads(1)
        cls.module, cls.source = runner.pinned_model(runner.SOURCE)

    def test_paired_starts_match_the_upstream_calls(self):
        torch = self.torch
        config = runner.configuration("formal", 8)
        plan, digest = runner.batch_plan(torch, 2041, config)
        twin, twin_digest = runner.batch_plan(torch, 2041, runner.configuration("formal", 10))
        _, other_digest = runner.batch_plan(torch, 2042, config)
        self.assertEqual(digest, twin_digest)
        self.assertNotEqual(digest, other_digest)
        generator = torch.Generator().manual_seed(2041)
        self.assertEqual(len(plan), 902)
        for starts, twin_starts in zip(plan, twin):
            expected = torch.randint(0, 1_350_000 - 128 - 1, (16,), generator=generator)
            self.assertTrue(torch.equal(starts, expected))
            self.assertTrue(torch.equal(twin_starts, expected))
        self.assertEqual(digest, runner.sha256(b"".join(struct.pack("<16Q", *s.tolist()) for s in plan)))

    def test_model_parameter_counts_and_cpu_full_path(self):
        counts = {}
        for shared in runner.SHARED:
            _, record = runner.expected_record(self.torch, self.module, "formal", 2041, shared, {}, {})
            params = record["params"]
            self.assertEqual(params["active_parameters_one_forward"], 37_501_632)
            counts[shared] = params["unique_trainable"]
        self.assertEqual(counts, {8: 50_177_024, 10: 43_970_656})
        runner.cpu_test(self.torch, self.module, self.source)

    def test_train_windows_use_shifted_byte_targets(self):
        torch = self.torch
        x, y = runner.gather_train_batch(
            torch, torch.arange(16, dtype=torch.uint8), torch.tensor([3, 8]), 3,
            torch.arange(4), torch.device("cpu"),
        )
        self.assertEqual(x.tolist(), [[3, 4, 5], [8, 9, 10]])
        self.assertEqual(y.tolist(), [[4, 5, 6], [9, 10, 11]])


if __name__ == "__main__":
    unittest.main()
