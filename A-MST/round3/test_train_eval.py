import copy
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from round3 import train_eval as r3


class ProtocolTests(unittest.TestCase):
    def test_run_order_and_smoke(self):
        runs = r3.run_order()
        self.assertEqual(len(runs), 20)
        self.assertEqual(runs[:4], [(2071, 8), (2071, 10), (2072, 10), (2072, 8)])
        self.assertEqual(runs[-2:], [(2080, 10), (2080, 8)])
        self.assertEqual(r3.run_order(True), [(2081, 8), (2081, 10)])
        for shared in r3.r2.SHARED:
            smoke = r3.r2.configuration("smoke", shared)
            formal = r3.r2.configuration("formal", shared)
            self.assertEqual(smoke["steps"], 2)
            self.assertEqual(formal["steps"], 900)
            self.assertEqual({**smoke, "steps": 900}, formal)

    def test_frozen_inputs(self):
        cfg = r3.r2.configuration("cpu-test", 8)
        sizes = r3.r2.data_sizes(cfg["chars_per_task"], cfg["seq"], cfg["windows_per_domain"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("round2", "round3"):
                data = root / name / "data"
                data.mkdir(parents=True)
                hashes = {}
                for filename, length in sizes.items():
                    if name == "round3" and filename.startswith("train_"):
                        continue
                    content = filename.encode() * length
                    content = content[:length]
                    (data / filename).write_bytes(content)
                    hashes[filename] = r3.r2.sha256(content)
                (data / "manifest.json").write_text(json.dumps({"files": hashes}), encoding="utf-8")
            with patch.object(r3, "HERE", root / "round3"):
                raw, provenance = r3.load_inputs(cfg)
                self.assertEqual(set(raw["new"]), set(sizes))
                self.assertEqual(len(raw["old"]), 3)
                self.assertEqual(provenance["data_old"]["data_files"], hashes)
                (root / "round3" / "data" / "eval_text.bin").write_bytes(b"x")
                with self.assertRaisesRegex(ValueError, "old-pool size or SHA-256 mismatch"):
                    r3.load_inputs(cfg)

    def test_failures_append(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(r3, "HERE", Path(directory)):
            path = r3.HERE / "logs" / "failures.jsonl"
            for index in range(2):
                r3.record_failure(ValueError("bad data"), ["--smoke"], {"seed": index})
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["seed"] for row in rows], [0, 1])
            self.assertEqual(rows[-1]["exception"], "ValueError")


class CPUTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.torch = torch
        torch.set_num_threads(1)
        cls.module, source = r3.r2.pinned_model(r3.r2.SOURCE)
        cfg = r3.r2.configuration("cpu-test", 8)
        sizes = r3.r2.data_sizes(cfg["chars_per_task"], cfg["seq"], cfg["windows_per_domain"])
        rng = random.Random(41)
        new = {name: rng.randbytes(length) for name, length in sizes.items()}
        old = {name: rng.randbytes(length) for name, length in sizes.items() if name.startswith("eval_")}
        cls.raw = {"old": old, "new": new}
        cls.plan, cls.expected = r3.expected_record(
            torch, cls.module, "cpu-test", 2071, 8, source, {"device": "cpu"},
        )

    def test_two_pool_run_matches_r2_and_reuses_weights(self):
        torch = self.torch
        with patch.object(r3.r2, "evaluate", wraps=r3.r2.evaluate) as evaluate:
            record, model = r3.train_and_evaluate(
                torch, self.module, self.raw, self.plan, self.expected, torch.device("cpu"),
            )
        r3.validate_record(record, self.expected)
        baseline = r3.r2.train(
            torch, self.module, self.raw["new"], self.plan, self.expected, torch.device("cpu"),
        )
        self.assertEqual(record["training_loss"], baseline["train_loss_curve"])
        self.assertEqual(record["evaluation"]["new"], baseline["window_bpc"])
        self.assertNotEqual(record["evaluation"]["old"], record["evaluation"]["new"])
        self.assertEqual([row["step"] for row in record["warmup_loss"]], [-1, 0])
        self.assertEqual(evaluate.call_count, 2)
        self.assertTrue(all(call.args[1] is model for call in evaluate.call_args_list))
        weights = record["weight_sha256"]
        self.assertEqual(weights["before_eval"], weights["after_old"])
        self.assertEqual(weights["after_old"], weights["after_new"])
        self.assertNotEqual(weights["initial"], weights["after_old"])
        self.assertEqual(r3.state_digest(model.state_dict()), weights["after_new"])

        with tempfile.TemporaryDirectory() as directory, patch.object(r3, "HERE", Path(directory)):
            checkpoint = r3.save_checkpoint(torch, record, model)
            r3.verify_checkpoint(torch, r3.HERE / checkpoint["path"], weights["after_new"])
            self.assertEqual(r3.file_digest(r3.HERE / checkpoint["path"]), checkpoint["sha256"])
            self.assertEqual(r3.save_checkpoint(torch, record, model), checkpoint)

            path = r3.HERE / "result.json"
            r3.r2.atomic_json(path, record)
            r3.read_result(torch, path, self.expected)
            with self.assertRaises(FileExistsError):
                r3.r2.atomic_json(path, record)
            for edit in (
                lambda bad: bad["training_loss"].pop(),
                lambda bad: bad["evaluation"]["old"]["math"].pop(),
                lambda bad: bad["weight_sha256"].update(after_old="0" * 64),
                lambda bad: bad["evaluation_mean_bpc"]["new"].update(macro=0),
            ):
                bad = copy.deepcopy(record)
                edit(bad)
                with self.assertRaises(ValueError):
                    r3.validate_record(bad, self.expected)

    def test_paired_sample_digest(self):
        config_a = r3.r2.configuration("formal", 8)
        config_b = r3.r2.configuration("formal", 10)
        _, digest_a = r3.r2.batch_plan(self.torch, 2071, config_a)
        _, digest_b = r3.r2.batch_plan(self.torch, 2071, config_b)
        _, next_digest = r3.r2.batch_plan(self.torch, 2072, config_b)
        self.assertEqual(digest_a, digest_b)
        self.assertNotEqual(digest_a, next_digest)


if __name__ == "__main__":
    unittest.main()
