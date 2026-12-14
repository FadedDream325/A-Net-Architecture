import json
import tempfile
import unittest
from pathlib import Path

import prepare_data as data


class PrepareDataTests(unittest.TestCase):
    def test_extract_body_normalizes_line_endings(self):
        raw = b"title\r\nACT I\ncontents\rACT I\r\nbody\n\n*** END OF THE PROJECT GUTENBERG\n"
        self.assertEqual(data.extract_play(raw), b"ACT I\nbody\n\n")
        with self.assertRaises(ValueError):
            data.extract_play(b"ACT I\nshow\n")

    def test_training_slices_bytes_before_repeat_and_excludes_old_code_holdouts(self):
        old = {
            "shakespeare.txt": b"abcdefghij", "math.txt": b"0123456789",
            "z.py": b"z", "a.py": b"a\r\n",
            "argparse.py": b"removed", "dataclasses.py": b"removed", "functools.py": b"removed",
        }
        training = data.train_bytes(old)
        self.assertEqual({len(raw) for raw in training.values()}, {1_350_000})
        self.assertTrue(training["text"].startswith(b"abcdefghiabcdefghi"))
        self.assertTrue(training["math"].startswith(b"012345678012345678"))
        self.assertTrue(training["code"].startswith(b"a\r\n\nza\r\n\nz"))

    def test_math_excludes_old_expression_and_preserves_crlf(self):
        original, _ = data.generate_math(b"", seed=5, draws=20)
        first = original.splitlines()[0]
        lhs = first.partition(b" = ")[0]
        regenerated, audit = data.generate_math(lhs + b" = 0\r\n", seed=5, draws=20)
        self.assertTrue(regenerated.endswith(b"\r\n"))
        self.assertNotIn(lhs, {line.partition(b" = ")[0] for line in regenerated.splitlines()})
        self.assertGreaterEqual(audit["excluded_old_expressions"], 1)

    def test_interior_64_bytes_and_previous_selection_exclude_windows(self):
        first = bytes(range(data.WINDOW))
        second = b"b" * data.WINDOW
        third = b"c" * data.WINDOW
        source = first + second + third
        forbidden = [b"prefix" + first[31:31 + data.SCAN] + b"suffix"]
        matches = data.exact_old_matches([("mock", source, 1)], forbidden)
        selected = set(data.substrings(second))
        picked, segments, audit = data.sample_source("mock", source, 1, 27, matches, selected, 4)
        self.assertEqual(picked, third)
        self.assertEqual(segments[0]["offset"], 2 * data.WINDOW)
        self.assertEqual(segments[0]["eval_offset"], 4 * data.WINDOW)
        self.assertEqual(audit["rejected_old"], 1)
        self.assertEqual(audit["eligible_for_sampling"], 2)

    def test_verify_is_read_only_and_no_mismatch_can_be_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "data"
            with self.assertRaises(ValueError):
                data.publish(root, {"first.bin": b"one"}, verify=True)
            self.assertFalse(root.exists())
            data.publish(root, {"second.bin": b"two"}, verify=False)
            with self.assertRaises(ValueError):
                data.publish(root, {"first.bin": b"one", "second.bin": b"different"}, verify=False)
            self.assertEqual(list(root.iterdir()), [root / "second.bin"])
            self.assertEqual((root / "second.bin").read_bytes(), b"two")

    def test_formal_manifest_hashes_and_window_alignment(self):
        root = data.ROUND / "data"
        manifest = json.loads((root / "manifest.json").read_bytes())
        expected_names = {f"{prefix}_{domain}.bin" for prefix in ("train", "eval")
                          for domain in ("text", "code", "math")}
        self.assertEqual(set(manifest["files"]), expected_names)
        selected = set()
        for name, digest in manifest["files"].items():
            raw = (root / name).read_bytes()
            self.assertEqual(data.sha(raw), digest)
            if name.startswith("train_"):
                self.assertEqual(len(raw), 1_350_000)
                continue
            self.assertEqual(len(raw), 160 * data.WINDOW)
            domain = name.removeprefix("eval_").removesuffix(".bin")
            info = manifest["evaluation"][domain]
            sources = info["sources"]
            self.assertEqual([source["selected"] for source in sources],
                             [54, 53, 53] if domain == "code" else [160])
            self.assertEqual(len(info["segments"]), 160)
            for i, segment in enumerate(info["segments"]):
                start = i * data.WINDOW
                window = raw[start:start + data.WINDOW]
                self.assertEqual(segment["eval_offset"], start)
                self.assertEqual(segment["offset"] % data.WINDOW, 0)
                self.assertEqual(segment["sha256"], data.sha(window))
                tokens = set(data.substrings(window))
                self.assertTrue(selected.isdisjoint(tokens))
                selected.update(tokens)


if __name__ == "__main__":
    unittest.main()
