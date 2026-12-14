import json
import tempfile
import unittest
from pathlib import Path

import prepare_data as data


class PrepareDataTest(unittest.TestCase):
    def test_disjoint_segments_keep_only_within_window_substrings(self):
        width = 64
        window1 = b"a" * 100 + b"x" * 29
        window2 = b"x" * 35 + b"b" * 94
        tokens = [list(data.substrings(w, width)) for w in (window1, window2)]
        self.assertIn(b"x" * width, set(data.substrings(window1 + window2, width)))
        self.assertEqual(data.matches(tokens, {b"x" * width}, width), {
            "matching_windows": 0, "total_windows": 2,
            "matching_positions": 0, "total_positions": 132,
        })
        self.assertEqual(data.within_pool(tokens + [tokens[0]]), {
            "matching_windows": 2, "total_windows": 3, "matching_pairs": 1, "total_pairs": 3,
        })

    def test_verify_does_not_create_or_replace_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "data"
            with self.assertRaisesRegex(ValueError, "缺少"):
                data.publish(directory, {"test.bin": b"abc"}, verify=True)
            self.assertFalse(directory.exists())
            file = directory / "test.bin"
            data.publish(directory, {"test.bin": b"abc"}, verify=False)
            mtime = file.stat().st_mtime_ns
            data.publish(directory, {"test.bin": b"abc"}, verify=True)
            self.assertEqual(file.stat().st_mtime_ns, mtime)
            with self.assertRaisesRegex(ValueError, "内容不符"):
                data.publish(directory, {"test.bin": b"def"}, verify=True)
            self.assertEqual(file.read_bytes(), b"abc")

    def test_archive_replay_and_overlap_match_frozen_outputs(self):
        directory = data.ROOT / "round3/data"
        files = data.generate()
        data.publish(directory, files, verify=True)
        manifest = json.loads(files["manifest.json"])
        self.assertEqual(set(manifest["files"]), {f"eval_{d}.bin" for d in data.DOMAINS})
        self.assertEqual(manifest["domain_order"], list(data.DOMAINS))
        for domain in data.DOMAINS:
            windows = data.split_windows(files[f"eval_{domain}.bin"])
            segments = manifest["evaluation"][domain]["segments"]
            self.assertEqual(len(segments), 160)
            for i, (window, segment) in enumerate(zip(windows, segments, strict=True)):
                self.assertEqual(segment["eval_offset"], i * 129)
                self.assertLess(segment["offset"], 149_871)
                self.assertEqual(segment["sha256"], data.sha(window))
        self.assertEqual(manifest["byte_overlap"]["64"]["within_pool"]["old"]["all"], {
            "matching_windows": 87, "total_windows": 480,
            "matching_pairs": 45, "total_pairs": 114_960,
        })


if __name__ == "__main__":
    unittest.main()
