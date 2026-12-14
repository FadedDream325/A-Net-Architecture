import json
import unittest

import prepare_data as data


class ScalingDataTest(unittest.TestCase):
    def test_exclusion_and_prefix(self):
        source = b"x" * 129 + b"a" * 129 + b"a" * 129 + b"b" * 129
        layers = [("first", 0, range(0, 258, 129)), ("second", 258, range(0, 258, 129))]
        eligible, audit = data.prepare_layers("text", source, layers, {b"x" * 64}, set())
        self.assertEqual(eligible, [[129], [387]])
        self.assertEqual([s["excluded_eval_overlap"] for s in audit], [1, 0])
        self.assertEqual([s["excluded_duplicate"] for s in audit], [0, 1])
        self.assertEqual(data.proportional_prefix(eligible, (1, 2)),
                         ([(0, 129), (1, 387)], {"1": [1, 0], "2": [1, 1]}))

    def test_frozen_payload_is_nested_unique_and_disjoint(self):
        observed = data.generate()
        data.publish(data.ROOT / "round4/data", observed, verify=True)
        manifest = json.loads(observed["manifest.json"])
        inputs = data.load_inputs(data.ROOT)
        corpus = data.load_old(data.ROOT / ".audit/source.zip")
        forbidden = data.forbidden_tokens(inputs)
        seen = set()
        for domain in data.DOMAINS:
            source, strata = data.sources_and_strata(domain, corpus)
            details = manifest["domains"][domain]
            largest = observed[f"m3072_{domain}.bin"]
            for m in data.SIZES:
                smaller = observed[f"m{m}_{domain}.bin"]
                self.assertEqual(len(smaller), m * data.WINDOW)
                self.assertEqual(smaller, largest[:m * data.WINDOW])
                capacities = [s["eligible"] for s in details["strata"]]
                quotas = details["quota_by_size"][str(m)]
                self.assertEqual(sum(quotas), m)
                for cap, quota in zip(capacities, quotas, strict=True):
                    self.assertLess(abs(quota - m * cap / sum(capacities)), 1)
            positions = []
            for i, segment in enumerate(details["largest_segments"]):
                start = segment["offset"]
                out = i * data.WINDOW
                window = largest[out:out + data.WINDOW]
                _, base, valid_offsets = strata[segment["stratum"]]
                self.assertIn(start - base, valid_offsets)
                self.assertEqual(segment["output_offset"], out)
                self.assertEqual(window, source[start:start + data.WINDOW])
                self.assertEqual(segment["sha256"], data.sha(window))
                self.assertNotIn(window, seen)
                self.assertTrue(forbidden.isdisjoint(data.substrings(window)))
                positions.append(start)
                seen.add(window)
            positions.sort()
            self.assertTrue(all(b - a >= data.WINDOW for a, b in zip(positions, positions[1:])))
        self.assertEqual(len(seen), 3 * max(data.SIZES))
