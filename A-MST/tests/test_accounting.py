import unittest

from experiments.accounting import build_report, causal_block, language, workflow, workflow_task_expansion


class AccountingTests(unittest.TestCase):
    def test_prototype_and_scaling_configs(self):
        report = build_report()
        self.assertEqual(report["prototype"]["active"], 2_338)
        self.assertEqual(report["prototype"]["unique"], 6_630)
        for name, anchored_count in (("small", 100_230), ("medium", 1_210_950),
                                     ("large", 4_830_342)):
            configs = report["scaling"][name]
            self.assertEqual(configs["anet"]["unique"], anchored_count)
            self.assertEqual(configs["cross"]["unique"], configs["cross_off"]["unique"])
            self.assertEqual(configs["anet"]["active"], configs["cross_off"]["active"])
            self.assertEqual(configs["anet"]["dense_linear_macs"],
                             configs["cross_off"]["dense_linear_macs"])

    def test_workflow_call_counts_and_terminal_proxy(self):
        row = workflow(6, 16, 8, [2, 1, 5], 3, 0, [0, 1], "block", cold_shared_hit=True)
        self.assertEqual((row["unique"], row["active"], row["path_references"]), (737, 540, 676))
        self.assertEqual(row["executed_registry_calls_model"], 4)
        self.assertEqual(row["theoretical_dense_linear_macs"], 624)
        self.assertEqual(row["executed_dense_linear_macs_model"], 496)
        self.assertEqual(row["upstream_cost_summary_theoretical_flops"], 1280)
        self.assertEqual(row["upstream_cost_summary_actual_flops"], 1024)

    def test_workflow_sparse_does_not_read_gate(self):
        row = workflow(6, 16, 8, [2, 1, 5], 3, 0, [0], "block")
        self.assertEqual(row["upstream_cost_summary_active"] - row["active"], 9)
        self.assertEqual(row["path_references"], row["active"])
        expansion = workflow_task_expansion(6, 16, 8, [2, 1, 5], 3, "block", "sparse")
        self.assertEqual(expansion["unique_on_any_path"], row["unique"] - 9)
        self.assertEqual(expansion["shared_across_tasks"], 112 + 136)

    def test_workflow_adapter_carries_two_matrices(self):
        row = workflow(6, 16, 8, [2, 1, 5], 3, 0, [0, 1], "adapter", rank=3)
        self.assertEqual(row["theoretical_dense_linear_macs"], 624 + 2 * 2 * 8 * 3)
        self.assertEqual(row["unique"], 737 + 3 * (9 * 3 + 4 * 8))

    def test_language_parameter_records_and_depth(self):
        self.assertEqual(causal_block(512, 2000), 3_103_184)
        rows = build_report()["language_seq128"]
        expected = {
            "shared_depth_8_4": (50_177_024, 37_501_632, 12, 12),
            "shared_depth_10_2": (43_970_656, 37_501_632, 12, 12),
            "transformer12": (37_503_168, 37_503_168, 12, 12),
            "sparse": (50_177_033, 37_501_632, 12, 6),
            "no_terminal": (50_177_024, 25_088_896, 8, 6),
            "isolated_2_10": (99_827_968, 37_501_632, 12, 12),
        }
        for key, values in expected.items():
            with self.subTest(key=key):
                row = rows[key]
                self.assertEqual(
                    tuple(row[k] for k in ("unique", "upstream_active", "executed_blocks",
                                           "serial_block_depth")), values
                )
        self.assertEqual(rows["transformer12"]["active"] - rows["shared_depth_8_4"]["active"], 512)
        self.assertEqual(rows["transformer12"]["active"],
                         rows["shared_depth_10_2_task_embedding"]["active"])
        self.assertEqual(rows["sparse"]["active"] - rows["sparse"]["upstream_active"], 2)
        self.assertEqual(rows["shared_depth_8_4"]["upstream_reference"], 75_002_496)
        self.assertEqual(rows["shared_depth_10_2"]["upstream_reference"], 75_002_496)

    def test_compute_units(self):
        sparse = language("sparse", seq=64)
        transformer = language("transformer", seq=64)
        self.assertEqual(sparse["upstream_active_flops_proxy_per_token"], 39_018_496)
        self.assertEqual(sparse["dense_matmul_macs_per_sequence"],
                         transformer["dense_matmul_macs_per_sequence"])
        self.assertEqual(sparse["dense_matmul_macs_per_sequence"]
                         - sparse["causal_triangle_matmul_macs_per_sequence"],
                         12 * 64 * 63 * 512)


if __name__ == "__main__":
    unittest.main()
