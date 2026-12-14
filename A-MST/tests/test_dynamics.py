import unittest

from experiments import dynamics


class DynamicsTests(unittest.TestCase):
    def test_sgd_preserves_inactive_coordinate_and_fits_current_task(self):
        task_directions = dynamics.directions(0.5)
        state = (3.0, -1.0, 2.0)
        next_state = dynamics.sgd_step(state, task_directions[0], target=1.0)
        self.assertEqual(next_state[2], state[2])
        self.assertAlmostEqual(dynamics.dot(next_state, task_directions[0]), 1.0)

    def test_endpoints_change_observable_dimension(self):
        independent = dynamics.measure_overlap(0.0)
        coincident = dynamics.measure_overlap(1.0)
        self.assertEqual((independent["observed_dimension"], independent["kernel_dimension"]), (2, 1))
        self.assertEqual((coincident["observed_dimension"], coincident["kernel_dimension"]), (1, 2))
        for endpoint in (independent, coincident):
            self.assertEqual(endpoint["commutator_norm"]["measured"], 0.0)
            self.assertEqual(endpoint["alternating"][0]["forward_norm"]["measured"], 0.0)

    def test_interior_has_nonzero_order_dependent_risk(self):
        measured = dynamics.measure_overlap(0.5)
        one_pair = measured["alternating"][0]
        self.assertAlmostEqual(one_pair["forward_norm"]["measured"], 0.5)
        self.assertAlmostEqual(one_pair["risk_difference"][0]["measured"], 1 / 64)
        self.assertAlmostEqual(one_pair["risk_difference"][1]["measured"], -1 / 64)

    def test_full_protocol(self):
        result = dynamics.run_experiment()
        self.assertEqual(result["summary"]["failures"], 0)
        self.assertGreater(result["summary"]["checks"], 300)
        trajectory = result["incompatible_trajectory"]
        self.assertEqual([step["state"][0] for step in trajectory], [1.0, -1.0] * 4)
        self.assertTrue(all(step["total_risk"]["measured"] == 2.0 for step in trajectory))


if __name__ == "__main__":
    unittest.main()
