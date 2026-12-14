import unittest

import torch

from round2.adam_order import BETAS, EPS, WEIGHT_DECAY, frozen_displacement, optimizer_for


class AdamOrderTests(unittest.TestCase):
    def test_opposite_constant_gradients_against_analytical_and_torch(self):
        model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
        parameter = model.weight
        initial = {"weight": torch.zeros_like(parameter)}
        unit = torch.ones_like(parameter)
        gradients = {0: {"weight": unit}, 1: {"weight": -unit}}
        beta1 = BETAS[0]
        first_order = -4 * beta1 / ((1 + beta1) * (1 + EPS))
        for lr in (0.1, 1e-4, 1e-6):
            with self.subTest(lr=lr):
                endpoints, predictions, coefficients = [], [], []
                for schedule in ((0, 1), (1, 0)):
                    with torch.no_grad():
                        parameter.zero_()
                    optimizer = optimizer_for(model, lr)
                    for task in schedule:
                        optimizer.zero_grad(set_to_none=True)
                        (parameter * (1 if task == 0 else -1)).sum().backward()
                        optimizer.step()
                    endpoints.append(parameter.item())
                    displacement, coefficient, trace = frozen_displacement(
                        initial, {}, gradients, schedule, lr
                    )
                    predictions.append(displacement["weight"].item())
                    coefficients.append(coefficient["weight"].item())
                    self.assertEqual(trace[-1]["step_after"], {2: ["weight"]})
                expected = lr * first_order + 2 * WEIGHT_DECAY * lr**2 / (1 + EPS)
                self.assertAlmostEqual(endpoints[0] - endpoints[1], expected, delta=1e-14)
                self.assertAlmostEqual(predictions[0] - predictions[1], expected, delta=1e-14)
                self.assertAlmostEqual(coefficients[0] - coefficients[1], first_order, delta=1e-14)

    def test_skip_none_while_explicit_zero_advances_warm_state(self):
        model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
        parameter = model.weight
        lr = 0.01
        optimizer = optimizer_for(model, lr)
        parameter.sum().backward()
        optimizer.step()
        origin = parameter.detach().clone()
        state = optimizer.state[parameter]
        moments = {"weight": (1, state["exp_avg"], state["exp_avg_sq"])}
        gradients = {0: {}, 1: {"weight": torch.zeros_like(parameter)}}
        prediction, _, trace = frozen_displacement(
            {"weight": origin}, moments, gradients, (0, 1), lr
        )
        optimizer.zero_grad(set_to_none=True)
        optimizer.step()
        self.assertTrue(torch.equal(parameter, origin))
        self.assertEqual(state["step"].item(), 1)
        self.assertEqual(trace[0], {"active": [], "step_after": {1: ["weight"]}})
        (0 * parameter.sum()).backward()
        optimizer.step()
        self.assertEqual(state["step"].item(), 2)
        self.assertEqual(trace[1], {"active": ["weight"], "step_after": {2: ["weight"]}})
        self.assertNotEqual(parameter.item(), origin.item())
        torch.testing.assert_close(parameter - origin, prediction["weight"], atol=1e-14, rtol=0)


if __name__ == "__main__":
    unittest.main()
