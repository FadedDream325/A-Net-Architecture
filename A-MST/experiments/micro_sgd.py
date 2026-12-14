import hashlib
import json
import math
import types
import zipfile
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / ".audit" / "source.zip"
COMMIT = "98433df7c86d8c70b2421fd9debefd87615ca590"
MEMBER = f"A-Net-Architecture-{COMMIT}/experiments/anet_v2/lang50m/model.py"
SHA256 = "196C9957A9347E6D2F53E2F5EE9A2E29E036B2F699BAD96699CB80A06BAB4007"
MODEL_CONFIG = {
    "vocab": 13,
    "d": 8,
    "heads": 2,
    "ffn": 16,
    "shared_blocks": 1,
    "workflows": 2,
    "own_blocks": 2,
    "tasks": 3,
    "workflow_map": (0, 1, 0),
    "task_embedding": False,
}
SEEDS = tuple(range(2031, 2037))
TASK_PAIRS = ((0, 1), (0, 2))
STEP_SIZES = (0.001, 0.0005)
RELATIVE_ERROR_LIMIT = 0.02
NORM_RATIO_LIMITS = (3.9, 4.1)


def load_model_class():
    with zipfile.ZipFile(SOURCE) as archive:
        if archive.comment != COMMIT.encode("ascii"):
            raise ValueError("Source archive comment does not match the pinned commit.")
        content = archive.read(MEMBER)
    if hashlib.sha256(content).hexdigest().upper() != SHA256:
        raise ValueError("model.py SHA-256 does not match the pinned source.")
    source_module = types.ModuleType("pinned_anet_lang50m_model")
    source_module.__file__ = f"{SOURCE}!/{MEMBER}"
    exec(compile(content, source_module.__file__, "exec"), vars(source_module))
    return source_module.SharedDepthANetLM


def loss(model, names, parameters, task, sequences):
    tokens = sequences[task]
    logits = torch.func.functional_call(model, dict(zip(names, parameters)), (tokens[:, :-1], task))
    return F.cross_entropy(logits.reshape(-1, MODEL_CONFIG["vocab"]), tokens[:, 1:].reshape(-1))


def hessian_vector_product(gradient, direction, parameters):
    contraction = sum(
        torch.sum(component * vector.detach())
        for component, vector in zip(gradient, direction)
        if component is not None and vector is not None
    )
    return torch.autograd.grad(contraction, parameters, retain_graph=True, allow_unused=True)


def subtract_padded(left, right, parameters):
    return tuple(
        (first if first is not None else torch.zeros_like(parameter))
        - (second if second is not None else torch.zeros_like(parameter))
        for first, second, parameter in zip(left, right, parameters)
    )


def sgd_endpoint(model, names, initial, schedule, sequences, step_size):
    parameters = initial
    for task in schedule:
        gradient = torch.autograd.grad(loss(model, names, parameters, task, sequences),
                                       parameters, allow_unused=True)
        parameters = tuple(
            (parameter if component is None else parameter - step_size * component)
            .detach().requires_grad_()
            for parameter, component in zip(parameters, gradient)
        )
    return tuple(parameter.detach() for parameter in parameters)


def finite_norm(vector):
    value = torch.linalg.vector_norm(torch.cat([part.reshape(-1) for part in vector])).item()
    return value if math.isfinite(value) else None


def finite_ratio(numerator, denominator):
    if numerator is None or denominator is None or denominator <= 0:
        return None
    ratio = numerator / denominator
    return ratio if math.isfinite(ratio) else None


def evaluate_pair(model, names, initial, gradients, tasks, sequences):
    first, second = tasks
    second_hessian_times_first_gradient = hessian_vector_product(
        gradients[second], gradients[first], initial
    )
    first_hessian_times_second_gradient = hessian_vector_product(
        gradients[first], gradients[second], initial
    )
    coefficient = subtract_padded(
        second_hessian_times_first_gradient, first_hessian_times_second_gradient, initial
    )
    outcomes = []
    for step_size in STEP_SIZES:
        forward = sgd_endpoint(model, names, initial, tasks, sequences, step_size)
        reverse = sgd_endpoint(model, names, initial, (second, first), sequences, step_size)
        measured = tuple(left - right for left, right in zip(forward, reverse))
        predicted = tuple(step_size ** 2 * part for part in coefficient)
        residual = tuple(a - b for a, b in zip(measured, predicted))
        predicted_norm = finite_norm(predicted)
        measured_norm = finite_norm(measured)
        residual_norm = finite_norm(residual)
        outcomes.append({
            "step_size": step_size,
            "predicted_difference_norm": predicted_norm,
            "measured_difference_norm": measured_norm,
            "residual_norm": residual_norm,
            "relative_error": finite_ratio(residual_norm, predicted_norm),
        })

    larger_step, smaller_step = outcomes
    norm_ratio = finite_ratio(
        larger_step["measured_difference_norm"], smaller_step["measured_difference_norm"]
    )
    small_step_error = smaller_step["relative_error"]
    return {
        "tasks": tasks,
        "predicted_second_order_coefficient_norm": finite_norm(coefficient),
        "step_results": outcomes,
        "observed_norm_ratio": norm_ratio,
        "predicted_norm_ratio": (STEP_SIZES[0] / STEP_SIZES[1]) ** 2,
        "passed": (
            all(outcome["relative_error"] is not None for outcome in outcomes)
            and small_step_error <= RELATIVE_ERROR_LIMIT
            and norm_ratio is not None
            and NORM_RATIO_LIMITS[0] <= norm_ratio <= NORM_RATIO_LIMITS[1]
        ),
    }


def evaluate_seed(model_class, seed):
    torch.manual_seed(seed)
    model = model_class(**MODEL_CONFIG)
    names, initial = zip(*model.named_parameters())
    generator = torch.Generator(device="cpu").manual_seed(seed + 10000)
    sequences = tuple(
        torch.randint(MODEL_CONFIG["vocab"], (2, 6), generator=generator)
        for _ in range(MODEL_CONFIG["tasks"])
    )
    gradients = tuple(
        torch.autograd.grad(loss(model, names, initial, task, sequences), initial,
                            create_graph=True, allow_unused=True)
        for task in range(MODEL_CONFIG["tasks"])
    )
    return {
        "seed": seed,
        "sequences": [tokens.tolist() for tokens in sequences],
        "pairs": [
            evaluate_pair(model, names, initial, gradients, tasks, sequences)
            for tasks in TASK_PAIRS
        ],
    }


def main():
    model_class = load_model_class()
    if torch.__version__.split("+")[0] != "2.9.1":
        raise RuntimeError(f"Expected PyTorch 2.9.1, got {torch.__version__}.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    with sdpa_kernel(SDPBackend.MATH):
        results = [evaluate_seed(model_class, seed) for seed in SEEDS]
    checks = [pair for row in results for pair in row["pairs"]]
    summary = {
        "checks": len(checks),
        "failures": sum(not pair["passed"] for pair in checks),
    }
    output = ROOT / "results" / "micro_sgd.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps({
        "commit": COMMIT,
        "source_file": MEMBER,
        "model_sha256": SHA256,
        "torch_version": torch.__version__,
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "dtype": str(torch.get_default_dtype()),
        "sdpa_backend": "math",
        "model_config": MODEL_CONFIG,
        "small_step_relative_error_limit": RELATIVE_ERROR_LIMIT,
        "observed_norm_ratio_limits": NORM_RATIO_LIMITS,
        "results": results,
        "summary": summary,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary))
    return int(summary["failures"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
