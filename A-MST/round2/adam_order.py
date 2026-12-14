import copy
import importlib.util
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


ROOT = Path(__file__).resolve().parents[1]
SOURCE_SPEC = importlib.util.spec_from_file_location(
    "amst_round1_micro_sgd", ROOT / "experiments" / "micro_sgd.py"
)
r1 = importlib.util.module_from_spec(SOURCE_SPEC)
SOURCE_SPEC.loader.exec_module(r1)

SEEDS = tuple(range(2041, 2047))
STEP_SIZES = tuple(1e-4 / 2**level for level in range(7))
WARMUP_LR = 3e-4
CLIP_NORM = 1.0
WEIGHT_DECAY = 0.01
BETAS = (0.9, 0.999)
EPS = 1e-8
RELATIVE_ERROR_LIMIT = 0.02
NORM_RATIO_LIMITS = (1.95, 2.05)


def optimizer_for(model, lr):
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)


def named_moments(model, optimizer):
    return {
        name: (int(state["step"].item()), state["exp_avg"], state["exp_avg_sq"])
        for name, parameter in model.named_parameters()
        if (state := optimizer.state.get(parameter))
    }


def describe_steps(moments):
    groups = {}
    for name, state in moments.items():
        groups.setdefault(state[0], []).append(name)
    return {step: sorted(names) for step, names in sorted(groups.items())}


def backward(model, optimizer, task, sequences, clip):
    optimizer.zero_grad(set_to_none=True)
    tokens = sequences[task]
    logits = model(tokens[:, :-1], task)
    F.cross_entropy(logits.reshape(-1, r1.MODEL_CONFIG["vocab"]), tokens[:, 1:].reshape(-1)).backward()
    if clip is None:
        return None
    return torch.nn.utils.clip_grad_norm_(model.parameters(), clip).item()


def frozen_gradients(model, optimizer, sequences):
    gradients, norms = {}, {}
    for task in range(r1.MODEL_CONFIG["tasks"]):
        norms[task] = backward(model, optimizer, task, sequences, CLIP_NORM)
        gradients[task] = {
            name: parameter.grad.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        }
    optimizer.zero_grad(set_to_none=True)
    return gradients, norms


@torch.no_grad()
def frozen_displacement(initial, moments, gradients, schedule, lr):
    """用固定梯度和真实活跃时序求完整位移及一阶系数。"""
    moments = moments.copy()
    displacement = {name: torch.zeros_like(value) for name, value in initial.items()}
    coefficient = {name: torch.zeros_like(value) for name, value in initial.items()}
    trace = []
    beta1, beta2 = BETAS
    for task in schedule:
        active = gradients[task]
        for name, grad in active.items():
            step, first, second = moments.get(name, (0, 0.0, 0.0))
            step += 1
            first = beta1 * first + (1 - beta1) * grad
            second = beta2 * second + (1 - beta2) * grad.square()
            moments[name] = (step, first, second)
            direction = (first / (1 - beta1**step)) / ((second / (1 - beta2**step)).sqrt() + EPS)
            rate_at_origin = -direction - WEIGHT_DECAY * initial[name]
            delta = lr * (rate_at_origin - WEIGHT_DECAY * displacement[name])
            displacement[name] += delta
            coefficient[name] += rate_at_origin
        trace.append({
            "active": list(active),
            "step_after": describe_steps(moments),
        })
    return displacement, coefficient, trace


def actual_endpoint(model, optimizer_state, sequences, schedule, lr):
    model = copy.deepcopy(model)
    optimizer = optimizer_for(model, lr)
    optimizer.load_state_dict(copy.deepcopy(optimizer_state))
    optimizer.param_groups[0]["lr"] = lr
    trace, norms = [], []
    for task in schedule:
        norms.append(backward(model, optimizer, task, sequences, CLIP_NORM))
        active = [name for name, parameter in model.named_parameters() if parameter.grad is not None]
        optimizer.step()
        trace.append({"active": active, "step_after": describe_steps(named_moments(model, optimizer))})
    endpoint = {name: parameter.detach() for name, parameter in model.named_parameters()}
    return endpoint, trace, norms


def flat_difference(left, right):
    return torch.cat([(left[name] - right[name]).reshape(-1) for name in left])


def comparison(actual, predicted, actual_norm):
    residual = torch.linalg.vector_norm(actual - predicted).item()
    expected_norm = torch.linalg.vector_norm(predicted).item()
    return {
        "predicted_difference_norm": expected_norm,
        "residual_norm": residual,
        "relative_error": r1.finite_ratio(residual, expected_norm),
        "cosine": (
            torch.dot(actual, predicted).item() / (actual_norm * expected_norm)
            if actual_norm > 0 and expected_norm > 0 else None
        ),
    }


def evaluate_pair(model, optimizer, sequences, tasks, gradients):
    initial = {name: parameter.detach() for name, parameter in model.named_parameters()}
    moments = named_moments(model, optimizer)
    optimizer_state = optimizer.state_dict()
    forward, reverse = tasks, tasks[::-1]
    outcomes, traces = [], []
    for lr in STEP_SIZES:
        ij, ij_trace, ij_norms = actual_endpoint(model, optimizer_state, sequences, forward, lr)
        ji, ji_trace, ji_norms = actual_endpoint(model, optimizer_state, sequences, reverse, lr)
        p_ij, c_ij, t_ij = frozen_displacement(initial, moments, gradients, forward, lr)
        p_ji, c_ji, t_ji = frozen_displacement(initial, moments, gradients, reverse, lr)
        actual = flat_difference(ij, ji)
        actual_norm = torch.linalg.vector_norm(actual).item()
        ratio = r1.finite_ratio(outcomes[-1]["measured_difference_norm"], actual_norm) if outcomes else None
        traces.append({"ij": ij_trace, "ji": ji_trace, "frozen_ij": t_ij, "frozen_ji": t_ji})
        outcomes.append({
            "step_size": lr,
            "measured_difference_norm": actual_norm,
            "measured_norm_ratio_from_previous": ratio,
            "first_order": comparison(actual, lr * flat_difference(c_ij, c_ji), actual_norm),
            "frozen": comparison(actual, flat_difference(p_ij, p_ji), actual_norm),
            "actual_grad_norms_before_clip": {"ij": ij_norms, "ji": ji_norms},
            "trace_matches": ij_trace == t_ij and ji_trace == t_ji,
        })
    final = outcomes[-1]
    comparisons_present = all(
        outcome[key][metric] is not None
        for outcome in outcomes
        for key in ("first_order", "frozen")
        for metric in ("relative_error", "cosine")
    ) and all(outcome["measured_norm_ratio_from_previous"] is not None for outcome in outcomes[1:])
    ratio = final["measured_norm_ratio_from_previous"]
    return {
        "tasks": tasks,
        "same_tail": r1.MODEL_CONFIG["workflow_map"][tasks[0]] == r1.MODEL_CONFIG["workflow_map"][tasks[1]],
        "first_order_coefficient_norm": final["first_order"]["predicted_difference_norm"] / STEP_SIZES[-1],
        "traces": traces[:1] if all(trace == traces[0] for trace in traces) else traces,
        "step_results": outcomes,
        "passed": (
            comparisons_present
            and all(outcome["trace_matches"] for outcome in outcomes)
            and NORM_RATIO_LIMITS[0] <= ratio <= NORM_RATIO_LIMITS[1]
            and max(final[key]["relative_error"] for key in ("first_order", "frozen"))
            <= RELATIVE_ERROR_LIMIT
        ),
    }


def evaluate_seed(model_class, seed):
    torch.manual_seed(seed)
    model = model_class(**r1.MODEL_CONFIG)
    optimizer = optimizer_for(model, WARMUP_LR)
    generator = torch.Generator(device="cpu").manual_seed(seed + 10000)
    sequences = tuple(
        torch.randint(r1.MODEL_CONFIG["vocab"], (2, 6), generator=generator)
        for _ in range(r1.MODEL_CONFIG["tasks"])
    )
    states = {}
    for start in ("empty", "text_warmup"):
        if start == "text_warmup":
            for _ in range(2):
                backward(model, optimizer, 0, sequences, clip=None)
                optimizer.step()
        gradients, norms = frozen_gradients(model, optimizer, sequences)
        states[start] = {
            "start_step_groups": describe_steps(named_moments(model, optimizer)),
            "initial_grad_norms_before_clip": norms,
            "pairs": [
                evaluate_pair(model, optimizer, sequences, pair, gradients)
                for pair in r1.TASK_PAIRS
            ],
        }
    return {"seed": seed, "sequences": [tokens.tolist() for tokens in sequences], "states": states}


def main():
    if torch.__version__.split("+")[0] != "2.9.1":
        raise RuntimeError(f"Expected PyTorch 2.9.1, got {torch.__version__}.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    model_class = r1.load_model_class()
    with sdpa_kernel(SDPBackend.MATH):
        results = [evaluate_seed(model_class, seed) for seed in SEEDS]
    checks = [pair for row in results for state in row["states"].values() for pair in state["pairs"]]
    summary = {"checks": len(checks), "failures": sum(not pair["passed"] for pair in checks)}
    output = ROOT / "round2" / "results" / "adam_order.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps({
        "commit": r1.COMMIT,
        "source_file": r1.MEMBER,
        "model_sha256": r1.SHA256,
        "torch_version": torch.__version__,
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "dtype": str(torch.get_default_dtype()),
        "sdpa_backend": "math",
        "model_config": r1.MODEL_CONFIG,
        "weight_decay": WEIGHT_DECAY,
        "betas": BETAS,
        "eps": EPS,
        "norm_clip": CLIP_NORM,
        "warmup_lr": WARMUP_LR,
        "warmup_updates": 2,
        "small_step_relative_error_limit": RELATIVE_ERROR_LIMIT,
        "observed_norm_ratio_limits": NORM_RATIO_LIMITS,
        "results": results,
        "summary": summary,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary))
    return int(summary["failures"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
