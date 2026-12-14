import json
import math
import random
from pathlib import Path


OVERLAPS = (0.0, 0.01, 0.2, 0.5, 0.8, 0.99, 0.999999, 1.0)
PAIR_COUNTS = (1, 2, 4, 8, 16)
SEED = 4063
TRIALS = 64
SWITCH_STEPS = 24
TOLERANCE = 1e-12


def dot(left, right):
    return math.fsum(a * b for a, b in zip(left, right))


def difference(left, right):
    return tuple(a - b for a, b in zip(left, right))


def scale(vector, factor):
    return tuple(factor * component for component in vector)


def unit(vector):
    return scale(vector, 1.0 / math.hypot(*vector))


def directions(overlap):
    shared = math.sqrt(overlap)
    private = math.sqrt(1.0 - overlap)
    return (shared, private, 0.0), (shared, 0.0, private)


def subspace_bases(task_directions):
    first, second = task_directions
    first = unit(first)
    remainder = difference(second, scale(first, dot(second, first)))
    if math.hypot(*remainder) == 0.0:
        return (first,), ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

    second = unit(remainder)
    a, b, c = first
    d, e, f = second
    normal = unit((b * f - c * e, c * d - a * f, a * e - b * d))
    return (first, second), (normal,)


def sgd_step(state, direction, target=0.0):
    residual = dot(state, direction) - target
    return difference(state, scale(direction, residual))


def run_schedule(state, task_directions, schedule):
    for task in schedule:
        state = sgd_step(state, task_directions[task])
    return state


def risks(state, task_directions, targets=(0.0, 0.0)):
    return tuple(
        0.5 * (dot(state, direction) - target) ** 2
        for direction, target in zip(task_directions, targets)
    )


def spectral_norm(columns):
    # The squared singular values are the eigenvalues of the Gram matrix.
    first = columns[0]
    if len(columns) == 1:
        return math.hypot(*first)

    second = columns[1]
    a, b, d = dot(first, first), dot(first, second), dot(second, second)
    largest = (a + d + math.hypot(a - d, 2.0 * b)) / 2.0
    return math.sqrt(largest)


def comparison(measured, predicted):
    error = abs(measured - predicted)
    return {
        "measured": measured,
        "predicted": predicted,
        "absolute_error": error,
        "passed": math.isfinite(error) and error <= TOLERANCE,
    }


def switch_checks(task_directions, kernel_basis):
    rng = random.Random(SEED)
    largest_drift = largest_growth = 0.0
    for _ in range(TRIALS):
        state = tuple(rng.uniform(-1.0, 1.0) for _ in range(3))
        initial = tuple(dot(state, basis) for basis in kernel_basis)
        for _ in range(SWITCH_STEPS):
            next_state = sgd_step(state, task_directions[rng.randrange(2)])
            drift = math.hypot(*(dot(next_state, basis) - component
                                 for basis, component in zip(kernel_basis, initial)))
            growth = math.hypot(*next_state) - math.hypot(*state)
            if not (math.isfinite(drift) and math.isfinite(growth)):
                return math.inf, math.inf
            largest_drift = max(largest_drift, drift)
            largest_growth = max(largest_growth, growth)
            state = next_state
    return largest_drift, largest_growth


def measure_overlap(overlap):
    task_directions = directions(overlap)
    observed, kernel = subspace_bases(task_directions)
    x0 = (1.0, 0.0, 0.0)
    pairs = []
    for count in PAIR_COUNTS:
        forward = (0, 1) * count
        reverse = (1, 0) * count
        forward_images = [run_schedule(basis, task_directions, forward) for basis in observed]
        reverse_images = [run_schedule(basis, task_directions, reverse) for basis in observed]
        predicted_norm = overlap ** (2 * count - 1) if overlap < 1.0 else 0.0
        # The images are already in V, so their ambient Gram matrix gives the restricted norm.
        if count == 1:
            commutator = spectral_norm([
                difference(a, b) for a, b in zip(forward_images, reverse_images)
            ])

        forward_risk = risks(run_schedule(x0, task_directions, forward), task_directions)
        reverse_risk = risks(run_schedule(x0, task_directions, reverse), task_directions)
        predicted_risk = 0.5 * overlap ** (4 * count - 1) * (1.0 - overlap) ** 2
        pairs.append({
            "pairs": count,
            "forward_norm": comparison(spectral_norm(forward_images), predicted_norm),
            "reverse_norm": comparison(spectral_norm(reverse_images), predicted_norm),
            "forward_risks": [comparison(a, b) for a, b in zip(forward_risk, (predicted_risk, 0.0))],
            "reverse_risks": [comparison(a, b) for a, b in zip(reverse_risk, (0.0, predicted_risk))],
            "risk_difference": [
                comparison(a, b) for a, b in
                zip(difference(forward_risk, reverse_risk), (predicted_risk, -predicted_risk))
            ],
        })

    fixed_error = max(
        math.hypot(*difference(sgd_step(basis, direction), basis))
        for basis in kernel
        for direction in task_directions
    )
    drift, growth = switch_checks(task_directions, kernel)
    return {
        "overlap": overlap,
        "observed_dimension": len(observed),
        "kernel_dimension": len(kernel),
        "alternating": pairs,
        "commutator_norm": comparison(commutator, overlap * math.sqrt(1.0 - overlap ** 2)),
        "kernel_basis_max_error": comparison(fixed_error, 0.0),
        "random_switch_max_kernel_drift": comparison(drift, 0.0),
        "random_switch_max_positive_norm_growth": comparison(growth, 0.0),
    }


def incompatible_risks():
    targets = (1.0, -1.0)
    task_directions = directions(1.0)
    state = (0.0, 0.0, 0.0)
    trajectory = []
    for task in (0, 1) * 4:
        state = sgd_step(state, task_directions[task], targets[task])
        expected = (0.0, 2.0) if task == 0 else (2.0, 0.0)
        measured = risks(state, task_directions, targets)
        trajectory.append({
            "task": task + 1,
            "state": state,
            "risks": [comparison(a, b) for a, b in zip(measured, expected)],
            "total_risk": comparison(math.fsum(measured), 2.0),
        })
    return trajectory


def comparisons(node):
    if isinstance(node, dict):
        if "passed" in node:
            yield node
        else:
            for value in node.values():
                yield from comparisons(value)
    elif isinstance(node, list):
        for value in node:
            yield from comparisons(value)


def run_experiment():
    result = {
        "absolute_tolerance": TOLERANCE,
        "random_seed": SEED,
        "switch_trials_per_overlap": TRIALS,
        "steps_per_switch_trial": SWITCH_STEPS,
        "overlap_results": [measure_overlap(overlap) for overlap in OVERLAPS],
        "incompatible_trajectory": incompatible_risks(),
    }
    checks = list(comparisons(result))
    result["summary"] = {
        "checks": len(checks),
        "failures": sum(not check["passed"] for check in checks),
        "maximum_error": max(check["absolute_error"] for check in checks),
    }
    return result


def main():
    result = run_experiment()
    output = Path(__file__).resolve().parent.parent / "results" / "dynamics.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"]))
    return int(result["summary"]["failures"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
