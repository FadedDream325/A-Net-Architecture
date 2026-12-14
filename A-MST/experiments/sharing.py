import itertools
import json
import math
import random
from fractions import Fraction
from pathlib import Path


DELTAS = tuple(Fraction(value, 8) for value in (0, 1, 2, 4))
SAMPLE_SIZES = (8, 32, 128)
SEED = 20261214
TRIALS = 50_000
STANDARD_ERROR_LIMIT = 6
SPLIT_ORDER = tuple(sorted(range(len(DELTAS)), key=DELTAS.__getitem__, reverse=True))


def coordinate_risks(first_mean, second_mean, true_first, true_second):
    shared_prediction = (first_mean + second_mean) / 2.0
    shared = ((shared_prediction - true_first) ** 2 + (shared_prediction - true_second) ** 2) / 2.0
    split = ((first_mean - true_first) ** 2 + (second_mean - true_second) ** 2) / 2.0
    return shared, split


def draw_risks(rng, sample_size, trials):
    sd = 1.0 / math.sqrt(sample_size)
    half_deltas = tuple(float(delta / 2) for delta in DELTAS)
    coordinate_differences = [[] for _ in DELTAS]
    total_risks = [[] for _ in range(len(DELTAS) + 1)]
    for _ in range(trials):
        coordinate_pairs = []
        for index, half_delta in enumerate(half_deltas):
            shared, split = coordinate_risks(
                rng.gauss(half_delta, sd), rng.gauss(-half_delta, sd), half_delta, -half_delta
            )
            coordinate_pairs.append((shared, split))
            coordinate_differences[index].append(split - shared)

        choices = [coordinate_pairs[index][0] for index in SPLIT_ORDER]
        total_risks[0].append(math.fsum(choices))
        for count, index in enumerate(SPLIT_ORDER, start=1):
            choices[count - 1] = coordinate_pairs[index][1]
            total_risks[count].append(math.fsum(choices))
    return coordinate_differences, total_risks


def exact_predictions(sample_size):
    variance_cost = Fraction(1, 2 * sample_size)
    squared_biases = tuple(delta ** 2 / 4 for delta in DELTAS)
    coordinate_gaps = tuple(variance_cost - bias for bias in squared_biases)
    baseline = sum(variance_cost + bias for bias in squared_biases)
    strategy_risks = [baseline]
    for index in SPLIT_ORDER:
        strategy_risks.append(strategy_risks[-1] + coordinate_gaps[index])
    return coordinate_gaps, strategy_risks


def paired_check(observations, predicted_mean, predicted_variance):
    count = len(observations)
    measured_mean = math.fsum(observations) / count
    measured_variance = math.fsum((value - measured_mean) ** 2 for value in observations) / (count - 1)
    standard_error = math.sqrt(predicted_variance / count)
    error_in_standard_errors = abs(measured_mean - float(predicted_mean)) / standard_error
    return {
        "predicted_mean_exact": str(predicted_mean),
        "predicted_mean": float(predicted_mean),
        "measured_mean": measured_mean,
        "measured_sample_variance": measured_variance,
        "predicted_variance": predicted_variance,
        "theoretical_standard_error": standard_error,
        "absolute_error_in_standard_errors": error_in_standard_errors,
        "passed": (
            math.isfinite(measured_variance)
            and error_in_standard_errors <= STANDARD_ERROR_LIMIT
        ),
    }


def evaluate_sample_size(rng, sample_size, trials):
    differences, total_risks = draw_risks(rng, sample_size, trials)
    predicted_gaps, predicted_totals = exact_predictions(sample_size)
    coordinate_variance = 1.0 / (2 * sample_size ** 2)
    coordinates = [
        {"coordinate": index, **paired_check(values, prediction, coordinate_variance)}
        for index, (values, prediction) in enumerate(zip(differences, predicted_gaps), start=1)
    ]
    strategy_comparisons = []
    for low, high in itertools.combinations(range(len(total_risks)), 2):
        gaps = [b - a for a, b in zip(total_risks[low], total_risks[high])]
        exact_gap = predicted_totals[high] - predicted_totals[low]
        best_risk = min(predicted_totals[low], predicted_totals[high])
        minimizing_pair = [p for p in (low, high) if predicted_totals[p] == best_risk]
        strategy_comparisons.append({
            "p_low": low,
            "p_high": high,
            "predicted_minimizers": minimizing_pair,
            **paired_check(gaps, exact_gap, (high - low) * coordinate_variance),
        })

    best_risk = min(predicted_totals)
    return {
        "sample_size_per_task": sample_size,
        "coordinates": coordinates,
        "strategies": [
            {
                "p": p,
                "split_coordinates": [index + 1 for index in SPLIT_ORDER[:p]],
                "unique_parameters": len(DELTAS) + p,
                "active_parameters_per_task": len(DELTAS),
                "predicted_total_risk_exact": str(prediction),
                "predicted_total_risk": float(prediction),
                "measured_total_risk": math.fsum(values) / trials,
            }
            for p, (prediction, values) in enumerate(zip(predicted_totals, total_risks))
        ],
        "strategy_comparisons_high_minus_low": strategy_comparisons,
        "predicted_minimizers": [
            p for p, risk in enumerate(predicted_totals) if risk == best_risk
        ],
    }


def run_experiment(trials=TRIALS):
    rng = random.Random(SEED)
    by_sample_size = [evaluate_sample_size(rng, n, trials) for n in SAMPLE_SIZES]
    checks = [
        check
        for result in by_sample_size
        for group in ("coordinates", "strategy_comparisons_high_minus_low")
        for check in result[group]
    ]
    return {
        "seed": SEED,
        "trials_per_sample_size": trials,
        "standard_error_limit": STANDARD_ERROR_LIMIT,
        "delta": [float(delta) for delta in DELTAS],
        "by_sample_size": by_sample_size,
        "summary": {
            "checks": len(checks),
            "failures": sum(not check["passed"] for check in checks),
            "max_absolute_error_in_standard_errors": max(
                check["absolute_error_in_standard_errors"] for check in checks
            ),
        },
    }


def main():
    result = run_experiment()
    output = Path(__file__).resolve().parent.parent / "results" / "sharing.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"]))
    return int(result["summary"]["failures"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
