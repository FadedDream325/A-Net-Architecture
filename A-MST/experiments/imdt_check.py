"""独立复算原 IMDT 三票、HRL-01 与 HRL-02 H1 基准。"""

import json
from cmath import sqrt as complex_sqrt
from fractions import Fraction
from math import sqrt
from pathlib import Path


def majority_mean(mean):
    probability = (1 + mean) / 2
    return 2 * (probability**3 + 3 * probability**2 * (1 - probability)) - 1


def majority_step(alpha, bias):
    return (1 - alpha) * bias * (3 - bias**2) / 2


def majority_results():
    critical = Fraction(1, 3)
    checkpoints = (1, 10, 100, 1000, 10000)
    results = {}
    for alpha in (Fraction(1, 4), critical, Fraction(1, 2)):
        bias = 0.8
        samples = {}
        for step in range(1, checkpoints[-1] + 1):
            bias = majority_step(float(alpha), bias)
            if step in checkpoints:
                samples[str(step)] = bias
        results[str(alpha)] = {
            "origin_multiplier": float(3 * (1 - alpha) / 2),
            "positive_initial_bias_limit": sqrt(float(max(0, (1 - 3 * alpha) / (1 - alpha)))),
            "task_contrast_after_first_step_c_0_6": float(alpha * Fraction(3, 5)),
            "bias_at_step": samples,
        }
    return {
        "critical_alpha": str(critical),
        "initial_bias": 0.8,
        "critical_sqrt_t_times_bias_at_10000": sqrt(checkpoints[-1]) * results[str(critical)]["bias_at_step"]["10000"],
        "critical_sqrt_t_times_bias_limit": sqrt(3 / 2),
        "by_alpha": results,
    }


def matmul(left, right):
    return tuple(tuple(sum(x * y for x, y in zip(row, column)) for column in zip(*right)) for row in left)


def product(modes, word):
    matrix = ((1, 0), (0, 1))
    for mode in word:
        matrix = matmul(modes[mode], matrix)
    return matrix


def period_statistics(modes, word):
    (a, b), (c, d) = product(modes, word)
    trace = a + d
    determinant = a * d - b * c
    root_term = complex_sqrt(trace**2 - 4 * determinant)
    radius = max(abs((trace + root_term) / 2), abs((trace - root_term) / 2))
    return {
        "trace_exact": str(trace),
        "det_exact": str(determinant),
        "det_identity_minus_product_exact": str(1 - trace + determinant),
        "spectral_radius": radius,
        "per_step_growth": radius ** (1 / len(word)),
    }


def hrl_results():
    a, h = Fraction(3, 2), Fraction(7, 8)
    q = Fraction(3, 5)
    homogeneous = {"A": ((q * a, q * h), (0, q * a)), "B": ((q * a, 0), (q * h, q * a))}
    qa1, qa2, qb1, qb2 = (Fraction(n, 100) for n in (63, 58, 36, 41))
    h1 = {"A": ((qa1 * a, qa1 * h), (0, qa2 * a)), "B": ((qb1 * a, 0), (qb2 * h, qb2 * a))}
    return {
        "hrl_01_common_correction": {word: period_statistics(homogeneous, word) for word in ("A", "B", "AB")},
        "hrl_02_h1": {word: period_statistics(h1, word) for word in ("A", "B", "AB", "BA", "AAB", "ABA", "BAA")},
    }


def main():
    result = {"imdt_three_vote": majority_results(), **hrl_results()}
    path = Path(__file__).resolve().parents[1] / "results" / "imdt.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
