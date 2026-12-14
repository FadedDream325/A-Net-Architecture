"""独立复算部分重叠样本的选择风险与 AdamW 状态反例。"""

import argparse
import json
import math
from pathlib import Path
import tempfile
import os

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr


OUTPUT = Path(__file__).resolve().parent / "results" / "interface_check.json"
M = N = 64
P = 2
DELTAS = (0.0, 1 / 8, 1 / 4, 1 / 2)
OVERLAPS = (0, 16, 32, 48, 64)
TRIALS = 200_000
BATCH = 8192
FIRST_SEED = 2026121415


def phi(z):
    return math.exp(-z * z / 2) / math.sqrt(2 * math.pi)


def selection_weight(x, other_deltas, sigma, quota):
    counts = np.array([1.0])
    for delta in other_deltas:
        outside = ndtr((-x - delta) / sigma) + ndtr((delta - x) / sigma)
        counts = np.convolve(counts, [1 - outside, outside])
    return float(counts[:quota].sum())


def risk(deltas, quota, m, n, moment):
    sigma = math.sqrt(2 / m)
    cutoff = math.sqrt(2 / m + 2 / n)
    baseline = len(deltas) / (2 * n) + math.fsum(d**2 for d in deltas) / 4
    corrections = []
    errors = []
    for j, delta in enumerate(deltas):
        others = deltas[:j] + deltas[j + 1:]

        def integrand(z):
            centered = sigma * z
            y = delta + centered
            return selection_weight(abs(y), others, sigma, quota) * (moment(centered) - delta**2) * phi(z) / 4

        for low, high in ((-math.inf, (-cutoff - delta) / sigma), ((cutoff - delta) / sigma, math.inf)):
            correction, error = quad(integrand, low, high, epsabs=1e-13, epsrel=1e-11)
            corrections.append(correction)
            errors.append(error)
    return baseline + math.fsum(corrections), math.fsum(errors)


def theory(deltas, quota, m, n, r):
    rho = r / math.sqrt(m * n)
    return risk(deltas, quota, m, n, lambda centered: (2 / n) * (1 - rho**2) + (r / n)**2 * centered**2)


def simulate(r, seed):
    rng = np.random.default_rng(seed)
    delta = np.array(DELTAS)
    true_means = np.vstack((delta / 2, -delta / 2))
    cutoff = math.sqrt(2 / M + 2 / N)
    totals, squares = [], []
    for start in range(0, TRIALS, BATCH):
        size = (min(BATCH, TRIALS - start), 2, len(delta))
        # 单位高斯观测之和的精确抽样。两任务和三组观测的噪声分别独立。
        common = math.sqrt(r) * rng.standard_normal(size)
        choose_only = math.sqrt(M - r) * rng.standard_normal(size)
        fit_only = math.sqrt(N - r) * rng.standard_normal(size)
        choose = true_means + (common + choose_only) / M
        fit = true_means + (common + fit_only) / N
        magnitudes = abs(choose[:, 0] - choose[:, 1])
        top = np.argsort(-magnitudes, axis=1)[:, :P]
        selected = np.zeros(magnitudes.shape, dtype=bool)
        np.put_along_axis(selected, top, True, axis=1)
        selected &= magnitudes > cutoff
        shared = fit.mean(axis=1)[:, None, :]
        estimated = np.where(selected[:, None, :], fit, shared)
        per_trial = ((estimated - true_means)**2).sum(axis=2).mean(axis=1)
        totals.append(float(per_trial.sum()))
        squares.append(float(np.square(per_trial).sum()))
    total = math.fsum(totals)
    mean = total / TRIALS
    variance = (math.fsum(squares) - total * mean) / (TRIALS - 1)
    return mean, math.sqrt(variance / TRIALS)


def s3_check():
    a = math.sqrt(2)
    q = 2 * ndtr(-a)
    shared_baseline = 1 / (2 * N)
    zero_overlap, _ = theory((0.0,), 1, M, N, 0)
    all_overlap, _ = theory((0.0,), 1, M, N, N)
    excess_expected = [float(q / (2 * N)), float((q + 2 * a * phi(a)) / (2 * N))]
    excess_integral = [zero_overlap - shared_baseline, all_overlap - shared_baseline]
    if not all(math.isclose(x, y, abs_tol=1e-12) for x, y in zip(excess_expected, excess_integral)):
        raise ValueError("单坐标积分与 S3 闭式端点不符")
    return {"overlaps": [0, N], "excess_risk_closed_form": excess_expected,
            "excess_risk_integrated": excess_integral, "passed": True}


def sign_check():
    cutoff = math.sqrt(2 / M + 2 / N)
    result = []
    for delta in (0.0, cutoff + math.sqrt(2 / M)):
        independent, _ = theory((delta,), 1, M, N, 0)
        same, _ = theory((delta,), 1, M, N, N)
        result.append({"delta": delta, "risk_r0": independent, "risk_r64": same,
                       "risk_r64_minus_r0": same - independent})
    if not result[0]["risk_r64_minus_r0"] > 0 > result[1]["risk_r64_minus_r0"]:
        raise ValueError("部分重叠的单坐标符号反例不成立")
    return result


def adamw_check():
    beta1, beta2, eps = .9, .999, 1e-8
    theta, gradient = 0.0, 0.0
    k = 1
    second = 1 - beta2
    next_second = beta2 * second + (1 - beta2) * gradient**2
    branches = []
    for sign in (1, -1):
        first = sign * (1 - beta1)
        next_first = beta1 * first + (1 - beta1) * gradient
        direction = next_first / (1 - beta1**(k + 1))
        denominator = math.sqrt(next_second / (1 - beta2**(k + 1))) + eps
        # θ=0 时解耦权重衰减方向为零，故按单位学习率报告带符号更新。
        branches.append({"old_first_moment": first, "next_first_moment": next_first,
                         "next_second_moment": next_second, "step_k": k + 1,
                         "unit_learning_rate_update": -direction / denominator})
    x, y = [branch["unit_learning_rate_update"] for branch in branches]
    lower_bound = abs(x - y) / 2
    if not (x < 0 < y and math.isclose(x, -y) and math.isclose(lower_bound, abs(x))):
        raise ValueError("AdamW 两分支方向或极小极大界不符")
    return {
        "theta": theta, "explicit_next_gradient": gradient, "old_step_k": k,
        "old_second_moment": second, "beta1": beta1, "beta2": beta2, "epsilon": eps,
        "branches": branches, "any_single_merged_direction_max_error_lower_bound": lower_bound,
        "derivation": "三角不等式给出 max(|z−x|, |z−y|) ≥ |x−y|/2；z=0 取等。",
        "learning_rate_convention": "单位学习率；实际参数更新和误差界均乘学习率。",
    }


def calculate():
    endpoint_independent, _ = risk(DELTAS, P, M, N, lambda _: 2 / N)
    endpoint_same, _ = risk(DELTAS, P, M, N, lambda centered: centered**2)
    rows = []
    for index, r in enumerate(OVERLAPS):
        rho = r / math.sqrt(M * N)
        expected, integration_error = theory(DELTAS, P, M, N, r)
        interpolated = (1 - rho**2) * endpoint_independent + rho**2 * endpoint_same
        if not math.isclose(expected, interpolated, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"r={r} 的 ρ² 插值恒等式未通过")
        seed = FIRST_SEED + index
        observed, se = simulate(r, seed)
        rows.append({"overlap_r": r, "rho": rho, "rho_squared": rho**2, "seed": seed, "trials": TRIALS,
                     "theoretical_risk": expected, "integration_estimated_absolute_error": integration_error,
                     "interpolated_risk": interpolated, "interpolation_residual": expected - interpolated,
                     "simulated_risk": observed, "monte_carlo_se": se,
                     "simulated_minus_theoretical_risk": observed - expected,
                     "monte_carlo_z": (observed - expected) / se})
    return {
        "schema_version": 1, "scope": "理论构造及数值核查，与正式训练、拟合和留出预测独立",
        "m": M, "n": N, "locations_delta": DELTAS, "split_quota_p": P,
        "selection_threshold": math.sqrt(2 / M + 2 / N), "batch": BATCH,
        "rng": "numpy.default_rng / PCG64",
        "s3_single_coordinate_endpoints": s3_check(),
        "s4_independent_risk": endpoint_independent, "s4_same_batch_risk": endpoint_same,
        "s4_endpoints_and_rho_squared_identity_passed": True, "overlap_experiments": rows,
        "single_coordinate_overlap_sign_change": sign_check(), "adamw_merge_witness": adamw_check(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="只读复算并比对已有 JSON")
    args = parser.parse_args()
    try:
        contents = (json.dumps(calculate(), ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
        if args.verify or OUTPUT.exists():
            if OUTPUT.read_bytes() != contents:
                raise ValueError("已有核查结果与复算内容不符")
        else:
            with tempfile.NamedTemporaryFile(dir=OUTPUT.parent, delete=False) as stream:
                path = Path(stream.name)
                stream.write(contents)
            try:
                os.link(path, OUTPUT)
            finally:
                path.unlink()
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print("部分重叠风险与 AdamW 状态核查通过。")


if __name__ == "__main__":
    main()
