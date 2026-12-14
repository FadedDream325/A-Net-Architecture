"""固定样本量下的高斯均值拆分选择实验。"""

import json
import math
from pathlib import Path

import numpy as np


DELTA = np.array([0, 1 / 8, 1 / 4, 1 / 2])
SIZES = (8, 32, 128, 512)
TRIALS = 50_000
SEED = 20261214
CAP = 2
STRATEGIES = ("shared", "fixed", "oracle", "same_batch", "pilot", "crossfit")
NULL_Q = math.erfc(1)
NULL_TAIL_SECOND = NULL_Q + 2 * math.sqrt(2) * math.exp(-1) / math.sqrt(2 * math.pi)


def rank_splits(score, threshold):
    ranked = np.argsort(-score, axis=-1, kind="stable")[..., :CAP]
    mask = np.zeros_like(score, dtype=bool)
    eligible = np.take_along_axis(score, ranked, axis=-1) > threshold
    np.put_along_axis(mask, ranked, eligible, axis=-1)
    return mask


def select(batch, m, n_fit):
    difference = batch[:, 0] - batch[:, 1]
    return rank_splits(difference**2 - 2 / m, 2 / n_fit)


def fit(batch, mask):
    pooled = batch.mean(axis=1, keepdims=True)
    return np.where(mask[:, None], batch, pooled)


def estimate_risk(mask, n):
    return float(DELTA.size / (2 * n) + (DELTA[~mask] ** 2).sum() / 4
                 + mask.sum() / (2 * n))


def summary(values):
    return {
        "mean": float(values.mean()),
        "se": float(values.std(ddof=1) / math.sqrt(len(values))),
    }


def validate(stats, theory, se=None):
    se = stats["se"] if se is None else se
    distance = abs(stats["mean"] - theory)
    passed = math.isfinite(distance) and math.isfinite(se) and distance <= 6 * se
    return {"theory": theory, "se": se,
            "absolute_z": distance / se if se else None, "passed": passed}


def frequencies(mask):
    trials, dimension = mask.shape
    counts = np.bincount(mask.sum(axis=1), minlength=dimension + 1)
    return {
        "coordinate_counts": mask.sum(axis=0).tolist(),
        "coordinate_frequencies": mask.mean(axis=0).tolist(),
        "split_count_distribution": counts.tolist(),
        "over_cap_count": int(counts[CAP + 1:].sum()),
        "over_cap_frequency": float(counts[CAP + 1:].sum() / trials),
    }


def compare_strategies(n, trials, rng):
    truth = np.stack((DELTA / 2, -DELTA / 2))
    shared = np.zeros(DELTA.size, dtype=bool)
    fixed = np.array([True, False, True, False])
    oracle = rank_splits(DELTA**2, 2 / n)
    masks = np.empty((len(STRATEGIES), trials, DELTA.size), dtype=bool)
    fold_masks = np.empty((2, trials, DELTA.size), dtype=bool)
    losses = np.empty((len(STRATEGIES), trials))

    for start in range(0, trials, 4096):
        stop = min(start + 4096, trials)
        part = slice(start, stop)
        quarters = truth + rng.normal(0, math.sqrt(4 / n), (stop - start, 4, 2, DELTA.size))
        full = quarters.mean(axis=1)
        pilot_fit = quarters[:, 1:].mean(axis=1)
        first_half = quarters[:, :2].mean(axis=1)
        second_half = quarters[:, 2:].mean(axis=1)
        fit_first = select(second_half, n // 2, n // 2)
        fit_second = select(first_half, n // 2, n // 2)
        fold_masks[0, part] = fit_first
        fold_masks[1, part] = fit_second
        masks[:, part] = (
            np.broadcast_to(shared, (stop - start, DELTA.size)),
            np.broadcast_to(fixed, (stop - start, DELTA.size)),
            np.broadcast_to(oracle, (stop - start, DELTA.size)),
            select(full, n, n),
            select(quarters[:, 0], n // 4, 3 * n // 4),
            fit_first | fit_second,
        )
        for index, fit_batch in enumerate((full, full, full, full, pilot_fit)):
            estimate = fit(fit_batch, masks[index, part])
            losses[index, part] = ((estimate - truth)**2).mean(axis=1).sum(axis=1)
        estimate = (fit(first_half, fit_first) + fit(second_half, fit_second)) / 2
        losses[5, part] = ((estimate - truth)**2).mean(axis=1).sum(axis=1)

    strategies = {}
    for index, name in enumerate(STRATEGIES):
        strategies[name] = {
            "risk": summary(losses[index]),
            "difference_from_oracle": summary(losses[index] - losses[2]),
            "selection": frequencies(masks[index]),
        }
    strategies["crossfit"]["fold_selection"] = {
        "fit_first_half": frequencies(fold_masks[0]),
        "fit_second_half": frequencies(fold_masks[1]),
    }
    validations = {}
    for index, mask in enumerate((shared, fixed, oracle)):
        name = STRATEGIES[index]
        theory = estimate_risk(mask, n)
        validations[name + "_risk"] = validate(strategies[name]["risk"], theory)
        if index:
            difference = summary(losses[index] - losses[0])
            validations[name + "_minus_shared"] = validate(
                difference, theory - estimate_risk(shared, n)
            )
    same_minus_pilot = summary(losses[3] - losses[4])
    mean = same_minus_pilot["mean"]
    width = 3 * same_minus_pilot["se"]
    same_minus_pilot["interval_3se"] = [mean - width, mean + width]
    return {"n": n, "strategies": strategies, "same_minus_pilot": same_minus_pilot,
            "validations": validations}


def validate_zero_difference(n, trials, rng):
    fit_difference, pilot_difference = rng.normal(0, math.sqrt(2 / n), (2, trials))
    threshold = 2 / math.sqrt(n)
    loss_increase = fit_difference**2 / 4
    results = {}
    validations = {}
    excess_trials = {}
    for name, difference, tail in (
        ("same_batch", fit_difference, NULL_TAIL_SECOND),
        ("independent_pilot", pilot_difference, NULL_Q),
    ):
        mask = np.abs(difference) > threshold
        excess_trials[name] = loss_increase * mask
        excess = summary(excess_trials[name])
        probability = summary(mask)
        results[name] = {"excess_risk": excess, "split_probability": probability,
                         "split_count": int(mask.sum())}
        validations[name + "_excess"] = validate(excess, tail / (2 * n))
        probability_se = math.sqrt(NULL_Q * (1 - NULL_Q) / trials)
        validations[name + "_split_probability"] = validate(probability, NULL_Q, probability_se)
    difference = summary(excess_trials["same_batch"] - excess_trials["independent_pilot"])
    validations["same_minus_pilot"] = validate(difference, (NULL_TAIL_SECOND - NULL_Q) / (2 * n))
    return {"n": n, "strategies": results, "same_minus_pilot": difference,
            "validations": validations}


def run(trials=TRIALS, sample_sizes=SIZES, seed=SEED):
    children = np.random.SeedSequence(seed).spawn(2 * len(sample_sizes))
    comparisons = []
    null_checks = []
    for index, n in enumerate(sample_sizes):
        comparisons.append(compare_strategies(n, trials, np.random.default_rng(children[2 * index])))
        null_checks.append(validate_zero_difference(
            n, trials, np.random.default_rng(children[2 * index + 1])
        ))
    intervals = [row["same_minus_pilot"]["interval_3se"] for row in comparisons]
    reversal = any(low > 0 for low, _ in intervals) and any(high < 0 for _, high in intervals)
    numerical_checks = all(check["passed"] for row in comparisons + null_checks
                           for check in row["validations"].values())
    strict_budget = all(row["strategies"][name]["selection"]["over_cap_count"] == 0
                        for row in comparisons for name in STRATEGIES[:-1])
    return {
        "trials_per_size": trials, "seed": seed, "rng": "PCG64",
        "numpy_version": np.__version__, "delta": DELTA.tolist(), "cap": CAP,
        "four_coordinate_comparisons": comparisons,
        "one_coordinate_zero_difference": null_checks,
        "same_batch_pilot_reversal": reversal,
        "strict_budget_passed": strict_budget,
        "numerical_checks_passed": numerical_checks,
    }


def replace_nonfinite(value):
    if isinstance(value, dict):
        return {key: replace_nonfinite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [replace_nonfinite(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main():
    result = run()
    output = Path(__file__).parent / "results" / "selection.json"
    output.parent.mkdir(exist_ok=True)
    clean = replace_nonfinite(result)
    finite = result == clean
    clean["finite_results"] = finite
    output.write_text(json.dumps(clean, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(output)
    return int(not (finite and result["strict_budget_passed"] and result["numerical_checks_passed"]))


if __name__ == "__main__":
    raise SystemExit(main())
