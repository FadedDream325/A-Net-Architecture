"""冻结 R4 整宽留出预测并复算预测误差。"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile

import numpy as np
from scipy.optimize import least_squares


ROOT = Path(__file__).resolve().parent
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))
from round2 import analyze_lm as r2
from round2.analyze_lm import InvalidRecord, number, require, sha256, strict_json
from round4 import train_scaling as trainer

ARCHITECTURES = ("a12", "a10", "a8", "a6")
SEEDS = (2091, 2092, 2093)
STEPS = (225, 450, 900)
DOMAINS = ("text", "code", "math")
MODELS = ("A", "B")
REFERENCE = np.array([37_501_632, 264_192, 452 * 2048], dtype=float)
DF2_T_CRITICAL = 4.30265272975
MAE_LIMIT = 0.10
POWER_LOW, POWER_HIGH = 0.02, 4.0
POWER_FLOOR = 1e-9
MAX_CONDITION = 1e6
PRIMARY_COLUMNS = ("intercept", "log_NA", "log_D", "log_Dseen", "log_Dseen_squared")
ORGANIZATION_COLUMNS = ("u", "u_squared")
POWER_COLUMNS = ("ell0", "a", "b", "c", "beta", "gamma", "tau")
FIT_SHAPES = tuple(itertools.product((256, 384, 512), (1024, 3072))) + ((384, 2048),)
HOLDOUT_WIDTH = 768
HOLDOUT_WINDOWS = 3072


def avg(values):
    return statistics.fmean(values)


def estimate(values):
    values = tuple(float(value) for value in values)
    require(len(values) == len(SEEDS), "不确定性估计须使用三条独立种子轨迹")
    point = avg(values)
    sd = statistics.stdev(values)
    margin = DF2_T_CRITICAL * sd / math.sqrt(len(values))
    return {"mean": point, "sample_sd": sd, "t95_mean_ci": [point - margin, point + margin], "seed_values": values}


def design_diagnostics(matrix):
    singular = np.linalg.svd(matrix, compute_uv=False)
    condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else None
    return {
        "shape": list(matrix.shape),
        "rank": int(np.linalg.matrix_rank(matrix)),
        "condition_number": condition,
        "singular_values": singular.tolist(),
    }


def response_matrix(logs, organization, model):
    width, data, seen = logs.T
    columns = [np.ones(len(logs)), width, data, seen, seen**2]
    if model == "B":
        columns.extend((organization, organization**2))
    return np.column_stack(columns)


def fit_response(train, unseen, model):
    logs, organization, responses = train
    matrix = response_matrix(logs, organization, model)
    diagnostics = design_diagnostics(matrix)
    require(diagnostics["rank"] == matrix.shape[1], f"主模型 {model} 的设计矩阵欠秩")
    coefficients = np.linalg.lstsq(matrix, responses, rcond=None)[0]
    predicted = response_matrix(*unseen, model) @ coefficients
    names = PRIMARY_COLUMNS + (ORGANIZATION_COLUMNS if model == "B" else ())
    return {
        "design_matrix": diagnostics,
        "coefficients": {name: estimate(row) for name, row in zip(names, coefficients, strict=True)},
        "rmse_fit_by_seed": np.sqrt(np.mean((matrix @ coefficients - responses)**2, axis=0)).tolist(),
    }, predicted


def power_terms(logs, organization, coefficients, model):
    base = np.exp(-logs * coefficients[4:7])
    effect = base * coefficients[1:4]
    response = coefficients[0] + effect.sum(axis=1)
    jacobian = [np.ones(len(logs)), *base.T, *(-logs * effect).T]
    if model == "B":
        response += coefficients[7] * organization + coefficients[8] * organization**2
        jacobian.extend((organization, organization**2))
    return response, np.column_stack(jacobian)


def fit_power_seed(logs, organization, observed, model):
    n_org = 2 if model == "B" else 0
    lower = [-np.inf, *([POWER_FLOOR] * 3), *([POWER_LOW] * 3), *([-np.inf] * n_org)]
    upper = [*[np.inf] * 4, *([POWER_HIGH] * 3), *([np.inf] * n_org)]
    initial_powers = [*itertools.product((0.15, 1.5), repeat=3), (0.5, 0.5, 0.5)]
    starts = []
    for exponents in initial_powers:
        initial = np.array([avg(observed) - 0.9, 0.3, 0.3, 0.3, *exponents, *([0.0] * n_org)])
        result = least_squares(
            lambda x: power_terms(logs, organization, x, model)[0] - observed,
            initial, jac=lambda x: power_terms(logs, organization, x, model)[1],
            bounds=(lower, upper), x_scale="jac", max_nfev=1000,
            ftol=1e-9, xtol=1e-9, gtol=1e-9,
        )
        starts.append({
            "initial_exponents": list(exponents), "completed": bool(result.success),
            "termination_status": int(result.status), "nfev": int(result.nfev),
            "sse": float(2 * result.cost), "coefficients": result.x.tolist(),
        })
    completed = [row for row in starts if row["completed"]]
    best = min(completed or starts, key=lambda row: row["sse"])
    x = np.asarray(best["coefficients"])
    _, jacobian = power_terms(logs, organization, x, model)
    diagnostics = design_diagnostics(jacobian)
    norms = np.linalg.norm(jacobian, axis=0)
    scaled = jacobian / np.where(norms > 0, norms, 1)
    scaled_diagnostics = design_diagnostics(scaled)
    similar = [row for row in completed if row["sse"] <= best["sse"] + max(1e-6, 1e-4 * best["sse"])]
    spread = np.ptp([row["coefficients"] for row in similar], axis=0) if similar else np.full(len(x), np.inf)
    reference = np.maximum(np.abs(x), 0.1)
    agreement = bool(len(completed) == len(starts) and len(similar) == len(starts)
                     and np.all(spread <= 0.05 * reference))
    condition = diagnostics["condition_number"]
    conditioned = condition is not None and condition <= MAX_CONDITION
    problems = {}
    for offset, name in enumerate(POWER_COLUMNS[4:7]):
        amplitude, exponent = x[1 + offset], x[4 + offset]
        reasons = []
        if diagnostics["rank"] != jacobian.shape[1] or not conditioned:
            reasons.append("sensitivity_rank_or_condition")
        if amplitude <= 1e-6:
            reasons.append("amplitude_near_zero")
        if min(exponent - POWER_LOW, POWER_HIGH - exponent) <= 1e-3:
            reasons.append("exponent_near_bound")
        if not agreement:
            reasons.append("multi_start_not_stable")
        problems[name] = reasons
    names = POWER_COLUMNS + (ORGANIZATION_COLUMNS if model == "B" else ())
    return {
        "coefficients": dict(zip(names, best["coefficients"], strict=True)),
        "sse": best["sse"], "raw_sensitivity": diagnostics, "scaled_sensitivity": scaled_diagnostics,
        "near_optimum_parameter_range": spread.tolist() if similar else None,
        "convergence_and_agreement": agreement, "exponent_identifiability_warnings": problems,
        "starts": starts,
    }


def fit_power(train, model):
    logs, organization, responses = train
    fits = [fit_power_seed(logs, organization, responses[:, index], model) for index in range(len(SEEDS))]
    names = POWER_COLUMNS + (ORGANIZATION_COLUMNS if model == "B" else ())
    warnings = {name for fit in fits for name, reasons in fit["exponent_identifiability_warnings"].items() if reasons}
    unstable = bool(warnings)
    return {
        "status": "exponents_not_identifiable" if unstable else "conditional_diagnostic",
        "unidentified_exponents": sorted(warnings),
        "exponent_bounds": [POWER_LOW, POWER_HIGH],
        "coefficients": {
            name: estimate(fit["coefficients"][name] for fit in fits)
            for name in names
        } if not unstable else None,
        "fits_by_seed": dict(zip(map(str, SEEDS), fits, strict=True)),
    }


def cell_id(cell):
    return (cell["width"], cell["windows_per_domain_train"], cell["architecture"])


def load_design(root):
    path = root / "design.json"
    raw = path.read_bytes()
    design = strict_json(raw)
    require(design["schema_version"] == 1 and design["seeds"] == list(SEEDS)
            and design["fit_widths"] == [256, 384, 512] and design["holdout_width"] == HOLDOUT_WIDTH
            and design["windows_per_domain"] == [1024, 2048, 3072], "设计的宽度、数据或种子与预注册不符")
    config = trainer.configuration("formal")
    require(r2.canonical(config) == r2.canonical(design["config"]), "正式训练配置与登记不符")
    groups = {"fit": {}, "equal": {}, "holdout": {}}
    expected = {
        "fit": {(width, m, a) for (width, m), a in itertools.product(FIT_SHAPES, trainer.ARCHITECTURES)},
        "holdout": {(HOLDOUT_WIDTH, HOLDOUT_WINDOWS, a) for a in trainer.ARCHITECTURES},
        "equal": {(592, 3072, "T")},
    }
    for cell in design["cells"]:
        phase, key = cell["phase"], cell_id(cell)
        require(phase in groups and key in expected[phase] and key not in groups[phase], f"未登记或重复设计格：{phase}/{key}")
        width, windows, _ = key
        require(cell["ffn"] == trainer.FFN[width] and cell["bytes_per_domain_train"] == windows * 129,
                f"设计格 FFN 或训练字节记录不符：{phase}/{key}")
        require(r2.canonical(cell["params"]) == r2.canonical(trainer.analytical_params(cell, config)),
                f"设计格参数统计不符：{phase}/{key}")
        groups[phase][key] = cell
    for phase, group in groups.items():
        require(group.keys() == expected[phase], f"设计缺少正式格：{phase}")
    return design, groups, hashlib.sha256(raw).hexdigest()


def load_provenance(root, design, design_sha):
    historical = r2.validate_provenance(root.parent / "round2")
    source = {key: historical[key] for key in ("source_commit", "source_archive_sha256", "model_sha256")}
    require(design["source"] == source, "设计来源与固定模型的归档指纹不符")
    _, train_info = trainer.manifest_inputs(
        root / "data", {f"m{m}_{domain}.bin": m * 129
                        for m, domain in itertools.product((1024, 2048, 3072), DOMAINS)},
    )
    return {
        **source, "trainer_sha256": sha256(root / "train_scaling.py"),
        "r2_trainer_sha256": historical["trainer_sha256"],
        "r3_helper_sha256": sha256(root.parent / "round3" / "train_eval.py"),
        "design_sha256": design_sha,
        "data_kind": "frozen_train_and_r2_new_pool",
        "data_train": train_info,
        "data_eval": {
            "data_manifest_sha256": historical["data_manifest_sha256"],
            "data_files": historical["data_files"],
        },
    }


def read_phase(root, phase, cells, config, provenance, *, starts, weights, environment=None, portable=False):
    directory = root / "results" / phase
    expected = {trainer.result_name(seed, cell): (seed, cell) for seed, cell in itertools.product(SEEDS, cells.values())}
    available = {path.name: path for path in directory.glob("*.json")}
    extra = sorted(available.keys() - expected.keys())
    missing = sorted(expected.keys() - available.keys())
    require(not extra, f"{phase} 存在登记外记录：{', '.join(extra)}")
    require(not missing, f"{phase} 正式记录 {len(available)}/{len(expected)}，仍缺 {len(missing)} 条，首条 {missing[0] if missing else ''}")
    records, hashes = {}, {}
    for name, path in sorted(available.items()):
        seed, cell = expected[name]
        identity = cell_id(cell)
        try:
            raw = path.read_bytes()
            record = strict_json(raw)
            require(isinstance(record, dict), "正式记录须为 JSON 对象")
            observed = record.get("environment")
            r2.validate_environment(observed)
            if environment is None:
                environment = observed
            require(r2.canonical(observed) == r2.canonical(environment), "正式运行环境不一致")
            digest = record.get("train_starts_sha256")
            require(r2.valid_digest(digest) and digest == digest.lower(), "训练采样序列 SHA-256 格式不符")
            key = (seed, cell["windows_per_domain_train"])
            if key in starts:
                require(starts[key] == digest, "同种子同样本规模的训练采样序列 SHA-256 不符")
            else:
                require(digest not in starts.values(), "不同种子或样本规模共用了训练采样序列 SHA-256")
                starts[key] = digest
            static = {
                **cell, "round": 4, "schema_version": 1, "seed": seed, "config": config,
                "provenance": provenance, "environment": environment, "train_starts_sha256": digest,
            }
            trainer.validate_record(record, static)
            for peaks in record["memory"].values():
                require(peaks["peak_reserved_bytes"] <= environment["gpu_total_memory_bytes"], "保留显存超出设备峰值")
            for point in record["checkpoints"].values():
                previous = point["weight_sha256"]
                require(previous not in weights and previous != record["initial_weight_sha256"],
                        "检查点权重指纹重复，或与训练前权重相同")
                weights.add(previous)
                state = point["state_dict"]
                if state is not None and not portable:
                    require(sha256(root / state["path"]) == state["sha256"], "本地检查点文件 SHA-256 不符")
            records[seed, identity] = record
            hashes[path.relative_to(root).as_posix()] = hashlib.sha256(raw).hexdigest()
        except (ValueError, OSError, TypeError, KeyError, OverflowError) as error:
            raise InvalidRecord(f"{path}: {error}") from error
    return records, hashes, environment


def analysis_rows(cells):
    rows = []
    for key, step in itertools.product(sorted(cells), STEPS):
        if key[2] not in ARCHITECTURES:
            continue
        cell = cells[key]
        params = cell["params"]
        active = params["active_parameters_one_forward"]
        unique = params["unique_trainable"]
        rows.append({
            "width": key[0], "windows_per_domain_train": key[1], "architecture": key[2], "step": step,
            "active_parameters": active, "unique_parameters": unique,
            "D": cell["bytes_per_domain_train"], "D_seen": (step + 2) * 2048,
            "u": (unique - active) / active,
        })
    return rows


def predictors(rows):
    counts = np.array([[row["active_parameters"], row["D"], row["D_seen"]] for row in rows], dtype=float)
    return np.log(counts / REFERENCE), np.array([row["u"] for row in rows])


def outcomes(rows, records):
    return np.array([
        [records[seed, cell_id(row)]["checkpoints"][str(row["step"])]["evaluation_mean_bpc"]["macro"] for seed in SEEDS]
        for row in rows
    ])


def calculate_predictions(design_sha, script_sha, hashes, provenance, fit_cells, holdout_cells, records):
    observed_rows = analysis_rows(fit_cells)
    prediction_rows = analysis_rows(holdout_cells)
    train = (*predictors(observed_rows), outcomes(observed_rows, records))
    unseen = predictors(prediction_rows)
    model_summary, powers = {}, {}
    for model in MODELS:
        model_summary[model], predictions = fit_response(train, unseen, model)
        powers[model] = fit_power(train, model)
        for row, prediction in zip(prediction_rows, predictions, strict=True):
            row.setdefault("models", {})[model] = estimate(prediction)
    return {
        "schema_version": 1, "design_sha256": design_sha, "fit_script_sha256": script_sha,
        "fit_records_sha256": hashes, "holdout_predictions": prediction_rows, "provenance": provenance,
        "fit_seeds": list(SEEDS), "fit_rows_per_seed": len(observed_rows),
        "primary_models": model_summary, "positive_power_law_diagnostics": powers,
        "acceptance": {"primary_step": 900, "mae_limit_bpc": MAE_LIMIT, "retain_B_only_if_MAE_strictly_lower_than_A": True},
    }


def compare_holdout(predictions, holdout_records, hashes, prediction_sha):
    observations = outcomes(predictions["holdout_predictions"], holdout_records)
    comparison = []
    for predicted, actual in zip(predictions["holdout_predictions"], observations, strict=True):
        estimates = estimate(actual)
        row = {**predicted, "actual_bpc": estimates}
        row["models"] = {}
        for model, forecast in predicted["models"].items():
            paired = estimate(got - expected for got, expected in zip(actual, forecast["seed_values"], strict=True))
            absolute = abs(paired["mean"])
            row["models"][model] = {
                "prediction_bpc": forecast, "paired_actual_minus_prediction_bpc": paired,
                "absolute_error_bpc": absolute,
                "relative_absolute_error": absolute / estimates["mean"] if estimates["mean"] > 0 else None,
            }
        comparison.append(row)
    by_step = {}
    for step in STEPS:
        step_rows = [row for row in comparison if row["step"] == step]
        by_step[str(step)] = {}
        for model in MODELS:
            results = [row["models"][model] for row in step_rows]
            require(len(results) == len(ARCHITECTURES), f"留出步 {step} 未覆盖四个组织比例")
            mae = avg(row["absolute_error_bpc"] for row in results)
            seed_mae = estimate(avg(
                abs(row["paired_actual_minus_prediction_bpc"]["seed_values"][index]) for row in results
            ) for index in range(len(SEEDS)))
            by_step[str(step)][model] = {
                "mae_across_cell_means_bpc": mae,
                "seed_level_mae_bpc": seed_mae,
            }
    criterion = by_step["900"]
    mae_a, mae_b = [criterion[model]["mae_across_cell_means_bpc"] for model in MODELS]
    improves = mae_b < mae_a
    winner = "B" if improves else "A"
    return {
        "schema_version": 1, "predictions_sha256": prediction_sha, "holdout_records_sha256": hashes,
        "comparison": comparison, "mae_by_step": by_step,
        "primary_900_step_verdict": {
            "threshold_bpc": MAE_LIMIT, "A_pass": mae_a <= MAE_LIMIT, "B_pass": mae_b <= MAE_LIMIT,
            "B_improves_on_A": improves, "prediction_model_supported": winner if min(mae_a, mae_b) <= MAE_LIMIT else None,
        },
    }


def interval_text(item):
    low, high = item["t95_mean_ci"]
    return f"{item['mean']:+.6f} [{low:+.6f}, {high:+.6f}]"


def render_report(predictions, comparison):
    verdict = comparison["primary_900_step_verdict"]
    status = {True: "通过", False: "未通过"}
    lines = [
        "# R4 条件性规模律的整宽留出检验",
        "",
        "在 d=256、384、512 的四种 A-Net 参数组织上按种子拟合，预测中冻结 d=768 的四种参数组织。"
        "实测和预测各用三个独立种子。95% 区间按种子级拟合、均值或配对误差计算，检验统计单位为整条训练轨迹。"
        "这些区间条件于本轮语料、固定评价窗口和设计，对其他语料或未来训练的覆盖率未测试。",
        "",
        f"- 900 步四格均值 MAE 阈值为 {MAE_LIMIT:.2f} BPC。模型 A {status[verdict['A_pass']]}，"
        f"模型 B {status[verdict['B_pass']]}。",
        "- 模型 B 的 900 步 MAE 低于模型 A。" if verdict["B_improves_on_A"] else
        "- 组织项未降低 900 步四格 MAE，模型 B 停用作本轮预测。",
        f"- 支持用于本轮条件性预测的模型为 {verdict['prediction_model_supported'] or '无'}。",
        "",
        "| 步数 | A 均值 MAE（BPC） | B 均值 MAE（BPC） | A 种子级 MAE 和区间 | B 种子级 MAE 和区间 |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for step, entries in comparison["mae_by_step"].items():
        a, b = (entries[model] for model in MODELS)
        lines.append(
            f"| {step} | {a['mae_across_cell_means_bpc']:.6f} | {b['mae_across_cell_means_bpc']:.6f} | "
            f"{interval_text(a['seed_level_mae_bpc'])} | {interval_text(b['seed_level_mae_bpc'])} |"
        )
    lines.extend([
        "",
        "平均绝对误差主判据先在每格对三种子求均值，再跨四格平均绝对误差。"
        "种子级 MAE 先对各自四格求 MAE，再按种子估计均值和区间。",
        "",
        "| 模型 | 主拟合设计矩阵秩 | 条件数 | 系数 | 估计值 [95% 区间] |",
        "| --- | ---: | ---: | --- | ---: |",
    ])
    for model, record in predictions["primary_models"].items():
        matrix = record["design_matrix"]
        for name, item in record["coefficients"].items():
            lines.append(f"| {model} | {matrix['rank']} | {matrix['condition_number']:.6g} | {name} | {interval_text(item)} |")
    lines.extend(["", "正幂律候选的多初值诊断以三条独立种子分别拟合。"])
    for model, entry in predictions["positive_power_law_diagnostics"].items():
        status_text = ("未识别指数 " + "、".join(entry["unidentified_exponents"])
                       if entry["unidentified_exponents"] else "通过本轮优化稳定性诊断，区间仍条件于本轮种子")
        lines.append(f"- 模型 {model}。{status_text}。")
        if entry["coefficients"] is not None:
            for name, item in entry["coefficients"].items():
                lines.append(f"  - {name} = {interval_text(item)}。")
    lines.extend([
        "",
        "| 组织 | 步数 | 模型 | 预测均值 [95% 区间] | 实测均值 [95% 区间] | 实测−预测 [95% 区间] | 绝对误差 | 相对误差 |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in comparison["comparison"]:
        for model, item in row["models"].items():
            rel = item["relative_absolute_error"]
            lines.append(
                f"| {row['architecture']} | {row['step']} | {model} | {interval_text(item['prediction_bpc'])} | "
                f"{interval_text(row['actual_bpc'])} | {interval_text(item['paired_actual_minus_prediction_bpc'])} | "
                f"{item['absolute_error_bpc']:.6f} | {f'{rel:.2%}' if rel is not None else '—'} |"
            )
    lines.extend([
        "", "[预测锁定文件](results/predictions.json) · [结构化留出检验](results/scaling_evaluation.json) · "
        "[模型与判据](SCALING_MODEL.md)", "",
    ])
    return "\n".join(lines)


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def publish(path, expected, verify=False):
    if path.exists() or verify:
        require(path.read_bytes() == expected, f"已有文件与重算不符：{path}")
        return
    pending = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            pending = Path(stream.name)
            stream.write(expected)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(pending, path)
        except FileExistsError:
            require(path.read_bytes() == expected, f"并发写入的文件与重算不符：{path}")
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def execute(root, mode, *, portable=False):
    design, groups, design_sha = load_design(root)
    provenance = load_provenance(root, design, design_sha)
    starts, weights = {}, set()
    fit_records, fit_hashes, environment = read_phase(
        root, "fit", groups["fit"], design["config"], provenance, starts=starts, weights=weights, portable=portable,
    )
    predictions = calculate_predictions(
        design_sha, sha256(root / "fit_scaling.py"), fit_hashes, provenance, groups["fit"], groups["holdout"], fit_records,
    )
    output = root / "results"
    prediction_bytes = json_bytes(predictions)
    prediction_sha = hashlib.sha256(prediction_bytes).hexdigest()
    verify_frozen = mode != "predict"
    publish(output / "predictions.json", prediction_bytes, verify=verify_frozen)
    publish(output / "predictions.sha256", f"{prediction_sha}\n".encode("ascii"), verify=verify_frozen)
    if mode == "predict":
        return
    holdout_records, holdout_hashes, _ = read_phase(
        root, "holdout", groups["holdout"], design["config"], {**provenance, "predictions_sha256": prediction_sha},
        starts=starts, weights=weights, environment=environment, portable=portable,
    )
    results = compare_holdout(predictions, holdout_records, holdout_hashes, prediction_sha)
    verify = mode == "verify"
    publish(output / "scaling_evaluation.json", json_bytes(results), verify=verify)
    publish(root / "SCALING_RESULTS.md", render_report(predictions, results).encode("utf-8"), verify=verify)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--predict", dest="mode", action="store_const", const="predict", help="只读取拟合结果并冻结预测")
    modes.add_argument("--evaluate", dest="mode", action="store_const", const="evaluate", help="校验冻结预测并发布留出检验")
    modes.add_argument("--verify", dest="mode", action="store_const", const="verify", help="只读复算预测及留出检验")
    parser.add_argument("--portable", action="store_true", help="从归档复算时跳过本地检查点二进制哈希核验")
    args = parser.parse_args(argv)
    try:
        if args.portable:
            print("归档模式省略本地检查点文件哈希核验，其余验收照常。")
        execute(ROOT, args.mode, portable=args.portable)
    except (ValueError, OSError, TypeError, KeyError, OverflowError, np.linalg.LinAlgError) as error:
        print(f"R4 规模律操作失败：{error}", file=sys.stderr)
        return 1
    print({"predict": "d=768 预测已冻结。", "evaluate": "R4 留出检验已写入。", "verify": "已有预测与留出结论均通过只读复算。"}[args.mode])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
