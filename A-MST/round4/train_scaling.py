"""Fourth-round byte-language scaling trainer with a prediction-gated holdout."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import struct
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from round2 import train_pair as r2
from round3 import train_eval as r3

SEEDS = (2091, 2092, 2093)
SMOKE_SEED = 2191
ARCHITECTURES = ("a12", "a10", "a8", "a6", "T")
PHASES = ("fit", "equal", "holdout")
WINDOW_COUNTS = (1024, 2048, 3072)
CHECKPOINT_STEPS = (225, 450, 900)
FFN = {256: 1000, 384: 1500, 512: 2000, 592: 2312, 768: 3000}
FIT_GROUPS = ((256, 3072), (384, 3072), (512, 3072),
              (512, 1024), (384, 1024), (256, 1024), (384, 2048))
SMOKE_GROUPS = ((512, "a12"), (768, "a6"), (768, "T"))


def initialize_model(torch, module, cell, config, device):
    dims = dict(vocab=config["vocab"], d=cell["width"], ffn=cell["ffn"], heads=config["heads"])
    with torch.device(device):
        if cell["architecture"] == "T":
            return module.TransformerLM(**dims, layers=config["serial_depth"])
        shared = int(cell["architecture"][1:])
        return module.SharedDepthANetLM(
            **dims, shared_blocks=shared, own_blocks=config["serial_depth"] - shared,
            workflows=2, tasks=3, workflow_map=(0, 1, 0), task_embedding=False,
        )


def configuration(mode):
    base = r2.configuration("formal" if mode == "cpu-test" else mode, 8)
    config = {key: value for key, value in base.items()
              if key not in ("d", "ffn", "chars_per_task", "shared_depth_config")}
    config.update(serial_depth=12, train_sampling="uniform_complete_window_with_replacement",
                  checkpoints=list(CHECKPOINT_STEPS if mode == "formal" else (2,)),
                  steps=900 if mode == "formal" else 2)
    if mode == "smoke":
        config.update(windows_per_domain=4, eval_batch=2)
    if mode == "cpu-test":
        config.update(heads=2, seq=8, batch=2, windows_per_domain=4, eval_batch=2, checkpoints=[1, 2])
    return config


def analytical_params(cell, config):
    d, f = cell["width"], cell["ffn"]
    vocab, seq, depth = config["vocab"], config["seq"], config["serial_depth"]
    block = 4 * d**2 + 9 * d + 2 * d * f + f
    head = (d + 1) * vocab
    core = vocab * d + 2 * d + depth * block
    transformer = cell["architecture"] == "T"
    shared_blocks = 0 if transformer else int(cell["architecture"][1:])
    shared = shared_blocks * block
    unique = core + 3 * d + head if transformer else core + (depth - shared_blocks) * block + 3 * head
    active = unique if transformer else core + head
    reference = unique + shared
    dense_mac = depth * (seq * (4 * d**2 + 2 * d * f) + 2 * seq**2 * d) + seq * d * vocab
    return {
        "unique_trainable": unique, "active_parameters_one_forward": active,
        "reference_parameters": reference, "shared_parameter_elements": shared,
        "storage_bytes_fp32": 4 * unique,
        "dense_forward_mac_per_sequence": dense_mac,
        "active_elements_accessed_one_task": active - 2 * d if transformer else active,
        "serial_depth": depth,
    }


def model_cell(torch, module, phase, width, windows, architecture, config, ffn=None):
    cell = {"phase": phase, "width": width, "ffn": FFN[width] if ffn is None else ffn,
            "windows_per_domain_train": windows, "architecture": architecture,
            "bytes_per_domain_train": windows * (config["seq"] + 1)}
    params = analytical_params(cell, config)
    model = initialize_model(torch, module, cell, config, "meta")
    actual = module.parameter_counts(model)
    for key in params.keys() & actual.keys():
        if actual[key] != params[key]:
            raise RuntimeError(f"analytical {key}={params[key]} differs from source value {actual[key]}")
    blocks = (
        len(model.blocks) if architecture == "T"
        else len(model.shared) + len(model.workflows[0])
    )
    if blocks != params["serial_depth"]:
        raise RuntimeError("analytical depth differs from source block count")
    return {**cell, "params": params}


def make_design(torch, module, source_info):
    config = configuration("formal")
    cells = []
    for phase, groups, architectures in (
        ("fit", FIT_GROUPS, ARCHITECTURES),
        ("equal", ((592, 3072),), ("T",)),
        ("holdout", ((768, 3072),), ARCHITECTURES),
    ):
        for width, windows in groups:
            models = [model_cell(torch, module, phase, width, windows, a, config) for a in architectures]
            if "T" in architectures and len(architectures) > 1:
                target = models[-1]["params"]["active_parameters_one_forward"]
                for cell in models[:-1]:
                    active = cell["params"]["active_parameters_one_forward"]
                    if abs(active / target - 1) > 0.01:
                        raise ValueError(f"Transformer misses the activity matching target at d={width}")
            cells.extend(models)
    target = next(cell for cell in cells if cell["phase"] == "fit" and cell["width"] == 512
                  and cell["architecture"] == "a8" and cell["windows_per_domain_train"] == 3072)
    equal = next(cell for cell in cells if cell["phase"] == "equal")
    storage_mismatch = equal["params"]["unique_trainable"] / target["params"]["unique_trainable"] - 1
    if abs(storage_mismatch) > 0.01:
        raise ValueError("equal storage Transformer misses its matching target")
    return {
        "schema_version": 1,
        "seeds": list(SEEDS),
        "fit_widths": [256, 384, 512],
        "holdout_width": 768,
        "windows_per_domain": list(WINDOW_COUNTS),
        "active_match_relative_tolerance": 0.01,
        "equal_storage_control": {"target": {"width": 512, "architecture": "a8",
                                             "windows_per_domain_train": 3072},
                                  "signed_relative_error": storage_mismatch},
        "parameter_count_convention": "pinned model.parameter_counts; active_elements_accessed_one_task "
                                      "also excludes the two unused Transformer task-embedding rows",
        "mac_convention": "dense forward multiply-accumulates per sequence; includes QKV/O projections, "
                          "dense attention QK/AV, two FFN projections, and vocabulary projection",
        "config": config,
        "source": {key: source_info[key] for key in ("source_commit", "source_archive_sha256", "model_sha256")},
        "cells": cells,
    }


def runs_for_phase(design, phase):
    cells = [cell for cell in design["cells"] if cell["phase"] == phase]
    groups = dict.fromkeys((cell["width"], cell["windows_per_domain_train"]) for cell in cells)
    lookup = {(cell["width"], cell["windows_per_domain_train"], cell["architecture"]): cell
              for cell in cells}
    for group_index, group in enumerate(groups):
        for seed_index, seed in enumerate(design["seeds"]):
            # Rotate the starting architecture and reverse alternating seed/group combinations.
            offset = (group_index + seed_index) % len(ARCHITECTURES)
            order = ARCHITECTURES[offset:] + ARCHITECTURES[:offset]
            if (seed_index + group_index) % 2:
                order = order[::-1]
            for architecture in order:
                if (*group, architecture) in lookup:
                    yield seed, lookup[*group, architecture]


def result_name(seed, cell):
    return f"s{seed}_d{cell['width']}_m{cell['windows_per_domain_train']}_{cell['architecture']}.json"


def manifest_inputs(directory, sizes):
    raw = (directory / "manifest.json").read_bytes()
    manifest = r2.read_json(raw)
    hashes = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(hashes, dict) or hashes.keys() != sizes.keys():
        raise ValueError(f"{directory}: unexpected manifest.files keys")
    verified = {}
    for name, size in sizes.items():
        if not isinstance(hashes[name], str) or r3.HASH.fullmatch(hashes[name]) is None:
            raise ValueError(f"{name}: malformed frozen SHA-256")
        blob = (directory / name).read_bytes()
        if len(blob) != size or r2.sha256(blob) != hashes[name]:
            raise ValueError(f"{name}: frozen size or SHA-256 mismatch")
        verified[name] = blob
    return verified, {"data_manifest_sha256": r2.sha256(raw), "data_files": hashes}


def load_inputs(config, smoke):
    window_bytes = config["seq"] + 1
    if smoke:
        rng = random.Random(SMOKE_SEED)
        train = {f"m1024_{domain}.bin": rng.randbytes(1024 * window_bytes) for domain in r2.DOMAINS}
        evaluation = {f"eval_{domain}.bin": rng.randbytes(config["windows_per_domain"] * window_bytes)
                      for domain in r2.DOMAINS}
        return train, evaluation, {"data_kind": "synthetic_smoke_only",
                                   "data_files": {name: r2.sha256(raw) for name, raw in
                                                  (train | evaluation).items()}}
    sizes = {f"m{m}_{domain}.bin": m * window_bytes for m in WINDOW_COUNTS for domain in r2.DOMAINS}
    train, train_info = manifest_inputs(HERE / "data", sizes)
    r2_dir = HERE.parent / "round2" / "data"
    r2_sizes = r2.data_sizes(1_350_000, config["seq"], config["windows_per_domain"])
    frozen, eval_info = r2.load_data(r2_dir, r2_sizes)
    evaluation = {name: raw for name, raw in frozen.items() if name.startswith("eval_")}
    return train, evaluation, {"data_kind": "frozen_train_and_r2_new_pool",
                               "data_train": train_info, "data_eval": eval_info}


def batch_plan(torch, seed, windows, config):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    plan = [
        torch.randint(0, windows, (config["batch"],), generator=generator, device="cpu")
        for _ in range(config["warmup_updates"] + config["steps"])
    ]
    digest = hashlib.sha256()
    for ids in plan:
        digest.update(struct.pack(f"<{len(ids)}Q", *ids.tolist()))
    return plan, digest.hexdigest()


def expected_record(torch, seed, cell, config, provenance, environment):
    plan, plan_sha = batch_plan(torch, seed, cell["windows_per_domain_train"], config)
    return plan, {
        **cell, "round": 4, "schema_version": 1, "seed": seed,
        "config": config, "provenance": provenance, "environment": environment,
        "train_starts_sha256": plan_sha,
    }


def needs_state(expected, step):
    baseline = (expected["seed"] == SEEDS[0] and expected["windows_per_domain_train"] == 3072)
    return baseline and (
        (expected["phase"] == "fit" and expected["width"] == 512)
        or (expected["phase"] == "holdout" and expected["width"] == 768 and step == 900)
    )


def state_path(expected, step, weight_sha):
    stem = result_name(expected["seed"], expected).removesuffix(".json")
    return HERE / "checkpoints" / f"{stem}_t{step}_{weight_sha}.pt"


def save_state(torch, model, expected, step, weight_sha):
    path = state_path(expected, step, weight_sha)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
            temp = Path(stream.name)
            torch.save({name: value.detach().cpu() for name, value in model.state_dict().items()}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temp, path)
        except FileExistsError:
            pass
    finally:
        if temp is not None:
            temp.unlink()
    r3.verify_checkpoint(torch, path, weight_sha)
    return {"path": path.relative_to(HERE).as_posix(), "sha256": r3.file_digest(path)}


def train(torch, module, datasets, plan, expected, device, context):
    config = expected["config"]
    on_cuda = device.type == "cuda"
    timings, memory = {}, {}

    def start_phase(phase):
        context["phase"] = phase
        if on_cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        return time.perf_counter()

    def finish_phase(phase, start):
        if on_cuda:
            torch.cuda.synchronize(device)
        timings[phase] = time.perf_counter() - start
        memory[phase] = {
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if on_cuda else 0,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if on_cuda else 0,
        }

    start = start_phase("initialize")
    torch.manual_seed(expected["seed"])
    model = initialize_model(torch, module, expected, config, "cpu")
    initial_sha = r3.state_digest(model.state_dict())
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=r2.LEARNING_RATE, weight_decay=r2.WEIGHT_DECAY)
    raw_train, raw_eval = datasets
    windows = expected["windows_per_domain_train"]
    window_bytes = config["seq"] + 1
    data = {domain: torch.frombuffer(bytearray(raw_train[f"m{windows}_{domain}.bin"]), dtype=torch.uint8)
            .reshape(windows, window_bytes) for domain in r2.DOMAINS}
    evaluation = {name: torch.frombuffer(bytearray(raw), dtype=torch.uint8)
                  for name, raw in raw_eval.items()}
    finish_phase("initialize", start)
    losses, warmup, checkpoints = [], [], {}
    model.train()
    segment = iter(config["checkpoints"])
    segment_end = next(segment)
    start = start_phase("warmup")
    for index, ids in enumerate(plan):
        step = index - config["warmup_updates"] + 1
        train_phase = f"train_to_{segment_end}"
        if step == 1:
            finish_phase("warmup", start)
            start = start_phase(train_phase)
        task = (step - 1) % 3 if step > 0 else 0
        domain = r2.DOMAINS[task]
        batch = data[domain][ids].long().to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch[:, :-1].contiguous(), task)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, config["vocab"]), batch[:, 1:].reshape(-1))
        loss.backward()
        if step > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), r2.GRADIENT_CLIP)
        optimizer.step()
        value = float(loss.detach())
        if not r2.is_nonnegative_number(value):
            raise RuntimeError(f"invalid loss at step {step} ({domain})")
        (losses if step > 0 else warmup).append({"step": step, "domain": domain, "loss": value})
        del batch, logits, loss
        if step != segment_end:
            continue
        finish_phase(train_phase, start)
        before = r3.state_digest(model.state_dict())
        eval_phase = f"eval_{step}"
        start = start_phase(eval_phase)
        means, per_window = r2.evaluate(torch, model, evaluation, config, device)
        finish_phase(eval_phase, start)
        after = r3.state_digest(model.state_dict())
        if before != after:
            raise RuntimeError(f"model state mutated during checkpoint {step} evaluation")
        state = None
        if needs_state(expected, step):
            context["phase"] = f"save_state_{step}"
            state = save_state(torch, model, expected, step, before)
        checkpoints[str(step)] = {
            "evaluation": per_window, "evaluation_mean_bpc": {
                "domains": means, "macro": statistics.mean(means.values())},
            "weight_sha256": before, "weight_sha256_after_eval": after,
            "state_dict": state, "train_seen_positions": step * config["batch"] * config["seq"],
        }
        if step < config["steps"]:
            model.train()
            segment_end = next(segment)
            start = start_phase(f"train_to_{segment_end}")
    train_seconds = sum(timings[f"train_to_{step}"] for step in config["checkpoints"])
    batch_positions = config["batch"] * config["seq"]
    seen = config["steps"] * batch_positions
    return {
        **expected, "initial_weight_sha256": initial_sha, "checkpoints": checkpoints,
        "warmup_loss": warmup, "training_loss": losses,
        "warmup_seen_positions": config["warmup_updates"] * batch_positions,
        "timing_seconds": timings, "memory": memory,
        "train_seconds": train_seconds, "train_positions_per_second": seen / train_seconds,
    }


def is_digest(value):
    return isinstance(value, str) and r3.HASH.fullmatch(value) is not None


def validate_record(record, expected):
    fields = {
        "initial_weight_sha256", "checkpoints", "warmup_loss", "training_loss",
        "warmup_seen_positions", "timing_seconds", "memory", "train_seconds", "train_positions_per_second",
    }
    if not isinstance(record, dict) or record.keys() != expected.keys() | fields:
        raise ValueError("unexpected result fields")
    for key, value in expected.items():
        if r2.canonical(record[key]) != r2.canonical(value):
            raise ValueError(f"result field {key} differs from the run specification")
    config = expected["config"]
    numeric = r2.is_nonnegative_number
    for field, steps in (
        ("warmup_loss", range(1 - config["warmup_updates"], 1)),
        ("training_loss", range(1, config["steps"] + 1)),
    ):
        curve = record[field]
        if not isinstance(curve, list) or len(curve) != len(steps):
            raise ValueError(f"invalid length for {field}")
        for step, entry in zip(steps, curve):
            task = 0 if step <= 0 else (step - 1) % 3
            if (not isinstance(entry, dict) or entry.keys() != {"step", "domain", "loss"}
                    or type(entry["step"]) is not int or entry["step"] != step
                    or entry["domain"] != r2.DOMAINS[task] or not numeric(entry["loss"])):
                raise ValueError(f"invalid {field} entry at {step}")

    if not is_digest(record["initial_weight_sha256"]):
        raise ValueError("invalid initial weight digest")
    timings, memory = record["timing_seconds"], record["memory"]
    checkpoint_steps = config["checkpoints"]
    train_keys = {f"train_to_{step}" for step in checkpoint_steps}
    phase_keys = {"initialize", "warmup"} | train_keys | {f"eval_{step}" for step in checkpoint_steps}
    if any(not isinstance(value, dict) or value.keys() != phase_keys for value in (timings, memory)):
        raise ValueError("invalid timing or memory phases")
    for phase, duration in timings.items():
        if not numeric(duration) or duration <= 0:
            raise ValueError(f"invalid duration for {phase}")
        peak = memory[phase]
        if not isinstance(peak, dict) or peak.keys() != {"peak_allocated_bytes", "peak_reserved_bytes"}:
            raise ValueError(f"invalid memory fields for {phase}")
        allocated, reserved = peak["peak_allocated_bytes"], peak["peak_reserved_bytes"]
        minimum = 0 if expected["phase"] == "cpu-test" else expected["params"]["storage_bytes_fp32"]
        if type(allocated) is not int or type(reserved) is not int or not minimum <= allocated <= reserved:
            raise ValueError(f"invalid memory peaks for {phase}")
    elapsed = record["train_seconds"]
    rate = record["train_positions_per_second"]
    batch_positions = config["batch"] * config["seq"]
    warmup_positions = record["warmup_seen_positions"]
    if (not numeric(elapsed) or elapsed <= 0
            or not math.isclose(elapsed, sum(timings[key] for key in train_keys), rel_tol=1e-12)
            or not numeric(rate)
            or not math.isclose(rate, config["steps"] * batch_positions / elapsed, rel_tol=1e-12)
            or type(warmup_positions) is not int or warmup_positions != config["warmup_updates"] * batch_positions):
        raise ValueError("invalid total training time, throughput, or warmup consumes")

    checkpoints = record["checkpoints"]
    if not isinstance(checkpoints, dict) or checkpoints.keys() != {str(step) for step in checkpoint_steps}:
        raise ValueError("invalid checkpoint steps")
    for step in checkpoint_steps:
        point = checkpoints[str(step)]
        point_fields = {"evaluation", "evaluation_mean_bpc", "weight_sha256",
                        "weight_sha256_after_eval", "state_dict", "train_seen_positions"}
        if not isinstance(point, dict) or point.keys() != point_fields:
            raise ValueError(f"invalid checkpoint fields at {step}")
        digest = point["weight_sha256"]
        if not is_digest(digest) or digest != point["weight_sha256_after_eval"]:
            raise ValueError(f"invalid or changed weight digest at {step}")
        seen = point["train_seen_positions"]
        if type(seen) is not int or seen != step * batch_positions:
            raise ValueError(f"invalid seen positions at {step}")
        windows, summary = point["evaluation"], point["evaluation_mean_bpc"]
        if not isinstance(summary, dict) or summary.keys() != {"domains", "macro"}:
            raise ValueError(f"invalid BPC summary at {step}")
        domains = summary["domains"]
        if any(not isinstance(value, dict) or set(value) != set(r2.DOMAINS) for value in (windows, domains)):
            raise ValueError(f"invalid evaluation domains at {step}")
        for domain, values in windows.items():
            if (not isinstance(values, list) or len(values) != config["windows_per_domain"]
                    or not all(map(numeric, values)) or not numeric(domains[domain])
                    or not math.isclose(domains[domain], statistics.mean(values), rel_tol=2e-6, abs_tol=1e-7)):
                raise ValueError(f"invalid window BPC at {step}/{domain}")
        if not numeric(summary["macro"]) or not math.isclose(
            summary["macro"], statistics.mean(domains.values()), rel_tol=1e-12,
        ):
            raise ValueError(f"invalid macro BPC at {step}")
        state = point["state_dict"]
        if needs_state(expected, step):
            path = state_path(expected, step, digest).relative_to(HERE).as_posix()
            if (not isinstance(state, dict) or state.keys() != {"path", "sha256"}
                    or state["path"] != path or not is_digest(state["sha256"])):
                raise ValueError(f"invalid saved checkpoint at {step}")
        elif state is not None:
            raise ValueError(f"unexpected saved checkpoint at {step}")


def read_result(torch, path, expected):
    try:
        record = r2.read_json(path.read_bytes())
        validate_record(record, expected)
        for point in record["checkpoints"].values():
            state = point["state_dict"]
            if state is not None:
                weight_path = HERE / state["path"]
                if r3.file_digest(weight_path) != state["sha256"]:
                    raise ValueError(f"checkpoint file digest mismatch: {weight_path}")
                r3.verify_checkpoint(torch, weight_path, point["weight_sha256"])
    except Exception as error:
        raise ValueError(f"{path}: {error}") from error


def verify_predictions(design, design_sha):
    root = HERE / "results"
    manifest = (root / "predictions.json").read_bytes()
    digest = r2.sha256(manifest)
    if (root / "predictions.sha256").read_bytes() != f"{digest}\n".encode("ascii"):
        raise ValueError("predictions JSON differs from its frozen SHA-256")
    forecast = r2.read_json(manifest)
    if (not isinstance(forecast, dict) or forecast.get("schema_version") != 1
            or forecast.get("design_sha256") != design_sha
            or forecast.get("fit_script_sha256") != r3.file_digest(HERE / "fit_scaling.py")):
        raise ValueError("predictions metadata differs from the frozen design/fit code")
    fit_records = forecast.get("fit_records_sha256")
    fit_paths = {f"results/fit/{result_name(seed, cell)}" for seed, cell in runs_for_phase(design, "fit")}
    if not isinstance(fit_records, dict) or fit_records.keys() != fit_paths:
        raise ValueError("predictions must pin all fit-phase records")
    for name, expected in fit_records.items():
        if not is_digest(expected) or r3.file_digest(HERE / name) != expected:
            raise ValueError(f"predictions refer to a missing or changed fit record: {name}")
    points = forecast.get("holdout_predictions")
    if not isinstance(points, list):
        raise ValueError("missing frozen holdout predictions")
    expected_points = {
        (cell["width"], cell["windows_per_domain_train"], cell["architecture"], step)
        for cell in design["cells"] if cell["phase"] == "holdout" and cell["architecture"] != "T"
        for step in CHECKPOINT_STEPS
    }
    identities = set()
    for point in points:
        if not isinstance(point, dict):
            raise ValueError("malformed prediction item")
        identity = tuple(point[key] for key in ("width", "windows_per_domain_train", "architecture", "step"))
        if identity in identities or identity not in expected_points:
            raise ValueError(f"duplicate or unexpected prediction identity: {identity}")
        identities.add(identity)
    if identities != expected_points:
        raise ValueError("frozen prediction items do not cover the planned holdout")
    return digest


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--write-design", action="store_true")
    actions.add_argument("--smoke", action="store_true")
    actions.add_argument("--phase", choices=PHASES)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--width", type=int, choices=FFN)
    parser.add_argument("--windows", type=int, choices=WINDOW_COUNTS)
    parser.add_argument("--architecture", choices=ARCHITECTURES)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--min-free-gib", type=float, default=5.0)
    args = parser.parse_args(argv)
    selectors = (args.seed, args.width, args.windows, args.architecture)
    if any(value is not None for value in selectors):
        if any(value is None for value in selectors) or not args.phase:
            parser.error("all four model selectors require a formal --phase")
    if type(args.cpu_threads) is not int or args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    if not r2.is_nonnegative_number(args.min_free_gib):
        parser.error("--min-free-gib must be finite and nonnegative")
    return args


def execute(args, context):
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import torch

    torch.set_num_threads(args.cpu_threads)
    context["phase"] = "design_setup"
    module, source = r2.pinned_model(r2.SOURCE)
    design_path = HERE / "design.json"
    design = make_design(torch, module, source)
    if args.write_design and not design_path.exists():
        try:
            r2.atomic_json(design_path, design)
        except FileExistsError:
            pass
    design_raw = design_path.read_bytes()
    if r2.canonical(r2.read_json(design_raw)) != r2.canonical(design):
        raise ValueError("design.json differs from the registered configuration or source")
    design_sha = r2.sha256(design_raw)
    if args.write_design:
        print(f"Verified design: {len(design['cells'])} cells, SHA-256 {design_sha}", flush=True)
        return 0
    provenance = {
        **source, "r2_trainer_sha256": source["trainer_sha256"],
        "trainer_sha256": r3.file_digest(Path(__file__)),
        "r3_helper_sha256": r3.file_digest(Path(r3.__file__)), "design_sha256": design_sha,
    }
    phase = "smoke" if args.smoke else args.phase
    context.update(experiment_phase=phase, phase="predictions_gate")
    if phase == "holdout":
        provenance["predictions_sha256"] = verify_predictions(design, design_sha)
    config = configuration("smoke" if args.smoke else "formal")
    context["phase"] = "load_input"
    raw_train, evaluation, input_info = load_inputs(config, args.smoke)
    provenance.update(input_info)
    if args.smoke:
        runs = [(SMOKE_SEED, model_cell(torch, module, phase, width, 1024, architecture, config))
                for width, architecture in SMOKE_GROUPS]
    else:
        runs = list(runs_for_phase(design, phase))
    allowed = {result_name(seed, cell): (seed, cell) for seed, cell in runs}
    if args.seed is not None:
        name = result_name(args.seed, {"width": args.width, "windows_per_domain_train": args.windows,
                                      "architecture": args.architecture})
        if name not in allowed:
            raise ValueError(f"{name} is outside the registered {phase} design")
        runs = [allowed[name]]
    context["phase"] = "cuda_setup"
    device, environment = r2.cuda_environment(torch)
    output = HERE / "results" / phase
    complete = set()
    context["phase"] = "resume_validation"
    for file in sorted(output.glob("*.json")):
        context["file"] = file.name
        if file.name not in allowed:
            raise ValueError(f"unexpected result file: {file}")
        seed, cell = allowed[file.name]
        _, expected = expected_record(torch, seed, cell, config, provenance, environment)
        read_result(torch, file, expected)
        complete.add(file.name)
    for seed, cell in runs:
        name = result_name(seed, cell)
        if name in complete:
            print(f"Verified existing {phase}/{name}", flush=True)
            continue
        context.update(seed=seed, file=name, phase="memory_preflight")
        free, _ = torch.cuda.mem_get_info(device)
        if free < args.min_free_gib * 1024**3:
            raise RuntimeError(f"CUDA has {free / 1024**3:.2f} GiB free before {phase}/{name}")
        plan, expected = expected_record(torch, seed, cell, config, provenance, environment)
        print(f"Training {phase}/{name}", flush=True)
        record = train(torch, module, (raw_train, evaluation), plan, expected, device, context)
        context["phase"] = "publish"
        validate_record(record, expected)
        try:
            r2.atomic_json(output / name, record)
        except FileExistsError:
            read_result(torch, output / name, expected)
            print(f"Verified concurrently completed {phase}/{name}", flush=True)
        else:
            if args.smoke:
                peak = max(row["peak_allocated_bytes"] for row in record["memory"].values()) / 1024**3
                print(f"Saved smoke/{name} forward/backward passed, peak allocated {peak:.2f} GiB", flush=True)
            else:
                print(f"Saved {phase}/{name} device training {record['train_seconds']:.2f}s", flush=True)
        torch.cuda.empty_cache()
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    context = {"phase": "arguments"}
    try:
        return execute(parse_args(argv), context)
    except (Exception, KeyboardInterrupt, SystemExit) as error:
        if isinstance(error, SystemExit) and error.code == 0:
            raise
        log = HERE / "logs" / "failures.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        record = {"utc": r3.datetime.now(r3.timezone.utc).isoformat(), "pid": os.getpid(),
                  "args": argv, **context, "exception": type(error).__name__, "message": str(error)}
        with log.open("ab", buffering=0) as stream:
            stream.write((json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
            os.fsync(stream.fileno())
        if isinstance(error, SystemExit):
            raise
        print(f"Scaling training stopped: {error}", file=sys.stderr)
        return 130 if isinstance(error, KeyboardInterrupt) else 1


if __name__ == "__main__":
    raise SystemExit(main())
