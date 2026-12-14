"""Second-round paired byte-language training, with one result per model."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import statistics
import struct
import sys
import tempfile
import time
import types
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / ".audit" / "source.zip"
COMMIT = "98433df7c86d8c70b2421fd9debefd87615ca590"
MODEL_MEMBER = f"A-Net-Architecture-{COMMIT}/experiments/anet_v2/lang50m/model.py"
MODEL_SHA256 = "196c9957a9347e6d2f53e2f5ee9a2e29e036b2f699bad96699cb80a06bab4007"
DOMAINS = ("text", "code", "math")
SEEDS = tuple(range(2041, 2051))
SHARED = (8, 10)
SMOKE_SEED = 2061
WARMUP = 2
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.01
GRADIENT_CLIP = 1.0


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def invalid_json_number(value):
    raise ValueError(f"non-finite JSON constant: {value}")


def read_json(raw):
    return json.loads(raw, object_pairs_hook=unique_keys, parse_constant=invalid_json_number)


def pinned_model(path):
    # Read once so the archive digest and executed member describe the same bytes.
    import io

    archive_bytes = path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        if archive.comment != COMMIT.encode("ascii") or archive.namelist().count(MODEL_MEMBER) != 1:
            raise ValueError("source ZIP does not match the pinned commit/member")
        source = archive.read(MODEL_MEMBER)
    if sha256(source) != MODEL_SHA256:
        raise ValueError("model.py SHA-256 does not match the pinned source")
    module = types.ModuleType("pinned_anet_lang50m_model")
    module.__file__ = f"{path}!/{MODEL_MEMBER}"
    exec(compile(source, module.__file__, "exec"), vars(module))
    return module, {
        "source_commit": COMMIT,
        "source_archive_sha256": sha256(archive_bytes),
        "model_sha256": MODEL_SHA256,
        "trainer_sha256": sha256(Path(__file__).read_bytes()),
    }


def data_sizes(train_size, seq, windows):
    return {
        f"{split}_{domain}.bin": size
        for split, size in (("train", train_size), ("eval", windows * (seq + 1)))
        for domain in DOMAINS
    }


def load_data(directory, sizes):
    raw_manifest = (directory / "manifest.json").read_bytes()
    manifest = read_json(raw_manifest)
    hashes = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(hashes, dict) or hashes.keys() != sizes.keys():
        raise ValueError("manifest.files must contain exactly the six frozen data files")
    raw = {}
    for name, size in sizes.items():
        expected = hashes[name]
        if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
            raise ValueError(f"{name}: invalid frozen SHA-256")
        content = (directory / name).read_bytes()
        if len(content) != size or sha256(content) != expected:
            raise ValueError(f"{name}: size or SHA-256 does not match frozen data")
        raw[name] = content
    return raw, {"data_manifest_sha256": sha256(raw_manifest), "data_files": hashes}


def run_order():
    return [
        (seed, shared)
        for seed in SEEDS
        for shared in (SHARED if seed % 2 else tuple(reversed(SHARED)))
    ]


def configuration(mode, shared):
    small = mode == "cpu-test"
    return {
        "steps": 900 if mode == "formal" else 2,
        "warmup_updates": WARMUP,
        "batch": 2 if small else 16,
        "seq": 8 if small else 128,
        "windows_per_domain": 4 if small else 160,
        "eval_batch": 2 if small else 8,
        "chars_per_task": 1024 if small else 1_350_000,
        "vocab": 256,
        "d": 8 if small else 512,
        "heads": 2 if small else 8,
        "ffn": 16 if small else 2000,
        "shared_depth_config": {
            "shared_blocks": 1 if small else shared,
            "private_blocks": 1 if small else 12 - shared,
            "workflows": 2,
            "workflow_map": [0, 1, 0],
            "task_embedding": False,
        },
        "optimizer": "AdamW",
        "lr": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "gradient_clip": GRADIENT_CLIP,
        "dtype": "float32",
        "amp": False,
        "train_task_order": list(DOMAINS),
        "warmup_domain": "text",
        "eval_domain_weights": {name: 1 / len(DOMAINS) for name in DOMAINS},
    }


def batch_plan(torch, seed, config):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    upper = config["chars_per_task"] - config["seq"] - 1
    plan = [
        torch.randint(0, upper, (config["batch"],), generator=generator, device="cpu")
        for _ in range(config["warmup_updates"] + config["steps"])
    ]
    digest = hashlib.sha256()
    for starts in plan:
        digest.update(struct.pack(f"<{len(starts)}Q", *starts.tolist()))
    return plan, digest.hexdigest()


def initialize_model(torch, module, config, device):
    depth = config["shared_depth_config"]
    with torch.device(device):
        return module.SharedDepthANetLM(
            vocab=config["vocab"], d=config["d"], heads=config["heads"], ffn=config["ffn"],
            shared_blocks=depth["shared_blocks"], own_blocks=depth["private_blocks"],
            workflows=depth["workflows"], tasks=len(DOMAINS),
            workflow_map=tuple(depth["workflow_map"]), task_embedding=depth["task_embedding"],
        )


def cuda_environment(torch):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for formal and smoke runs")
    torch.cuda.init()
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    return device, {
        "device": str(device),
        "gpu": props.name,
        "gpu_compute_capability": [props.major, props.minor],
        "gpu_total_memory_bytes": props.total_memory,
        "python": platform.python_version(),
        "os": platform.platform(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cpu_threads": torch.get_num_threads(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
    }


def gather_train_batch(torch, tokens, starts, seq, offsets, device):
    windows = tokens[starts[:, None] + offsets].long().to(device)
    return windows[:, :seq], windows[:, 1:]


def evaluate(torch, model, data, config, device):
    domain_bpc, windows_bpc = {}, {}
    seq, eval_batch = config["seq"], config["eval_batch"]
    model.eval()
    with torch.no_grad():
        for task, name in enumerate(DOMAINS):
            windows = data[f"eval_{name}.bin"].reshape(config["windows_per_domain"], seq + 1)
            batch_losses, window_bpc = [], []
            for batch in windows.split(eval_batch):
                batch = batch.long().to(device)
                logits = model(batch[:, :-1].contiguous(), task)
                flattened = logits.reshape(-1, config["vocab"])
                targets = batch[:, 1:].reshape(-1)
                batch_losses.append(float(torch.nn.functional.cross_entropy(flattened, targets)))
                nll = torch.nn.functional.cross_entropy(flattened, targets, reduction="none").reshape(eval_batch, seq)
                window_bpc.extend(value / math.log(2) for value in nll.mean(dim=1).tolist())
            domain_bpc[name] = sum(batch_losses) / len(batch_losses) / math.log(2)
            windows_bpc[name] = window_bpc
    return domain_bpc, windows_bpc


def checkpoints(steps):
    return sorted({step for step in (1, 2, 100, 300, 600, steps) if step <= steps})


def train(torch, module, raw, plan, expected, device):
    config = expected["config"]
    torch.manual_seed(expected["seed"])
    # R1 initializes weights on CPU before moving them to CUDA.
    model = initialize_model(torch, module, config, "cpu").to(device)
    if module.parameter_counts(model) != expected["params"]:
        raise RuntimeError("runtime parameter counts do not match the run specification")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    data = {name: torch.frombuffer(bytearray(content), dtype=torch.uint8) for name, content in raw.items()}
    offsets = torch.arange(config["seq"] + 1, device="cpu")
    losses = []
    checkpoints_set = set(checkpoints(config["steps"]))
    on_cuda = device.type == "cuda"
    model.train()
    for index, starts in enumerate(plan):
        step = index - WARMUP + 1
        if index == WARMUP:
            if on_cuda:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
        task = (step - 1) % len(DOMAINS) if step > 0 else 0
        name = DOMAINS[task]
        x, y = gather_train_batch(torch, data[f"train_{name}.bin"], starts, config["seq"], offsets, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x.contiguous(), task)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, config["vocab"]), y.reshape(-1))
        loss.backward()
        if step > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
        optimizer.step()
        value = float(loss.detach())
        if not math.isfinite(value):
            raise RuntimeError(f"non-finite loss at step {step} ({name})")
        if step in checkpoints_set:
            losses.append({"step": step, "domain": name, "loss": value})
        del x, y, logits, loss
    if on_cuda:
        torch.cuda.synchronize(device)
    train_seconds = time.perf_counter() - start
    peak_allocated = torch.cuda.max_memory_allocated(device) if on_cuda else 0
    peak_reserved = torch.cuda.max_memory_reserved(device) if on_cuda else 0
    start = time.perf_counter()
    domain_bpc, window_bpc = evaluate(torch, model, data, config, device)
    if on_cuda:
        torch.cuda.synchronize(device)
    return {
        **expected,
        "train_seconds": train_seconds,
        "eval_seconds": time.perf_counter() - start,
        "train_peak_allocated_bytes": peak_allocated,
        "train_peak_reserved_bytes": peak_reserved,
        "train_loss_curve": losses,
        "bits_per_byte": domain_bpc,
        "bits_per_byte_mean": statistics.mean(domain_bpc.values()),
        "window_bpc": window_bpc,
    }


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False)


def is_nonnegative_number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def validate_record(record, expected):
    dynamic = {
        "train_seconds", "eval_seconds", "train_peak_allocated_bytes", "train_peak_reserved_bytes",
        "train_loss_curve", "bits_per_byte", "bits_per_byte_mean", "window_bpc",
    }
    if not isinstance(record, dict) or record.keys() != expected.keys() | dynamic:
        raise ValueError("result has incorrect fields")
    actual = {key: record[key] for key in expected}
    for key in expected:
        if canonical(actual[key]) != canonical(expected[key]):
            raise ValueError(f"result field {key} differs from the run specification")
    for key in ("train_seconds", "eval_seconds"):
        if not is_nonnegative_number(record[key]) or record[key] == 0:
            raise ValueError(f"result has invalid {key}")
    allocated = record["train_peak_allocated_bytes"]
    reserved = record["train_peak_reserved_bytes"]
    if type(allocated) is not int or type(reserved) is not int or not 0 <= allocated <= reserved:
        raise ValueError("result has invalid peak memory")
    if expected["mode"] != "cpu-test" and allocated < expected["params"]["storage_bytes_fp32"]:
        raise ValueError("result peak memory is smaller than the model")

    config = expected["config"]
    curve, steps = record["train_loss_curve"], checkpoints(config["steps"])
    if not isinstance(curve, list) or len(curve) != len(steps):
        raise ValueError("result has invalid checkpoint count")
    for item, step in zip(curve, steps):
        if (
            not isinstance(item, dict) or item.keys() != {"step", "domain", "loss"}
            or type(item["step"]) is not int or item["step"] != step
            or item["domain"] != DOMAINS[(step - 1) % len(DOMAINS)]
            or not is_nonnegative_number(item["loss"])
        ):
            raise ValueError("result has invalid loss checkpoint")

    means, windows = record["bits_per_byte"], record["window_bpc"]
    if any(not isinstance(value, dict) or set(value) != set(DOMAINS) for value in (means, windows)):
        raise ValueError("result has invalid evaluation domains")
    for domain in DOMAINS:
        values = windows[domain]
        if (
            not isinstance(values, list) or len(values) != config["windows_per_domain"]
            or not all(map(is_nonnegative_number, values))
            or not is_nonnegative_number(means[domain])
            or not math.isclose(means[domain], statistics.mean(values), rel_tol=2e-6, abs_tol=1e-7)
        ):
            raise ValueError(f"result has invalid window BPC for {domain}")
    macro = record["bits_per_byte_mean"]
    if not is_nonnegative_number(macro) or not math.isclose(
        macro, statistics.mean(means.values()), rel_tol=1e-12, abs_tol=1e-12,
    ):
        raise ValueError("result has invalid macro BPC")


def atomic_json(path, record):
    # Create-only publication avoids replacing a result completed by a concurrent process.
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                     dir=path.parent, suffix=".tmp", delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temp.unlink()
            raise
    try:
        os.link(temp, path)
    finally:
        temp.unlink()


def read_result(path, expected):
    try:
        validate_record(read_json(path.read_bytes()), expected)
    except (ValueError, OSError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def result_name(seed, shared):
    return f"s{seed}_d{shared}.json"


def expected_record(torch, module, mode, seed, shared, provenance, environment):
    config = configuration(mode, shared)
    plan, digest = batch_plan(torch, seed, config)
    meta_model = initialize_model(torch, module, config, "meta")
    return plan, {
        "schema_version": 1,
        "mode": mode,
        "seed": seed,
        "shared_depth_config": config["shared_depth_config"],
        "config": config,
        "provenance": provenance,
        "environment": environment,
        "params": module.parameter_counts(meta_model),
        "train_starts_sha256": digest,
    }


def cpu_test(torch, module, source_info):
    config = configuration("cpu-test", 8)
    sizes = data_sizes(config["chars_per_task"], config["seq"], config["windows_per_domain"])
    raw = {
        name: random.Random(index).randbytes(size)
        for index, (name, size) in enumerate(sizes.items())
    }
    provenance = {**source_info, "data_files": {name: sha256(value) for name, value in raw.items()}}
    plan, expected = expected_record(
        torch, module, "cpu-test", SMOKE_SEED, 8, provenance, {"device": "cpu"},
    )
    record = train(torch, module, raw, plan, expected, torch.device("cpu"))
    validate_record(record, expected)
    print(f"CPU test BPC={record['bits_per_byte_mean']:.6f}", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--shared", type=int, choices=SHARED)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true", help="full model, two timed updates, separate results")
    modes.add_argument("--cpu-test", action="store_true", help="tiny synthetic CPU run; no outputs")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--min-free-gib", type=float, default=5.0)
    args = parser.parse_args(argv)
    if (args.seed is None) != (args.shared is None) or ((args.smoke or args.cpu_test) and args.seed is not None):
        parser.error("--seed and --shared must be selected together and only for a formal run")
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    if not is_nonnegative_number(args.min_free_gib):
        parser.error("--min-free-gib must be finite and nonnegative")
    return args


def main(argv=None):
    args = parse_args(argv)
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import torch

    torch.set_num_threads(args.cpu_threads)
    module, source_info = pinned_model(SOURCE)
    if args.cpu_test:
        cpu_test(torch, module, source_info)
        return 0

    mode = "smoke" if args.smoke else "formal"
    all_runs = [(SMOKE_SEED, 8)] if args.smoke else run_order()
    selected = [(args.seed, args.shared)] if args.seed is not None else all_runs
    out = HERE / "results" / ("lm_smoke" if args.smoke else "lm")
    cfg = configuration(mode, selected[0][1])
    sizes = data_sizes(cfg["chars_per_task"], cfg["seq"], cfg["windows_per_domain"])
    raw, input_info = load_data(HERE / "data", sizes)
    provenance = {**source_info, **input_info}
    device, environment = cuda_environment(torch)
    allowed = {result_name(*run): run for run in all_runs}
    completed = set()
    for path in sorted(out.glob("*.json")):
        if path.name not in allowed:
            raise ValueError(f"unexpected result file: {path}")
        run = allowed[path.name]
        _, expected = expected_record(torch, module, mode, *run, provenance, environment)
        read_result(path, expected)
        completed.add(run)

    for seed, shared in selected:
        path = out / result_name(seed, shared)
        if (seed, shared) in completed:
            print(f"Verified existing {path.name}", flush=True)
            continue
        free, _ = torch.cuda.mem_get_info(device)
        if free < args.min_free_gib * 1024**3:
            raise RuntimeError(f"CUDA has {free / 1024**3:.2f} GiB free before {path.name}")
        plan, expected = expected_record(torch, module, mode, seed, shared, provenance, environment)
        print(f"Training {mode} seed={seed} shared={shared}", flush=True)
        record = train(torch, module, raw, plan, expected, device)
        validate_record(record, expected)
        try:
            atomic_json(path, record)
        except FileExistsError:
            read_result(path, expected)
            print(f"Verified concurrently completed {path.name}", flush=True)
        else:
            print(f"Saved {path.name} BPC={record['bits_per_byte_mean']:.6f}", flush=True)
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as error:
        print(f"Training stopped: {error}", file=sys.stderr)
        raise SystemExit(1) from error
