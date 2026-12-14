"""Train the R3 pairs once and evaluate each final state on both frozen pools."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import struct
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from round2 import train_pair as r2

SEEDS = tuple(range(2071, 2081))
SMOKE_SEED = 2081
POOLS = ("old", "new")
PHASES = ("initialize", "warmup", "train", "eval_old", "eval_new")
HASH = re.compile(r"[0-9a-f]{64}")


def run_order(smoke=False):
    return [
        (seed, shared)
        for seed in ((SMOKE_SEED,) if smoke else SEEDS)
        for shared in (r2.SHARED if seed % 2 else r2.SHARED[::-1])
    ]


def load_inputs(config):
    sizes = r2.data_sizes(config["chars_per_task"], config["seq"], config["windows_per_domain"])
    new, new_info = r2.load_data(HERE.parent / "round2" / "data", sizes)
    directory = HERE / "data"
    raw_manifest = (directory / "manifest.json").read_bytes()
    manifest = r2.read_json(raw_manifest)
    hashes = manifest.get("files") if isinstance(manifest, dict) else None
    old_sizes = {name: size for name, size in sizes.items() if name.startswith("eval_")}
    if not isinstance(hashes, dict) or hashes.keys() != old_sizes.keys():
        raise ValueError("old manifest.files must contain exactly three frozen evaluation files")
    old = {}
    for name, size in old_sizes.items():
        expected = hashes[name]
        if not isinstance(expected, str) or HASH.fullmatch(expected) is None:
            raise ValueError(f"{name}: invalid old-pool SHA-256")
        content = (directory / name).read_bytes()
        if len(content) != size or r2.sha256(content) != expected:
            raise ValueError(f"{name}: old-pool size or SHA-256 mismatch")
        old[name] = content
    return {"old": old, "new": new}, {
        "data_old": {"data_manifest_sha256": r2.sha256(raw_manifest), "data_files": hashes},
        "data_new": new_info,
    }


def expected_record(torch, module, mode, seed, shared, provenance, environment):
    plan, expected = r2.expected_record(torch, module, mode, seed, shared, provenance, environment)
    depth = expected["config"]["shared_depth_config"]
    return plan, {
        **expected,
        "round": 3,
        "shared_depth": depth["shared_blocks"],
        "private_depth": depth["private_blocks"],
        "eval_pool_order": list(POOLS),
    }


def state_digest(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        metadata = json.dumps([name, str(value.dtype), list(value.shape)], ensure_ascii=False).encode()
        payload = memoryview(value.numpy()).cast("B")
        digest.update(struct.pack("<QQ", len(metadata), len(payload)))
        digest.update(metadata)
        digest.update(payload)
    return digest.hexdigest()


def train_and_evaluate(torch, module, raw, plan, expected, device):
    config = expected["config"]
    on_cuda = device.type == "cuda"
    timings, memory = {}, {}

    def start_phase():
        if on_cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        return time.perf_counter()

    def end_phase(name, start):
        if on_cuda:
            torch.cuda.synchronize(device)
        timings[name] = time.perf_counter() - start
        memory[name] = {
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if on_cuda else 0,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if on_cuda else 0,
        }

    start = start_phase()
    torch.manual_seed(expected["seed"])
    model = r2.initialize_model(torch, module, config, "cpu")
    initial_digest = state_digest(model.state_dict())
    model = model.to(device)
    if module.parameter_counts(model) != expected["params"]:
        raise RuntimeError("runtime parameter counts differ from the run specification")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=r2.LEARNING_RATE, weight_decay=r2.WEIGHT_DECAY,
    )
    data = {
        pool: {name: torch.frombuffer(bytearray(content), dtype=torch.uint8)
               for name, content in files.items()}
        for pool, files in raw.items()
    }
    offsets = torch.arange(config["seq"] + 1, device="cpu")
    warmup, losses = [], []
    model.train()
    end_phase("initialize", start)

    start = start_phase()
    for index, starts in enumerate(plan):
        step = index - config["warmup_updates"] + 1
        if step == 1:
            end_phase("warmup", start)
            start = start_phase()
        task = (step - 1) % len(r2.DOMAINS) if step > 0 else 0
        name = r2.DOMAINS[task]
        x, y = r2.gather_train_batch(
            torch, data["new"][f"train_{name}.bin"], starts, config["seq"], offsets, device,
        )
        optimizer.zero_grad(set_to_none=True)
        logits = model(x.contiguous(), task)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, config["vocab"]), y.reshape(-1))
        loss.backward()
        if step > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), r2.GRADIENT_CLIP)
        optimizer.step()
        value = float(loss.detach())
        if not r2.is_nonnegative_number(value):
            raise RuntimeError(f"non-finite or negative loss at step {step} ({name})")
        (losses if step > 0 else warmup).append({"step": step, "domain": name, "loss": value})
        del x, y, logits, loss
    end_phase("train", start)

    weight_hashes = {"initial": initial_digest, "before_eval": state_digest(model.state_dict())}
    evaluation, evaluation_means = {}, {}
    for pool in POOLS:
        start = start_phase()
        means, windows = r2.evaluate(torch, model, data[pool], config, device)
        end_phase(f"eval_{pool}", start)
        observed = state_digest(model.state_dict())
        if observed != weight_hashes["before_eval"]:
            raise RuntimeError(f"model state changed during {pool} evaluation")
        weight_hashes[f"after_{pool}"] = observed
        evaluation[pool] = windows
        evaluation_means[pool] = {"domains": means, "macro": statistics.mean(means.values())}

    positions = config["steps"] * config["batch"] * config["seq"]
    record = {
        **expected,
        "warmup_loss": warmup,
        "training_loss": losses,
        "timing_seconds": timings,
        "memory": memory,
        "training_positions": positions,
        "train_positions_per_second": positions / timings["train"],
        "evaluation": evaluation,
        "evaluation_mean_bpc": evaluation_means,
        "weight_sha256": weight_hashes,
        "checkpoint": None,
    }
    return record, model


def needs_checkpoint(expected):
    return expected["mode"] == "formal" and expected["seed"] == SEEDS[0]


def checkpoint_name(record):
    digest = record["weight_sha256"]["before_eval"]
    return f"s{record['seed']}_d{record['shared_depth']}_{digest}.pt"


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_checkpoint(torch, path, weight_digest):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state_digest(state) != weight_digest:
        raise ValueError(f"{path}: checkpoint state digest mismatch")


def save_checkpoint(torch, record, model):
    path = HERE / "checkpoints" / checkpoint_name(record)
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
    verify_checkpoint(torch, path, record["weight_sha256"]["before_eval"])
    return {"path": path.relative_to(HERE).as_posix(), "sha256": file_digest(path)}


def validate_record(record, expected):
    dynamic = {
        "warmup_loss", "training_loss", "timing_seconds", "memory", "evaluation",
        "evaluation_mean_bpc", "training_positions", "train_positions_per_second",
        "weight_sha256", "checkpoint",
    }
    if not isinstance(record, dict) or record.keys() != expected.keys() | dynamic:
        raise ValueError("incorrect result fields")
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
            raise ValueError(f"invalid length of {field}")
        for item, step in zip(curve, steps):
            task = (step - 1) % len(r2.DOMAINS) if step > 0 else 0
            if (not isinstance(item, dict) or item.keys() != {"step", "domain", "loss"}
                    or type(item["step"]) is not int or item["step"] != step
                    or item["domain"] != r2.DOMAINS[task] or not numeric(item["loss"])):
                raise ValueError(f"invalid {field} entry at step {step}")

    timings, memory = record["timing_seconds"], record["memory"]
    if any(not isinstance(value, dict) or set(value) != set(PHASES) for value in (timings, memory)):
        raise ValueError("invalid timing or memory phases")
    for phase in PHASES:
        duration, peak = timings[phase], memory[phase]
        if not numeric(duration) or duration == 0:
            raise ValueError(f"invalid duration for {phase}")
        if not isinstance(peak, dict) or peak.keys() != {"peak_allocated_bytes", "peak_reserved_bytes"}:
            raise ValueError(f"invalid memory fields for {phase}")
        allocated, reserved = peak["peak_allocated_bytes"], peak["peak_reserved_bytes"]
        minimum = 0 if expected["mode"] == "cpu-test" else expected["params"]["storage_bytes_fp32"]
        if type(allocated) is not int or type(reserved) is not int or not minimum <= allocated <= reserved:
            raise ValueError(f"invalid memory peaks for {phase}")

    positions = config["steps"] * config["batch"] * config["seq"]
    speed = record["train_positions_per_second"]
    if (type(record["training_positions"]) is not int or record["training_positions"] != positions
            or not numeric(speed) or not math.isclose(speed, positions / timings["train"], rel_tol=1e-12)):
        raise ValueError("invalid position count or train throughput")

    evaluation, means = record["evaluation"], record["evaluation_mean_bpc"]
    if any(not isinstance(value, dict) or set(value) != set(POOLS) for value in (evaluation, means)):
        raise ValueError("invalid evaluation pools")
    for pool in POOLS:
        windows, summary = evaluation[pool], means[pool]
        if not isinstance(summary, dict) or summary.keys() != {"domains", "macro"}:
            raise ValueError(f"invalid summary for {pool}")
        domains = summary["domains"]
        if any(not isinstance(value, dict) or set(value) != set(r2.DOMAINS) for value in (windows, domains)):
            raise ValueError(f"invalid evaluation domains for {pool}")
        for domain, values in windows.items():
            mean = domains[domain]
            if (not isinstance(values, list) or len(values) != config["windows_per_domain"]
                    or not all(map(numeric, values)) or not numeric(mean)
                    or not math.isclose(mean, statistics.mean(values), rel_tol=2e-6, abs_tol=1e-7)):
                raise ValueError(f"invalid window BPC for {pool}/{domain}")
        if not numeric(summary["macro"]) or not math.isclose(
            summary["macro"], statistics.mean(domains.values()), rel_tol=1e-12,
        ):
            raise ValueError(f"invalid macro BPC for {pool}")

    hashes = record["weight_sha256"]
    if (not isinstance(hashes, dict) or hashes.keys() != {"initial", "before_eval", "after_old", "after_new"}
            or any(not isinstance(value, str) or HASH.fullmatch(value) is None for value in hashes.values())
            or not hashes["before_eval"] == hashes["after_old"] == hashes["after_new"]):
        raise ValueError("invalid or inconsistent state digests")
    checkpoint = record["checkpoint"]
    if needs_checkpoint(expected):
        if (not isinstance(checkpoint, dict) or checkpoint.keys() != {"path", "sha256"}
                or checkpoint["path"] != f"checkpoints/{checkpoint_name(record)}"
                or not isinstance(checkpoint["sha256"], str) or HASH.fullmatch(checkpoint["sha256"]) is None):
            raise ValueError("missing or invalid checkpoint metadata")
    elif checkpoint is not None:
        raise ValueError("unexpected checkpoint")


def read_result(torch, path, expected):
    try:
        record = r2.read_json(path.read_bytes())
        validate_record(record, expected)
        checkpoint = record["checkpoint"]
        if checkpoint is not None:
            weight_path = HERE / checkpoint["path"]
            if file_digest(weight_path) != checkpoint["sha256"]:
                raise ValueError("checkpoint file digest mismatch")
            verify_checkpoint(torch, weight_path, record["weight_sha256"]["before_eval"])
    except Exception as error:
        raise ValueError(f"{path}: {error}") from error


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--shared", type=int, choices=r2.SHARED)
    parser.add_argument("--smoke", action="store_true", help="train and evaluate both full-size models briefly")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--min-free-gib", type=float, default=5.0)
    args = parser.parse_args(argv)
    if (args.seed is None) != (args.shared is None) or (args.smoke and args.seed is not None):
        parser.error("--seed and --shared must be selected together and only for a formal run")
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    if not r2.is_nonnegative_number(args.min_free_gib):
        parser.error("--min-free-gib must be finite and nonnegative")
    return args


def record_failure(error, args, context):
    path = HERE / "logs" / "failures.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(),
        "args": args,
        **context,
        "exception": type(error).__name__,
        "message": str(error),
    }
    with path.open("ab", buffering=0) as stream:
        stream.write((json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
        os.fsync(stream.fileno())


def execute(args, context):
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import torch

    torch.set_num_threads(args.cpu_threads)
    mode = "smoke" if args.smoke else "formal"
    context.update(mode=mode, phase="setup")
    all_runs = run_order(args.smoke)
    selected = all_runs if args.seed is None else [(args.seed, args.shared)]
    out = HERE / "results" / ("lm_smoke" if args.smoke else "lm")
    cfg = r2.configuration(mode, selected[0][1])
    module, source_info = r2.pinned_model(r2.SOURCE)
    raw, input_info = load_inputs(cfg)
    provenance = {
        **source_info,
        **input_info,
        "r2_trainer_sha256": source_info["trainer_sha256"],
        "trainer_sha256": r2.sha256(Path(__file__).read_bytes()),
    }
    device, environment = r2.cuda_environment(torch)
    allowed = {r2.result_name(*run): run for run in all_runs}
    completed = set()
    context["phase"] = "resume_validation"
    for path in sorted(out.glob("*.json")):
        context["file"] = path.name
        if path.name not in allowed:
            raise ValueError(f"unexpected result file: {path}")
        run = allowed[path.name]
        _, expected = expected_record(torch, module, mode, *run, provenance, environment)
        read_result(torch, path, expected)
        completed.add(run)

    for seed, shared in selected:
        path = out / r2.result_name(seed, shared)
        if (seed, shared) in completed:
            print(f"Verified existing {path.name}", flush=True)
            continue
        context.update(seed=seed, shared_depth=shared, file=path.name, phase="preflight")
        free, _ = torch.cuda.mem_get_info(device)
        if free < args.min_free_gib * 1024**3:
            raise RuntimeError(f"CUDA has {free / 1024**3:.2f} GiB free before {path.name}")
        plan, expected = expected_record(torch, module, mode, seed, shared, provenance, environment)
        print(f"Training {mode} seed={seed} shared={shared}", flush=True)
        context["phase"] = "train_evaluate"
        record, model = train_and_evaluate(torch, module, raw, plan, expected, device)
        if needs_checkpoint(expected):
            context["phase"] = "checkpoint"
            record["checkpoint"] = save_checkpoint(torch, record, model)
        del model
        context["phase"] = "publish"
        validate_record(record, expected)
        try:
            r2.atomic_json(path, record)
        except FileExistsError:
            read_result(torch, path, expected)
            print(f"Verified concurrently completed {path.name}", flush=True)
        else:
            summary = record["evaluation_mean_bpc"]
            print(f"Saved {path.name} old={summary['old']['macro']:.6f} new={summary['new']['macro']:.6f} "
                  f"train={record['timing_seconds']['train']:.2f}s", flush=True)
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
        record_failure(error, argv, context)
        if isinstance(error, SystemExit):
            raise
        print(f"Training stopped: {error}", file=sys.stderr)
        return 130 if isinstance(error, KeyboardInterrupt) else 1


if __name__ == "__main__":
    raise SystemExit(main())
