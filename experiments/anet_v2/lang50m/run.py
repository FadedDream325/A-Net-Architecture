"""Run the 50M char-level pilot for three architectures."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from itertools import accumulate
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.anet_v2.lang50m.model import (
    ANetLM,
    SharedBackboneLM,
    SharedDepthANetLM,
    TransformerLM,
    parameter_counts,
)

DATA = Path(__file__).resolve().parent / "data"


def load_bytes() -> dict[str, bytes]:
    text = (DATA / "shakespeare.txt").read_bytes()
    code_files = sorted(DATA.glob("*.py"))
    code = b"\n".join(p.read_bytes() for p in code_files)
    math_text = (DATA / "math.txt").read_bytes()
    return {"text": text, "code": code, "math": math_text}


def repeat_to(data: bytes, n: int) -> bytes:
    if not data:
        raise ValueError("empty corpus")
    reps = (n + len(data) - 1) // len(data)
    return (data * reps)[:n]


def load_code_holdout(names: list[str]) -> tuple[bytes, dict[str, bytes]]:
    files = {path.name: path for path in sorted(DATA.glob("*.py"))}
    if not names or len(names) != len(set(names)) or not set(names) < files.keys():
        raise ValueError("code holdout must contain distinct corpus files and leave training files")
    train = b"\n".join(path.read_bytes() for name, path in files.items() if name not in names)
    return train, {name: files[name].read_bytes() for name in sorted(names)}


def make_tasks(
    chars_per_task: int, *, code_file_split: bool = False, code_holdout: tuple[bytes, bytes] | None = None,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    train_size = int(chars_per_task * 0.9)
    val_size = chars_per_task - train_size
    out = {}
    for name, data in load_bytes().items():
        if len(data) < 2:
            raise ValueError(f"{name} corpus needs at least two bytes for a train/validation split")
        # Split raw bytes before repeating, so neither split can repeat the other slice.
        cut = len(data) * 9 // 10
        train_end = cut
        if name == "code" and code_file_split:
            code_files = sorted(DATA.glob("*.py"))
            file_starts = list(accumulate(path.stat().st_size + 1 for path in code_files[:-1]))
            if not file_starts:
                raise ValueError("code file split requires at least two source files")
            cut = min(file_starts, key=lambda start: abs(start - cut))
            train_end = cut - 1  # Leave out the newline joining the two files.
        train_source, val_source = data[:train_end], data[cut:]
        if name == "code" and code_holdout is not None:
            train_source, val_source = code_holdout
        train = repeat_to(train_source, train_size)
        val = repeat_to(val_source, val_size)
        out[name] = (
            torch.tensor(list(train), dtype=torch.uint8),
            torch.tensor(list(val), dtype=torch.uint8),
        )
    return out


def get_batch(
    split: torch.Tensor, batch: int, seq: int, device, *, generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = split.numel() - seq - 1
    starts = torch.randint(0, n, (batch,), generator=generator)
    x = torch.stack([split[s : s + seq] for s in starts]).long()
    y = torch.stack([split[s + 1 : s + 1 + seq] for s in starts]).long()
    return x.to(device), y.to(device)


def validation_bpc(model, val, task_id, device, seq, batches, generator) -> float:
    total = 0.0
    for _ in range(batches):
        x, y = get_batch(val, 8, seq, device, generator=generator)
        logits = model(x, task_id)
        loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        total += float(loss)
    return total / batches / math.log(2)


@torch.no_grad()
def evaluate(model, tasks, device, seq: int, batches: int = 20, *, seed: int | None = None) -> dict:
    model.eval()
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    out = {
        name: validation_bpc(model, val, task_id, device, seq, batches, generator)
        for task_id, (name, (_train, val)) in enumerate(tasks.items())
    }
    model.train()
    return out


@torch.no_grad()
def evaluate_code_files(model, files, device, seq) -> dict:
    model.eval()
    return {
        name: validation_bpc(model, torch.tensor(list(raw), dtype=torch.uint8), 1, device, seq, 20,
                             torch.Generator().manual_seed(0))
        for name, raw in files.items()
    }


@torch.no_grad()
def benchmark(model, device, seq: int, batch: int, repeats: int = 20) -> dict:
    model.eval()
    x = torch.randint(0, 256, (batch, seq), device=device)
    for _ in range(5):
        model(x, 0)
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    with torch.inference_mode():
        for i in range(repeats):
            starts[i].record()
            model(x, 0)
            ends[i].record()
    torch.cuda.synchronize()
    samples = [s.elapsed_time(e) * 1000 for s, e in zip(starts, ends)]
    return {
        "batch": batch,
        "p50_us": statistics.median(samples),
        "p95_us": sorted(samples)[int(0.95 * (len(samples) - 1))],
        "samples_s": batch * repeats / (sum(samples) / 1e6),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    p.add_argument("--archs", nargs="+", default=["transformer", "shared", "anet"])
    p.add_argument("--shared-blocks", type=int, choices=(4, 6, 8, 10), default=8)
    p.add_argument("--workflow-map", type=int, nargs=3, default=(0, 1, 0),
                   metavar=("TEXT", "CODE", "MATH"))
    p.add_argument("--task-embedding", action="store_true")
    p.add_argument("--chars-per-task", type=int, default=1_500_000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seq", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval-steps", type=int, nargs="+", default=(),
                   help="Record BPC on fixed validation windows at these steps, excluding warmup.")
    p.add_argument("--paired-batches", action="store_true",
                   help="Pair training batches by run seed and fix validation windows across runs.")
    code_split = p.add_mutually_exclusive_group()
    code_split.add_argument("--code-file-split", action="store_true",
                            help="Split the code domain at the file boundary nearest 90%%.")
    code_split.add_argument("--heldout-code-files", nargs="+", metavar="FILE",
                            help="Exclude named code files from training and report each file's BPC.")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = p.parse_args()
    if args.quick:
        args.steps = 40
        args.seeds = [2026]
        args.chars_per_task = 200_000
        args.batch = 8
    if any(step < 1 or step > args.steps for step in args.eval_steps):
        p.error("--eval-steps must be between 1 and --steps")
    eval_steps = set(args.eval_steps) - {args.steps}
    validation_seed = 0 if args.eval_steps or args.paired_batches else None
    eval_batches = 10 if args.quick else 20
    workflows = len(set(args.workflow_map))
    if set(args.workflow_map) != set(range(workflows)):
        p.error("--workflow-map must use contiguous workflow IDs starting at 0")
    heldout_files = {}
    holdout_sources = None
    if args.heldout_code_files:
        try:
            code_train, heldout_files = load_code_holdout(args.heldout_code_files)
        except ValueError as exc:
            p.error(str(exc))
        if any(len(raw) <= args.seq + 1 for raw in heldout_files.values()):
            p.error("each held-out file must contain enough bytes for the sequence length")
        holdout_sources = code_train, b"\n".join(heldout_files.values())

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device("cuda")
    torch.cuda.init()
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    random.seed(0)
    tasks = make_tasks(args.chars_per_task, code_file_split=args.code_file_split, code_holdout=holdout_sources)
    print("corpora", {k: (v[0].numel(), v[1].numel()) for k, v in tasks.items()}, flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw = args.out_dir / "raw_runs.jsonl"

    for arch in args.archs:
        for seed in args.seeds:
            torch.manual_seed(seed)
            if arch == "transformer":
                model = TransformerLM()
            elif arch == "transformer37":
                # 12 layers: unique/active ~37.50M, matching A-Net's active count.
                model = TransformerLM(layers=12)
            elif arch == "anet_shared_depth":
                model = SharedDepthANetLM(
                    shared_blocks=args.shared_blocks, own_blocks=12 - args.shared_blocks,
                    workflows=workflows, workflow_map=tuple(args.workflow_map),
                    task_embedding=args.task_embedding,
                )
            elif arch == "shared":
                model = SharedBackboneLM()
            elif arch == "anet":
                model = ANetLM()
            else:
                raise KeyError(arch)
            model.to(device)
            stats = parameter_counts(model)
            print(arch, seed, stats["unique_trainable"], f"{stats['unique_trainable']/1e6:.2f}M", flush=True)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
            train_generator = torch.Generator().manual_seed(seed) if args.paired_batches else None
            model.train()
            # Warmup: exclude first-kernel/allocator effects from the timing.
            for _ in range(2):
                warm_x, warm_y = get_batch(
                    tasks["text"][0], args.batch, args.seq, device, generator=train_generator,
                )
                opt.zero_grad(set_to_none=True)
                warm_logits = model(warm_x, 0)
                warm_loss = F.cross_entropy(warm_logits.reshape(-1, 256), warm_y.reshape(-1))
                warm_loss.backward()
                opt.step()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            losses = []
            curve = []
            eval_seconds = 0.0
            train_peak = 0
            run_peak = 0
            for step in range(args.steps):
                names = list(tasks)
                task_id = step % 3
                name = names[task_id]
                train = tasks[name][0]
                x, y = get_batch(train, args.batch, args.seq, device, generator=train_generator)
                opt.zero_grad(set_to_none=True)
                logits = model(x, task_id)
                loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(float(loss.detach()))
                if step + 1 in eval_steps:
                    train_peak = max(train_peak, torch.cuda.max_memory_allocated())
                    eval_start = time.perf_counter()
                    bpc = evaluate(model, tasks, device, args.seq, batches=eval_batches, seed=validation_seed)
                    eval_seconds += time.perf_counter() - eval_start
                    run_peak = max(run_peak, torch.cuda.max_memory_allocated())
                    torch.cuda.reset_peak_memory_stats()
                    curve.append({"step": step + 1, "bits_per_byte": bpc})
            torch.cuda.synchronize()
            train_s = time.perf_counter() - start - eval_seconds
            train_peak = max(train_peak, torch.cuda.max_memory_allocated())
            bpc = evaluate(model, tasks, device, args.seq, batches=eval_batches, seed=validation_seed)
            lat1 = benchmark(model, device, args.seq, 1)
            latb = benchmark(model, device, args.seq, args.batch)
            rec = {
                "arch": arch,
                "seed": seed,
                "params": stats,
                "steps": args.steps,
                "batch": args.batch,
                "seq": args.seq,
                "chars_per_task": args.chars_per_task,
                "lr": args.lr,
                "warmup_updates": 2,
                "train_seconds": train_s,
                "train_peak_allocated_bytes": train_peak,
                "train_loss_last": losses[-1] if losses else None,
                "bits_per_byte": bpc,
                "bits_per_byte_mean": statistics.mean(bpc.values()),
                "latency_batch1": lat1,
                "latency_batch": latb,
                "peak_allocated_bytes": max(run_peak, torch.cuda.max_memory_allocated()),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            }
            if arch == "anet_shared_depth":
                rec["shared_depth_config"] = {
                    "shared_blocks": args.shared_blocks,
                    "private_blocks": 12 - args.shared_blocks,
                    "workflow_map": args.workflow_map,
                    "task_embedding": args.task_embedding,
                }
            if args.eval_steps:
                rec["bpc_curve"] = curve + [{"step": args.steps, "bits_per_byte": bpc}]
            if args.paired_batches:
                rec["train_batch_seed"] = seed
            if validation_seed is not None:
                rec["validation_batch_seed"] = validation_seed
            if args.code_file_split:
                rec["code_split"] = "file"
            if holdout_sources is not None:
                rec["code_split"] = "named_files"
                rec["code_training_source_sha256"] = hashlib.sha256(code_train).hexdigest()
                rec["heldout_code_sha256"] = {
                    name: hashlib.sha256(raw).hexdigest() for name, raw in heldout_files.items()
                }
                rec["heldout_code_bpc"] = evaluate_code_files(model, heldout_files, device, args.seq)
            with open(raw, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
            print(arch, seed, "bpc", {k: round(v, 4) for k, v in bpc.items()},
                  "train_s", round(train_s, 1), "peakGB", round(rec["peak_allocated_bytes"] / 1024**3, 2), flush=True)
            del model
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
