"""Run or verify the registered R3/R4 research pipeline."""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def commands(args):
    gpu = [sys.executable, "-B"]
    stats = [args.fit_python or sys.executable, "-B"]
    resource = ["--min-free-gib", str(args.min_free_gib)]
    portable = ["--portable"] if args.portable else []
    if args.stage == "verify":
        yield [*gpu, "round3/prepare_data.py", "--verify"]
        yield [*gpu, "round4/prepare_data.py", "--verify"]
        yield [*gpu, "round3/analyze.py", "--verify", *portable]
        yield [*stats, "round4/fit_scaling.py", "--verify", *portable]
        yield [*stats, "round4/compare.py", "--verify", *portable]
        return
    if args.stage in ("all", "r3"):
        yield [*gpu, "round3/prepare_data.py"]
        yield [*gpu, "round3/train_eval.py", "--smoke", *resource]
        yield [*gpu, "round3/train_eval.py", *resource]
        yield [*gpu, "round3/analyze.py"]
    if args.stage in ("all", "r4"):
        yield [*gpu, "round4/prepare_data.py"]
        yield [*gpu, "round4/train_scaling.py", "--write-design"]
        yield [*gpu, "round4/train_scaling.py", "--smoke", *resource]
        yield [*gpu, "round4/train_scaling.py", "--phase", "fit", *resource]
        yield [*gpu, "round4/train_scaling.py", "--phase", "equal", *resource]
        yield [*stats, "round4/fit_scaling.py", "--predict"]
        yield [*gpu, "round4/train_scaling.py", "--phase", "holdout", *resource]
        yield [*stats, "round4/fit_scaling.py", "--evaluate"]
        yield [*stats, "round4/compare.py"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "r3", "r4", "verify"), default="verify")
    parser.add_argument("--fit-python", help="Python executable with NumPy/SciPy")
    parser.add_argument("--min-free-gib", type=float, default=5.0)
    parser.add_argument("--portable", action="store_true", help="skip large checkpoint binaries during verification")
    args = parser.parse_args(argv)
    if args.portable and args.stage != "verify":
        parser.error("--portable is only available with --stage verify")
    if not math.isfinite(args.min_free_gib) or args.min_free_gib < 0:
        parser.error("--min-free-gib must be finite and nonnegative")
    for command in commands(args):
        print(subprocess.list2cmdline(command), flush=True)
        result = subprocess.run(command, cwd=ROOT)
        if result.returncode:
            return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
