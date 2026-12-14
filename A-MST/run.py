"""运行 A-MST 的第一轮复现脚本与单元测试。"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
ARCHIVE = Path(".audit/source.zip")
STANDARD = ("accounting", "imdt_check", "dynamics", "sharing", "evidence")
TORCH = ("check_upstream", "micro_sgd")


def run_all(root, archive, torch):
    scripts = STANDARD + (TORCH if torch else ())
    commands = [
        [f"experiments/{name}.py", *(["--archive", str(ARCHIVE)] if name == "evidence" and archive else [])]
        for name in scripts
    ]
    commands.append(["-m", "unittest", "discover", "-s", "tests"])
    for args in commands:
        print(f"运行 {' '.join(args)}", flush=True)
        subprocess.run([sys.executable, "-B", *args], cwd=root, check=True)


def verify(root, archive, torch):
    with TemporaryDirectory(prefix="amst-verify-") as directory:
        clean = Path(directory)
        print(f"在干净副本复跑 {clean}", flush=True)
        for folder in ("experiments", "tests", "data"):
            ignored = ["__pycache__", "*.pyc"]
            if archive and folder == "data":
                ignored.append("final_rows.json")
            shutil.copytree(root / folder, clean / folder, ignore=shutil.ignore_patterns(*ignored))
        if archive or torch:
            target = clean / ARCHIVE
            target.parent.mkdir()
            try:
                target.hardlink_to(root / ARCHIVE)
            except OSError:
                shutil.copy2(root / ARCHIVE, target)
        run_all(clean, archive, torch)

        results = {Path(f"results/{name}.json") for name in ("accounting", "imdt", "dynamics", "sharing", "evidence")}
        if torch:
            results.update(Path(f"results/{name}.json") for name in TORCH)
        paths = results | {Path("data/final_rows.json")}
        paths.update(path.relative_to(base) for base in (root, clean) for path in (base / "data").rglob("*.json"))
        paths.update(path.relative_to(clean) for path in (clean / "results").rglob("*.json"))
        mismatches = []
        for relative in sorted(paths):
            try:
                reference = json.loads((root / relative).read_text(encoding="utf-8"))
                rerun = json.loads((clean / relative).read_text(encoding="utf-8"))
                if reference != rerun:
                    mismatches.append(str(relative))
            except (OSError, ValueError) as error:
                mismatches.append(f"{relative}（{error}）")
        if mismatches:
            raise ValueError("JSON 复跑核对失败：\n" + "\n".join(mismatches))
        print(f"干净副本的 {len(paths)} 个 JSON 内容一致")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="store_true", help="使用本目录的 .audit/source.zip 复核归档证据")
    parser.add_argument("--torch", action="store_true", help="加跑上游源码核验和微型 SGD 实验，需要 PyTorch 2.9.1 与 .audit/source.zip")
    parser.add_argument("--verify", action="store_true", help="在临时干净副本复跑并核对 JSON 内容")
    options = parser.parse_args()
    if (options.archive or options.torch) and not (ROOT / ARCHIVE).is_file():
        parser.error(f"缺少必需的归档 {ARCHIVE}")
    try:
        if options.verify:
            verify(ROOT, options.archive, options.torch)
        else:
            run_all(ROOT, options.archive, options.torch)
    except subprocess.CalledProcessError as error:
        print(f"步骤失败（退出码 {error.returncode}）：{' '.join(error.cmd[2:])}", file=sys.stderr)
        return error.returncode or 1
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
