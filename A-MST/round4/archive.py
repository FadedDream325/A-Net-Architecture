"""冻结 R3–R4 交付归档、历史索引，并从临时副本复算。"""

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = "A-MST_R3-R4_COMPLETE.zip"
INDEX = "round4/HISTORY_INDEX.md"
CHECKSUMS = "PACKAGE_SHA256.txt"
HISTORY = {
    "A-MST_R1_20261214.zip": "064aa5fefcf83e7cdd026da97c901106be9d13546d7d09151804f4b45c3cf003",
    "A-MST_R2_20261214.zip": "f6acd1b395e0b021b563c7e810398f3a73b429d5c38a1cce3e7687abddfa0133",
}
SOURCE = ".audit/source.zip"
SOURCE_SHA = "4699cdb7a2ef2612df0284fd16222f583949f65e11bbc003a215c83f061e146b"
DOMAINS = ("text", "code", "math")
R2_INPUTS = (
    "round2/analyze_lm.py", "round2/prepare_data.py", "round2/train_pair.py", "round2/data/manifest.json",
    *(f"round2/data/{split}_{d}.bin" for split in ("train", "eval") for d in DOMAINS),
)
ROOT_DOCS = tuple(f"A-MST_{name}.md" for name in (
    "MASTER_REPORT", "EXPERIMENT_REGISTER", "PROOF_REGISTER", "OPEN_PROBLEMS", "PROGRESS", "NOTATION",
))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def member_digest(archive, name):
    with archive.open(name) as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def history_inputs(root):
    for name, sha in HISTORY.items():
        require(digest(root / name) == sha, f"历史归档指纹不符：{name}")
    r1, r2 = HISTORY
    with ZipFile(root / r1) as archive:
        require(member_digest(archive, f"A-MST/{SOURCE}") == SOURCE_SHA, "R1 固定源码不符")
    with ZipFile(root / r2) as archive:
        require(member_digest(archive, f"A-MST/{SOURCE}") == SOURCE_SHA, "R2 固定源码不符")
        files = {SOURCE: SOURCE_SHA,
                 **{name: member_digest(archive, f"A-MST/{name}") for name in R2_INPUTS}}
    for name, sha in files.items():
        path = root / name
        if path.exists():
            require(digest(path) == sha, f"已解压历史依赖与原归档不符：{name}")
    return files


def index_content(files):
    line = [
        "# R3–R4 历史依赖索引", "",
        "本交付从下列历史归档读取已冻结的源码、数据和校验逻辑。路径均相对于项目根目录。",
        "", "| 历史归档 | SHA-256 |", "|---|---|",
        *(f"| `{name}` | `{sha}` |" for name, sha in HISTORY.items()),
        "", "以下依赖在历史 ZIP 内均有 `A-MST/` 前缀。合并目录时按下表的根相对路径放置。",
        "固定源码从 R1 或 R2 归档取用，两份内嵌 ZIP 的 SHA-256 相同。其余依赖取自 R2。",
        "", "| 解压后根相对路径 | SHA-256 |", "|---|---|",
        *(f"| `{name}` | `{sha}` |" for name, sha in files.items()),
        "",
        "## 复算", "",
        "第一种 Python 环境需要 PyTorch 和 NumPy，用于数据字节重建、原始采样核对及 R3 复算。"
        "可用 CPU，历史 PyTorch 2.14.1+cpu 与正式 PyTorch 2.9.1+cu130 已通过 R3 窗口复核。",
        "第二种 Python 环境需要 NumPy 和 SciPy，用于 R4 非线性拟合和统计。若同一个解释器具备全部依赖，可省略 `--fit-python`。",
        "", "```powershell",
        'python -B round4/run.py --stage verify --portable --fit-python "C:/path/to/statistics/python.exe"',
        'python -B round4/archive.py --check-portable --fit-python "C:/path/to/statistics/python.exe"',
        "```", "",
        "便携核验从双池冻结窗口和逐次 JSON 记录复算统计，跳过本地模型权重二进制核验。"
        "在保留正式权重检查点的原工作区，可去掉统一入口的 `--portable` 参数进行完整核验。",
        "归档检查先验证交付 ZIP 的独立 SHA-256、内部路径、CRC 和内容 SHA-256，"
        "然后在临时目录给分析工具提供上述历史依赖并运行便携核验。",
        "",
    ]
    return "\n".join(line).encode("utf-8")


def no_overwrite(staged, output):
    try:
        os.link(staged, output)
    except FileExistsError:
        require(digest(staged) == digest(output), f"已有不同内容，拒绝覆盖：{output}")


def write_frozen(output, content):
    if output.exists():
        require(output.read_bytes() == content, f"已有不同内容，拒绝覆盖：{output}")
        return
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as file:
        staged = Path(file.name)
        file.write(content)
    try:
        no_overwrite(staged, output)
    finally:
        staged.unlink()


def validate_formal(root):
    plan = json.loads((root / "round4/design.json").read_bytes())
    expected = {"fit": set(), "equal": set(), "holdout": set()}
    for cell in plan["cells"]:
        width, m, arch = (cell[k] for k in ("width", "windows_per_domain_train", "architecture"))
        expected[cell["phase"]].update(f"s{s}_d{width}_m{m}_{arch}.json" for s in plan["seeds"])
    require({phase: len(names) for phase, names in expected.items()} == {"fit": 105, "equal": 3, "holdout": 15},
            "R4 设计的正式结果数量不符")
    expected_lm = {f"s{s}_d{d}.json" for s in range(2071, 2081) for d in (8, 10)}
    groups = {
        "round3/results/lm": expected_lm,
        "round3/results/lm_smoke": {f"s2081_d{d}.json" for d in (8, 10)},
        "round4/results/smoke": {"s2191_d512_m1024_a12.json", "s2191_d768_m1024_a6.json", "s2191_d768_m1024_T.json"},
        **{f"round4/results/{phase}": names for phase, names in expected.items()},
    }
    for folder, names in groups.items():
        actual = {p.name for p in (root / folder).glob("*.json")}
        require(actual == names, f"{folder} 记录集合不符，缺少 {len(names - actual)}，多出 {len(actual - names)}")
    for name in ("round3/results/did.json", "round4/results/predictions.json",
                 "round4/results/predictions.sha256", "round4/results/scaling_evaluation.json",
                 "round4/results/comparison.json", "round3/A-MST_R3_REPORT.md", "round4/A-MST_R4_REPORT.md",
                 "round3/DID_RESULTS.md", "round4/SCALING_RESULTS.md", "round4/COMPARISONS.md"):
        require((root / name).is_file(), f"交付文件缺失：{name}")


def selected_files(root):
    validate_formal(root)
    selected = [root / name for name in ROOT_DOCS]
    for phase in ("round3", "round4"):
        folder = root / phase
        selected.extend(p for p in folder.iterdir()
                        if p.is_file() and (p.suffix in (".py", ".md", ".sha256") or p.name == "design.json"))
        for subdir, suffixes in (("results", {".json", ".sha256"}), ("logs", {".txt", ".jsonl"})):
            selected.extend(p for p in (folder / subdir).rglob("*") if p.is_file() and p.suffix in suffixes)
        description = folder / "data/manifest.json"
        files = json.loads(description.read_bytes())["files"]
        sizes = ({f"eval_{d}.bin": 160 * 129 for d in DOMAINS} if phase == "round3" else
                 {f"m{m}_{d}.bin": m * 129 for m in (1024, 2048, 3072) for d in DOMAINS})
        require(files.keys() == sizes.keys(), f"{phase} 窗口清单文件集合不符")
        selected.append(description)
        for name, size in sizes.items():
            path = description.parent / name
            require(path.stat().st_size == size and digest(path) == files[name], f"窗口大小或哈希不符：{path}")
            selected.append(path)
    files = {}
    for path in sorted(selected):
        name = path.relative_to(root).as_posix()
        require(path.is_file() and path.resolve().is_relative_to(root) and not path.is_symlink(),
                f"交付路径无效：{name}")
        require(safe_path(name), f"交付路径不受支持：{name}")
        files[name] = digest(path)
    require(INDEX in files and len(files) == len({name.casefold() for name in files}), "索引缺失或路径大小写冲突")
    return files


def safe_path(name):
    return all(re.fullmatch(r"[A-Za-z0-9_.-]+", part) and part not in (".", "..")
               and not part.endswith(".") and not re.fullmatch(
                   r"(?i:CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])", part.split(".")[0])
               for part in name.split("/"))


def checksum_lines(files):
    return "".join(f"{sha}  {name}\n" for name, sha in sorted(files.items())).encode("ascii")


def read_package(archive):
    infos = archive.infolist()
    names = {entry.filename for entry in infos}
    require(len(infos) == len({name.casefold() for name in names}) and CHECKSUMS in names
            and all(safe_path(info.filename) and stat.S_IFMT(info.external_attr >> 16) in (0, stat.S_IFREG)
                    for info in infos), "交付 ZIP 有重复、无效或非普通文件路径")
    raw = archive.read(CHECKSUMS)
    fields = [line.split("  ", 1) for line in raw.decode("ascii").splitlines()]
    require(all(len(row) == 2 and re.fullmatch(r"[0-9a-f]{64}", row[0]) for row in fields), "内部校验表格式不符")
    files = {name: sha for sha, name in fields}
    require(len(files) == len(fields) and set(files) == names - {CHECKSUMS}
            and checksum_lines(files) == raw, "内部校验表与 ZIP 文件集合不符")
    for name, sha in files.items():
        require(member_digest(archive, name) == sha, f"交付 ZIP 内容哈希不符：{name}")
    return files


def package(root):
    files = selected_files(root)
    final = root / ARCHIVE
    sidecar = final.with_suffix(".zip.sha256")
    if final.exists():
        with ZipFile(final) as archive:
            require(read_package(archive) == files, "已有归档内容与本次交付文件不同")
        write_frozen(sidecar, checksum_lines({ARCHIVE: digest(final)}))
        return
    with tempfile.TemporaryDirectory(prefix=".amst-package-", dir=root) as temporary:
        staged = Path(temporary) / ARCHIVE
        with ZipFile(staged, "x", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for name in files:
                archive.write(root / name, name)
            archive.writestr(CHECKSUMS, checksum_lines(files))
        with ZipFile(staged) as archive:
            require(read_package(archive) == files, "压缩后的内容与读取时不同")
        checksum = checksum_lines({ARCHIVE: digest(staged)})
        if sidecar.exists():
            require(sidecar.read_bytes() == checksum, "已有归档哈希文件的内容不同")
        no_overwrite(staged, final)
        write_frozen(sidecar, checksum)


def check_portable(root, history, fit_python):
    final = root / ARCHIVE
    require(final.with_suffix(".zip.sha256").read_bytes() == checksum_lines({ARCHIVE: digest(final)}),
            "交付 ZIP 外部 SHA-256 不符")
    stats = shutil.which(fit_python) if fit_python else sys.executable
    require(stats, f"统计 Python 不可执行：{fit_python}")
    with tempfile.TemporaryDirectory(prefix=".amst-verify-", dir=root) as temporary:
        workspace = Path(temporary)
        with ZipFile(final) as archive:
            archived = read_package(archive)
            for name in archived:
                destination = workspace / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as src, destination.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
        require(selected_files(workspace) == archived, "解包后的文件内容或范围与内部校验表不符")
        require((workspace / INDEX).read_bytes() == index_content(history), "归档内历史索引不符")
        with ZipFile(root / tuple(HISTORY)[1]) as archive:
            for name, sha in history.items():
                destination = workspace / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                if (root / name).is_file():
                    os.link(root / name, destination)
                else:
                    with archive.open(f"A-MST/{name}") as src, destination.open("xb") as dst:
                        shutil.copyfileobj(src, dst)
                require(digest(destination) == sha, f"复算用历史依赖不符：{name}")
        subprocess.run([sys.executable, "-B", "round4/run.py", "--stage", "verify", "--portable",
                        "--fit-python", str(Path(stats).resolve())], cwd=workspace, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--index", action="store_true", help="生成历史索引或只读核验已有索引")
    actions.add_argument("--check-portable", action="store_true", help="从正式 ZIP 临时解包并复算")
    parser.add_argument("--fit-python", help="便携复算使用的 NumPy/SciPy Python")
    args = parser.parse_args()
    if args.fit_python and not args.check_portable:
        parser.error("--fit-python 需与 --check-portable 一起使用")
    try:
        history = history_inputs(ROOT)
        if args.check_portable:
            check_portable(ROOT, history, args.fit_python)
            print("交付 ZIP 便携复算通过")
        else:
            write_frozen(ROOT / INDEX, index_content(history))
            if args.index:
                print("历史索引已生成或核验通过")
            else:
                package(ROOT)
                print(f"完整研究归档已核验：{ARCHIVE}")
    except (ValueError, KeyError, OSError, BadZipFile, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
