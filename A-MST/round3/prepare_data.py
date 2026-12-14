"""复建第一轮 900 步验证池并核验第二轮冻结数据。"""

import argparse
import ast
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import accumulate, combinations
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import torch


ROOT = Path(__file__).resolve().parents[1]
COMMIT = "98433df7c86d8c70b2421fd9debefd87615ca590"
ARCHIVE_SHA = "4699cdb7a2ef2612df0284fd16222f583949f65e11bbc003a215c83f061e146b"
R2_MANIFEST_SHA = "5a8ff67923b2ce3df955b6edde336e738b948e417ead81448de506a672633191"
RUN_SHA = "e586cca5ca89d75ee5ab08081a8a137676b62c1d7aa588fe680acb74057d8d4d"
UPSTREAM = f"A-Net-Architecture-{COMMIT}/experiments/anet_v2/"
LANG = UPSTREAM + "lang50m/"
HISTORY = UPSTREAM + "results/final_research/"
DOMAINS = ("text", "code", "math")
SEED, SEQ, BATCH, BATCHES = 0, 128, 8, 20
WINDOW, COUNT = SEQ + 1, BATCH * BATCHES
TRAIN_BYTES, VAL_BYTES = 1_350_000, 150_000
HELDOUT = ("argparse.py", "dataclasses.py", "functools.py")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, digest):
    data = path.read_bytes()
    if sha(data) != digest:
        raise ValueError(f"SHA-256 不符：{path}")
    return data


def split_windows(data):
    if len(data) != COUNT * WINDOW:
        raise ValueError(f"窗口文件长度不符：{len(data)}")
    return [data[i:i + WINDOW] for i in range(0, len(data), WINDOW)]


def load_r2(root):
    directory = root / "round2/data"
    manifest = json.loads(checked(directory / "manifest.json", R2_MANIFEST_SHA))
    expected = {f"{kind}_{d}.bin" for kind in ("train", "eval") for d in DOMAINS}
    if set(manifest["files"]) != expected:
        raise ValueError("R2 清单的正式文件集合不符")
    files = {name: checked(directory / name, digest)
             for name, digest in manifest["files"].items()}
    new = {d: split_windows(files[f"eval_{d}.bin"]) for d in DOMAINS}
    train = {d: files[f"train_{d}.bin"] for d in DOMAINS}
    for domain in DOMAINS:
        segments = manifest["evaluation"][domain]["segments"]
        observed = [(i * WINDOW, sha(window)) for i, window in enumerate(new[domain])]
        if observed != [(s["eval_offset"], s["sha256"]) for s in segments]:
            raise ValueError(f"R2 窗口顺序或哈希不符：{domain}")
        if len(train[domain]) != TRAIN_BYTES:
            raise ValueError(f"R2 训练字节数不符：{domain}")
    return train, new, manifest


def check_history(archive, code_train, heldout):
    summary_path = HISTORY + "summary.json"
    summary_raw = archive.read(summary_path)
    summary = json.loads(summary_raw)
    plan, protocol = summary["plans"]["stage3"], summary["protocol"]
    if (plan["steps"], plan["seeds"], tuple(plan["heldout"])) != (900, [2031, 2032, 2033], HELDOUT):
        raise ValueError("R1 最终阶段配置不符")
    for name, expected in {"seq": SEQ, "batch": 16, "train_bytes_per_domain": TRAIN_BYTES,
                           "validation_bytes_per_domain": VAL_BYTES, "validation_batch_seed": SEED,
                           "warmup_updates": 2}.items():
        if protocol[name] != expected:
            raise ValueError(f"R1 总结参数不符：{name}")

    commands, records = {}, {}
    for model in ("current-shared-depth", "selected-shared-depth", "transformer12"):
        for seed in plan["seeds"]:
            directory = HISTORY + f"runs/stage3/{model}-s{seed}/"
            command_path, record_path = directory + "command.json", directory + "raw_runs.jsonl"
            command = archive.read(command_path)
            args = json.loads(command)["python_args"]
            heldout_start = args.index("--heldout-code-files") + 1
            if (args[:2] != ["-m", "experiments.anet_v2.lang50m.run"]
                    or "--paired-batches" not in args or "--quick" in args or "--code-file-split" in args
                    or tuple(args[heldout_start:heldout_start + len(HELDOUT)]) != HELDOUT):
                raise ValueError(f"R1 命令的验证协议不符：{command_path}")
            for option, expected in {"steps": 900, "seq": SEQ, "batch": 16, "seeds": seed,
                                     "chars-per-task": TRAIN_BYTES + VAL_BYTES}.items():
                if int(args[args.index("--" + option) + 1]) != expected:
                    raise ValueError(f"R1 命令参数不符：{command_path} {option}")
            record = archive.read(record_path)
            row = json.loads(record)
            if (row["validation_batch_seed"] != SEED or row["code_split"] != "named_files"
                    or row["code_training_source_sha256"] != sha(code_train)
                    or row["heldout_code_sha256"] != {name: sha(data) for name, data in heldout.items()}
                    or row["bpc_curve"][-1]["step"] != 900):
                raise ValueError(f"R1 记录的验证协议或代码字节不符：{record_path}")
            commands[command_path] = sha(command)
            records[record_path] = sha(record)
    return {"summary": summary_path, "summary_sha256": sha(summary_raw),
            "command_sha256": commands, "run_record_sha256": records,
            "training_base_commit": summary["base_commit"], "historical_torch": protocol["torch"]}


def archived_functions(source, data_path):
    """仅加载经核验的原始数据和验证函数，跳过 CUDA 入口与模型导入。"""
    if sha(source) != RUN_SHA:
        raise ValueError("R1 run.py 哈希不符")
    names = {"load_bytes", "repeat_to", "load_code_holdout", "make_tasks", "get_batch",
             "validation_bpc", "evaluate"}
    definitions = [node for node in ast.parse(source).body
                   if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in definitions} != names:
        raise ValueError("R1 run.py 缺少数据或验证函数")
    namespace = {"DATA": data_path, "torch": torch, "math": math, "accumulate": accumulate,
                 "F": SimpleNamespace(cross_entropy=lambda _logits, _targets: 0.0)}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), LANG + "run.py", "exec"), namespace)
    return namespace


@dataclass(order=True)
class ArchiveFile:
    name: str
    data: bytes = field(repr=False, compare=False)

    def read_bytes(self):
        return self.data


class ArchiveData:
    """将归档字节直接提供给用于读取语料的原始 Path 调用。"""

    def __init__(self, corpus):
        self.corpus = corpus

    def __truediv__(self, name):
        return ArchiveFile(name, self.corpus[name])

    def glob(self, pattern):
        if pattern != "*.py":
            raise ValueError(f"未知的原始语料 glob：{pattern}")
        return [self / name for name in self.corpus if name.endswith(".py")]


class ReplayModel:
    def eval(self):
        pass

    def train(self):
        pass

    def __call__(self, x, _task_id):
        return x


def replay_windows(namespace, tasks, validation):
    """用独立偏移和原始 evaluate/get_batch 双重推导每个窗口。"""
    cpu = torch.device("cpu")
    independent = torch.Generator(device=cpu).manual_seed(SEED)
    original_get_batch = namespace["get_batch"]
    by_split = {id(val): domain for domain, (_train, val) in tasks.items()}
    expected_call_order = [domain for domain in DOMAINS for _ in range(BATCHES)]
    old = {domain: [] for domain in DOMAINS}
    offsets = {domain: [] for domain in DOMAINS}
    call_order = []

    def capture(split, batch, seq, device, *, generator):
        domain = by_split[id(split)]
        call_order.append(domain)
        if (batch, seq, device) != (BATCH, SEQ, cpu):
            raise ValueError("R1 原始 evaluate 采样参数与预期不同")
        starts = torch.randint(0, len(validation[domain]) - SEQ - 1, (BATCH,),
                               generator=independent, device=cpu).tolist()
        x, y = original_get_batch(split, batch, seq, device, generator=generator)
        for offset, inputs, targets in zip(starts, x.tolist(), y.tolist(), strict=True):
            window = validation[domain][offset:offset + WINDOW]
            if window[:-1] != bytes(inputs) or window[1:] != bytes(targets):
                raise ValueError(f"R1 双重重建的窗口不符：{domain}/{len(old[domain])}")
            old[domain].append(window)
            offsets[domain].append(offset)
        return x, y

    namespace["get_batch"] = capture
    if tuple(namespace["evaluate"](ReplayModel(), tasks, cpu, SEQ, seed=SEED)) != DOMAINS:
        raise ValueError("R1 原始 evaluate 域顺序不符")
    if call_order != expected_call_order:
        raise ValueError("R1 原始 evaluate 的域顺序或批次数不符")
    return old, offsets


def rebuild_old(archive, train, r2):
    if archive.comment != COMMIT.encode("ascii"):
        raise ValueError("R1 ZIP 提交注释不符")
    names = {name.removeprefix(LANG + "data/") for name in archive.namelist()
             if name.startswith(LANG + "data/") and not name.endswith("/")}
    if names != r2["archive"]["old_files"].keys():
        raise ValueError("R1 原始归档语料文件集合不符")
    corpus = {name: archive.read(LANG + "data/" + name) for name in sorted(names)}
    if {name: sha(data) for name, data in corpus.items()} != r2["archive"]["old_files"]:
        raise ValueError("R1 归档原始语料与 R2 清单哈希不符")

    code_train = b"\n".join(data for name, data in corpus.items()
                            if name.endswith(".py") and name not in HELDOUT)
    heldout = {name: corpus[name] for name in HELDOUT}
    history = check_history(archive, code_train, heldout)
    raw = {"text": corpus["shakespeare.txt"], "math": corpus["math.txt"]}
    validation_sources = {d: data[len(data) * 9 // 10:] for d, data in raw.items()}
    validation_sources["code"] = b"\n".join(heldout.values())
    validation = {d: (data * ((VAL_BYTES + len(data) - 1) // len(data)))[:VAL_BYTES]
                  for d, data in validation_sources.items()}

    namespace = archived_functions(archive.read(LANG + "run.py"), ArchiveData(corpus))
    source_train, source_heldout = namespace["load_code_holdout"](list(HELDOUT))
    if source_train != code_train or list(source_heldout.items()) != list(heldout.items()):
        raise ValueError("R1 独立重建与原始代码留出字节不符")
    tasks = namespace["make_tasks"](TRAIN_BYTES + VAL_BYTES, code_holdout=(
        source_train, b"\n".join(source_heldout.values()),
    ))

    for domain, (train_tensor, val_tensor) in tasks.items():
        if train_tensor.numpy().tobytes() != train[domain]:
            raise ValueError(f"R1 实际训练字节与 R2 冻结训练文件不符：{domain}")
        if val_tensor.numpy().tobytes() != validation[domain]:
            raise ValueError(f"R1 独立重建与原始 make_tasks 验证字节不符：{domain}")
    old, offsets = replay_windows(namespace, tasks, validation)
    return old, offsets, validation_sources, validation, history


def substrings(data, width):
    return (data[i:i + width] for i in range(len(data) - width + 1))


def matches(tokens, reference, width):
    return {
        "matching_windows": sum(any(token in reference for token in window) for window in tokens),
        "total_windows": len(tokens),
        "matching_positions": sum(token in reference for window in tokens for token in window),
        "total_positions": len(tokens) * (WINDOW - width + 1),
    }


def within_pool(tokens):
    index = defaultdict(set)
    for i, window in enumerate(tokens):
        for token in set(window):
            index[token].add(i)
    pairs = {pair for group in index.values() for pair in combinations(sorted(group), 2)}
    return {"matching_windows": len({i for pair in pairs for i in pair}),
            "total_windows": len(tokens), "matching_pairs": len(pairs),
            "total_pairs": math.comb(len(tokens), 2)}


def audit_overlap(train, old, new):
    audit = {}
    for width in (64, 128):
        pools = {name: {d: [list(substrings(w, width)) for w in pool[d]] for d in DOMAINS}
                 for name, pool in (("old", old), ("new", new))}
        for pool in pools.values():
            pool["all"] = [window for d in DOMAINS for window in pool[d]]
        old_tokens = {d: {token for window in windows for token in window}
                      for d, windows in pools["old"].items()}
        new_tokens = {d: {token for window in windows for token in window}
                      for d, windows in pools["new"].items()}
        query = old_tokens["all"] | new_tokens["all"]
        train_tokens = {d: {token for token in substrings(data, width) if token in query}
                        for d, data in train.items()}
        train_tokens["all"] = set().union(*train_tokens.values())
        audit[str(width)] = {
            "eval_against_train": {
                name: {d: {r: matches(windows, reference, width) for r, reference in train_tokens.items()}
                       for d, windows in pool.items()} for name, pool in pools.items()
            },
            "old_against_new": {d: {r: matches(windows, reference, width)
                                   for r, reference in new_tokens.items()}
                                for d, windows in pools["old"].items()},
            "new_against_old": {d: {r: matches(windows, reference, width)
                                   for r, reference in old_tokens.items()}
                                for d, windows in pools["new"].items()},
            "within_pool": {name: {d: within_pool(windows) for d, windows in pool.items()}
                            for name, pool in pools.items()},
        }
    return audit


def generate(root=ROOT):
    train, new, r2 = load_r2(root)
    archive_path = root / ".audit/source.zip"
    with archive_path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != ARCHIVE_SHA:
            raise ValueError("R1 ZIP SHA-256 不符")
        source.seek(0)
        with ZipFile(source) as archive:
            old, offsets, sources, validation, history = rebuild_old(archive, train, r2)
    files = {f"eval_{d}.bin": b"".join(old[d]) for d in DOMAINS}
    manifest = {
        "format_version": 1,
        "files": {name: sha(data) for name, data in files.items()},
        "archive": {"commit": COMMIT, "sha256": ARCHIVE_SHA, "run_path": LANG + "run.py",
                    "run_sha256": RUN_SHA, **history},
        "r2": {"manifest_sha256": R2_MANIFEST_SHA, "files": r2["files"]},
        "eval_bytes_per_window": WINDOW,
        "eval_windows_per_domain": COUNT,
        "domain_order": DOMAINS,
        "sampler": {"generator": "torch.Generator CPU", "seed": SEED, "batch": BATCH,
                    "batches_per_domain": BATCHES, "randint_low": 0,
                    "randint_high_exclusive": VAL_BYTES - SEQ - 1,
                    "reset_per_domain": False},
        "evaluation": {
            d: {"validation_source_bytes": len(sources[d]),
                "validation_source_sha256": sha(sources[d]),
                "validation_pool_bytes": len(validation[d]),
                "validation_pool_sha256": sha(validation[d]),
                "segments": [{"offset": offset, "eval_offset": i * WINDOW, "sha256": sha(window)}
                             for i, (offset, window) in enumerate(zip(offsets[d], old[d], strict=True))]}
            for d in DOMAINS
        },
        "byte_overlap": audit_overlap(train, old, new),
    }
    files["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("ascii")
    return files


def publish(directory, files, verify):
    for name, data in files.items():
        path = directory / name
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError(f"冻结产物内容不符：{path}")
        elif verify:
            raise ValueError(f"缺少冻结产物：{path}")
    if not verify:
        directory.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            path = directory / name
            if not path.exists():
                with path.open("xb") as output:
                    output.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="重新计算并核对冻结产物，不写文件")
    args = parser.parse_args()
    try:
        publish(ROOT / "round3/data", generate(), args.verify)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    action = "数据核验通过" if args.verify else "数据冻结完成"
    print(f"{action}（PyTorch {torch.__version__}，CPU）")


if __name__ == "__main__":
    main()
