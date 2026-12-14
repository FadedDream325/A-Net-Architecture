"""复现第一轮训练字节并冻结第二轮留出窗口。"""

import argparse
import hashlib
import json
import operator
import random
import zipfile
from pathlib import Path


ROUND = Path(__file__).resolve().parent
COMMIT = "98433df7c86d8c70b2421fd9debefd87615ca590"
ARCHIVE_HASH = "4699cdb7a2ef2612df0284fd16222f583949f65e11bbc003a215c83f061e146b"
CORPUS_PATH = f"A-Net-Architecture-{COMMIT}/experiments/anet_v2/lang50m/data/"
OLD_FILES = (
    "argparse.py", "asyncio_tasks.py", "base_events.py", "collections_init.py", "contextlib.py",
    "dataclasses.py", "functools.py", "json_encoder.py", "math.txt", "shakespeare.txt",
    "typing.py", "unittest_case.py",
)
OLD_CODE_HOLDOUT = ("argparse.py", "dataclasses.py", "functools.py")
TEXT_PATH = "sources/pg1519.txt"
CODE_PATHS = ("sources/cpython312/inspect.py", "sources/cpython312/pathlib.py",
              "sources/cpython312/statistics.py")
SOURCE_HASHES = dict(zip((TEXT_PATH, *CODE_PATHS), (
    "959dd69cc60e8a10885f4f9e0b62147b4770d7a69cf39d6acec82538ddf27cca",
    "07ff418cda6eb3f187cdb83b51e7da34e9524ed3cb68235dbcd0efcbde49014c",
    "cd1557dedcaa1be0459cd59760c5ebac83a3e412e0e1b5bc0b1a82a19563a090",
    "c9c338ebe856c3eac401d1a92cf50431e8b6cbf99ff2976cf8eb47e1fca5d86f",
)))
WINDOW = 129
SCAN = 64
TRAIN_SIZE = 1_350_000
SEEDS = {"text": 2026121401, "code": 2026121402, "math": 2026121403}
MATH_SEED = 2026121404


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked_bytes(path, digest):
    data = path.read_bytes()
    if sha(data) != digest:
        raise ValueError(f"SHA-256 不符：{path}")
    return data


def load_old(zip_path):
    checked_bytes(zip_path, ARCHIVE_HASH)
    with zipfile.ZipFile(zip_path) as archive:
        if archive.comment != COMMIT.encode("ascii"):
            raise ValueError("归档提交注释不符")
        names = sorted(name.removeprefix(CORPUS_PATH) for name in archive.namelist()
                       if name.startswith(CORPUS_PATH) and not name.endswith("/"))
        if tuple(names) != OLD_FILES:
            raise ValueError("归档语料文件集合不符")
        return {name: archive.read(CORPUS_PATH + name) for name in names}


def train_bytes(old):
    code = b"\n".join(old[name] for name in sorted(old)
                      if name.endswith(".py") and name not in OLD_CODE_HOLDOUT)
    corpora = {"text": old["shakespeare.txt"], "code": code, "math": old["math.txt"]}
    training = {}
    for domain, raw in corpora.items():
        if domain != "code":
            raw = raw[:len(raw) * 9 // 10]
        copies = (TRAIN_SIZE + len(raw) - 1) // len(raw)
        training[domain] = (raw * copies)[:TRAIN_SIZE]
    return training


def extract_play(raw):
    normalized = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    start = [i for i, line in enumerate(lines) if line.strip() == "ACT I"]
    stop = [i for i, line in enumerate(lines) if line.startswith("*** END OF THE PROJECT GUTENBERG")]
    if len(start) != 2 or len(stop) != 1 or start[1] >= stop[0]:
        raise ValueError("正文标记不符")
    return ("\n".join(lines[start[1]:stop[0]]) + "\n").encode("utf-8")


def generate_math(old_math, seed=MATH_SEED, draws=4096):
    old_expressions = {line.partition(b" = ")[0] for line in old_math.splitlines()}
    rng = random.Random(seed)
    operations = (("+", operator.add), ("-", operator.sub), ("*", operator.mul))
    lines = []
    removed = 0

    def draw(n):
        limit = 2**53 - 2**53 % n
        while True:
            value = int(rng.random() * 2**53)
            if value < limit:
                return value % n

    def emit(expression, answer):
        nonlocal removed
        expression = expression.encode("ascii")
        if expression in old_expressions:
            removed += 1
        else:
            lines.append(expression + f" = {answer}\r\n".encode("ascii"))

    for _ in range(draws):
        a, b = draw(1000), 1 + draw(99)
        symbol, operation = operations[draw(len(operations))]
        expression = f"{a} {symbol} {b}"
        answer = operation(a, b)
        emit(expression, answer)
        if draw(4) == 0:
            c = draw(1000)
            emit(f"({expression}) + {c}", answer + c)
    return b"".join(lines), {"base_draws": draws, "accepted_lines": len(lines),
                              "excluded_old_expressions": removed}


def substrings(data):
    return (data[i:i + SCAN] for i in range(len(data) - SCAN + 1))


def candidates(data):
    return range(0, len(data) - WINDOW + 1, WINDOW)


def exact_old_matches(sources, forbidden):
    candidate_tokens = {
        token for _, data, _ in sources
        for offset in candidates(data) for token in substrings(data[offset:offset + WINDOW])
    }
    return {token for data in forbidden for token in substrings(data) if token in candidate_tokens}


def sample_source(source, data, quota, seed, old_matches, selected_tokens, base_index):
    offsets = candidates(data)
    eligible = []
    rejected_old = 0
    rejected_selected = 0
    for offset in offsets:
        if any(token in old_matches for token in substrings(data[offset:offset + WINDOW])):
            rejected_old += 1
        else:
            eligible.append(offset)
    eligible.sort(key=lambda offset: (sha(f"{seed}:{source}:{offset}".encode("ascii")), offset))
    segments = []
    picked = []
    examined = 0
    for offset in eligible:
        examined += 1
        window = data[offset:offset + WINDOW]
        tokens = set(substrings(window))
        if selected_tokens.intersection(tokens):
            rejected_selected += 1
            continue
        selected_tokens.update(tokens)
        picked.append(window)
        segments.append({"source": source, "offset": offset,
                         "eval_offset": (base_index + len(picked) - 1) * WINDOW,
                         "sha256": sha(window)})
        if len(picked) == quota:
            break
    if len(picked) != quota:
        raise ValueError(f"合格窗口不足：{source} 抽到 {len(picked)} 段，需要 {quota} 段")
    audit = {"source": source, "source_bytes": len(data), "source_sha256": sha(data),
             "candidates": len(offsets), "rejected_old": rejected_old,
             "eligible_for_sampling": len(eligible), "eligible_examined": examined,
             "rejected_duplicate_during_sampling": rejected_selected, "selected": len(picked),
             "seed": seed}
    return b"".join(picked), segments, audit


def generate(root=ROUND):
    old = load_old(root.parent / ".audit/source.zip")
    training = train_bytes(old)
    raw_sources = {name: checked_bytes(root / name, digest) for name, digest in SOURCE_HASHES.items()}
    math, math_audit = generate_math(old["math.txt"])
    sources = {
        "text": [(TEXT_PATH, extract_play(raw_sources[TEXT_PATH]), 160)],
        "code": [(name, raw_sources[name], count) for name, count in zip(CODE_PATHS, (54, 53, 53))],
        "math": [("generated/math", math, 160)],
    }
    old_full_code = b"\n".join(old[name] for name in sorted(old) if name.endswith(".py"))
    forbidden = [*old.values(), old_full_code, *training.values()]
    old_matches = exact_old_matches([source for domain in sources.values() for source in domain],
                                    forbidden)
    selected_tokens = set()
    files = {f"train_{domain}.bin": data for domain, data in training.items()}
    evaluation = {}
    for domain, domain_sources in sources.items():
        data = bytearray()
        segments = []
        audits = []
        for name, raw, quota in domain_sources:
            picked, segment_info, audit = sample_source(
                name, raw, quota, SEEDS[domain], old_matches, selected_tokens, len(segments),
            )
            data.extend(picked)
            segments.extend(segment_info)
            audits.append(audit)
        files[f"eval_{domain}.bin"] = bytes(data)
        evaluation[domain] = {"sources": audits, "segments": segments}
    manifest = {
        "files": {name: sha(data) for name, data in files.items()},
        "format_version": 1,
        "train_bytes_per_domain": TRAIN_SIZE,
        "eval_bytes_per_window": WINDOW,
        "eval_windows_per_domain": 160,
        "exclusion_substring_bytes": SCAN,
        "archive": {"commit": COMMIT, "sha256": ARCHIVE_HASH,
                    "old_files": {name: sha(data) for name, data in old.items()},
                    "old_full_code_sha256": sha(old_full_code)},
        "raw_sources": SOURCE_HASHES,
        "source_origins": {
            TEXT_PATH: "https://www.gutenberg.org/cache/epub/1519/pg1519.txt",
            **dict.fromkeys(CODE_PATHS, "CPython 3.12.10 standard library"),
        },
        "math_generation": {"seed": MATH_SEED, **math_audit},
        "evaluation": evaluation,
    }
    files["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("ascii")
    return files


def publish(directory, files, verify):
    for name, data in files.items():
        path = directory / name
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError(f"正式产物内容不符：{path}")
        elif verify:
            raise ValueError(f"缺少正式产物：{path}")
    if not verify:
        directory.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            path = directory / name
            if not path.exists():
                with path.open("xb") as output:
                    output.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="比较现有正式数据，不写文件")
    args = parser.parse_args()
    try:
        publish(ROUND / "data", generate(), args.verify)
    except (ValueError, OSError, zipfile.BadZipFile) as error:
        parser.exit(1, f"{error}\n")
    print("数据验证通过" if args.verify else "数据冻结完成")


if __name__ == "__main__":
    main()
