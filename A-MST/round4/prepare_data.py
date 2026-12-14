"""从 R2 冻结训练源分层抽取 R4 的嵌套字节窗口。"""

import argparse
import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from round2.prepare_data import ARCHIVE_HASH, COMMIT, OLD_CODE_HOLDOUT, checked_bytes, load_old, sha


DOMAINS = ("text", "code", "math")
SIZES = (1024, 2048, 3072)
WINDOW = 129
EXCLUSION = 64
STRATA = 8
SEED = 2026121405
R2_MANIFEST_SHA = "5a8ff67923b2ce3df955b6edde336e738b948e417ead81448de506a672633191"
R3_MANIFEST_SHA = "c0002bcf2f0bda8768a6ee31c04eddf05473e242966c4198d1e1bb73c09fb12a"


def load_inputs(root):
    pinned = {"round2": R2_MANIFEST_SHA, "round3": R3_MANIFEST_SHA}
    contents = {}
    for phase, digest in pinned.items():
        directory = root / phase / "data"
        manifest = json.loads(checked_bytes(directory / "manifest.json", digest))
        content = {name: checked_bytes(directory / name, file_hash)
                   for name, file_hash in manifest["files"].items()}
        contents[phase] = content
        for domain in DOMAINS:
            if len(content[f"eval_{domain}.bin"]) != 160 * WINDOW:
                raise ValueError(f"{phase} 验证文件长度不符：{domain}")
    return contents


def substrings(window):
    return (window[i:i + EXCLUSION] for i in range(len(window) - EXCLUSION + 1))


def forbidden_tokens(contents):
    return {token for files in contents.values() for domain in DOMAINS
            for data in (files[f"eval_{domain}.bin"],)
            for i in range(0, len(data), WINDOW) for token in substrings(data[i:i + WINDOW])}


def sources_and_strata(domain, corpus):
    if domain == "code":
        files = [(name, data) for name, data in sorted(corpus.items())
                 if name.endswith(".py") and name not in OLD_CODE_HOLDOUT]
        offset = 0
        layers = []
        for name, data in files:
            layers.append((name, offset, range(0, len(data) - WINDOW + 1, WINDOW)))
            offset += len(data) + 1
        return b"\n".join(data for _, data in files), layers
    name = {"text": "shakespeare.txt", "math": "math.txt"}[domain]
    data = corpus[name]
    source = data[:len(data) * 9 // 10]
    windows = len(source) // WINDOW
    layers = [(f"{name}:{i + 1}", 0, range(i * windows // STRATA * WINDOW,
                                           (i + 1) * windows // STRATA * WINDOW, WINDOW))
              for i in range(STRATA)]
    return source, layers


def prepare_layers(domain, source, layers, forbidden, seen):
    ordered = []
    layer_audit = []
    for name, base, offsets in layers:
        eligible = []
        overlap, duplicate = 0, 0
        for offset in offsets:
            start = base + offset
            window = source[start:start + WINDOW]
            if any(token in forbidden for token in substrings(window)):
                overlap += 1
            elif window in seen:
                duplicate += 1
            else:
                seen.add(window)
                key = hashlib.sha256(f"{SEED}:{domain}:{name}:{offset}".encode("ascii")).digest()
                eligible.append((key, start))
        ordered.append([start for key, start in sorted(eligible)])
        layer_audit.append({"stratum": name, "source_base": base, "candidates": len(offsets),
                            "first_source_offset": offsets.start, "stop_source_offset": offsets.stop,
                            "excluded_eval_overlap": overlap, "excluded_duplicate": duplicate,
                            "eligible": len(eligible)})
    return ordered, layer_audit


def proportional_prefix(ordered, sizes):
    """用累计份额缺口逐窗分配，同一选择序列的前缀形成各档。"""
    capacities = [len(layer) for layer in ordered]
    total = sum(capacities)
    if total < max(sizes):
        raise ValueError(f"合格窗口不足：需要 {max(sizes)}，当前仅 {total}")
    counts = [0] * len(ordered)
    selected = []
    quotas = {}
    for step in range(1, max(sizes) + 1):
        available = (i for i in range(len(ordered)) if counts[i] < capacities[i])
        layer_id = max(available, key=lambda i: step * capacities[i] - total * counts[i])
        selected.append((layer_id, ordered[layer_id][counts[layer_id]]))
        counts[layer_id] += 1
        if step in sizes:
            quotas[str(step)] = counts.copy()
    return selected, quotas


def generate(root=ROOT):
    contents = load_inputs(root)
    corpus = load_old(root / ".audit/source.zip")
    forbidden = forbidden_tokens(contents)
    seen = set()
    files, domains = {}, {}
    for domain in DOMAINS:
        source, layers = sources_and_strata(domain, corpus)
        train = contents["round2"][f"train_{domain}.bin"]
        expected = (source * ((len(train) + len(source) - 1) // len(source)))[:len(train)]
        if not train.startswith(source) or train != expected:
            raise ValueError(f"R2 冻结训练字节不符合原归档源：{domain}")
        eligible, audit = prepare_layers(domain, source, layers, forbidden, seen)
        if sum(map(len, eligible)) < max(SIZES):
            raise ValueError(f"{domain} 合格窗口数不足以形成最大规模：{[len(v) for v in eligible]}")
        selected, quotas = proportional_prefix(eligible, SIZES)
        payload = [source[start:start + WINDOW] for _, start in selected]
        for size in SIZES:
            files[f"m{size}_{domain}.bin"] = b"".join(payload[:size])
        domains[domain] = {
            "source_bytes": len(source), "source_sha256": sha(source), "r2_train_sha256": sha(train),
            "strata": audit, "quota_by_size": quotas,
            "largest_segments": [
                {"stratum": layer, "offset": start, "output_offset": i * WINDOW,
                 "sha256": sha(window)}
                for i, ((layer, start), window) in enumerate(zip(selected, payload, strict=True))
            ],
        }
    manifest = {
        "format_version": 1, "files": {name: sha(data) for name, data in files.items()},
        "archive": {"commit": COMMIT, "sha256": ARCHIVE_HASH},
        "r2_manifest_sha256": R2_MANIFEST_SHA, "r3_manifest_sha256": R3_MANIFEST_SHA,
        "domains": domains, "domain_order": DOMAINS, "seed": SEED, "bytes_per_window": WINDOW,
        "windows_per_domain": SIZES, "bytes_per_domain": {m: m * WINDOW for m in SIZES},
        "eval_exclusion_substring_bytes": EXCLUSION,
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
        publish(ROOT / "round4/data", generate(), args.verify)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print("R4 数据核验通过" if args.verify else "R4 数据冻结完成")


if __name__ == "__main__":
    main()
