"""Check local Markdown links and heading anchors in tracked documentation."""
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit

LINK = re.compile(r"\]\((<?[^\s)>]+>?)\)")
FENCE = re.compile(r"^\s*(`{3,}|~{3,})")


def prose(path):
    fence = None
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        marker = FENCE.match(line)
        if marker:
            if fence is None:
                fence = marker[1][0]
            elif marker[1][0] == fence:
                fence = None
        elif fence is None:
            yield line


def anchors(path):
    used = set()
    for line in prose(path):
        heading = re.match(r"^\s*#{1,6}\s+(.+?)\s*#*\s*$", line)
        if not heading:
            continue
        slug = re.sub(r"[^\w -]", "", heading[1].lower()).replace(" ", "-")
        candidate = slug
        index = 1
        while candidate in used:
            candidate = f"{slug}-{index}"
            index += 1
        used.add(candidate)
    return used


def main():
    files = subprocess.check_output(["git", "ls-files", "-z", "--", "*.md"]).decode().split("\0")
    failures = []
    count = 0
    for p in map(Path, filter(None, files)):
        for line in prose(p):
            for raw in LINK.findall(line):
                parts = urlsplit(raw.strip("<>"))
                if parts.scheme or parts.netloc:
                    continue
                target = p.parent / unquote(parts.path) if parts.path else p
                count += 1
                if not target.exists() or (
                    parts.fragment and target.suffix.lower() == ".md"
                    and unquote(parts.fragment) not in anchors(target)
                ):
                    failures.append(f"{p}: {raw}")
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"Checked {count} local links and anchors")


if __name__ == "__main__":
    main()
