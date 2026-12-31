"""Unpack checked historical score tables and optional archived Python source.

The destination must be new. No archived code is executed.
"""
import argparse
import csv
import gzip
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name, column):
    with (HERE / name).open(encoding="utf8", newline="") as f:
        entries = list(csv.DictReader(f))
    d = {r[column]: r for r in entries}
    if len(d) != len(entries):
        raise ValueError("Duplicate entry in " + name)
    return d


def unpack(root, mode):
    code = mode == "scripts"
    key, payload, digest = ("path", "text", "sha256") if code else ("run", "csv", "sha256_csv")
    wanted = read("scripts.csv" if code else "index.csv", key)
    wanted = {k: r for k, r in wanted.items() if not r.get("duplicate_of")}
    chunks = ["scripts.jsonl.gz"] if code else sorted({x["file"] for x in wanted.values()})
    n = len(wanted)
    for name in chunks:
        if not re.fullmatch(r"(?:scripts|metrics-\d+)\.jsonl\.gz", name):
            raise ValueError(name)
        with gzip.open(HERE / name, "rt", encoding="utf8") as stream:
            for line in stream:
                data = json.loads(line)
                rel = data[key]
                expected = wanted.pop(rel)
                if not re.fullmatch(r"[A-Za-z0-9_./-]+", rel) or ".." in rel.split("/"):
                    raise ValueError(rel)
                path = (root / mode / rel).resolve()
                if not path.is_relative_to(root / mode) or path.suffix != (".py" if code else ".csv"):
                    raise ValueError(rel)
                content = data[payload].encode("utf8")
                if hashlib.sha256(content).hexdigest() != expected[digest]:
                    raise ValueError("Checksum mismatch for " + rel)
                path.parent.mkdir(exist_ok=True, parents=True)
                with path.open("xb") as f:
                    f.write(content)
    if wanted:
        raise ValueError(f"Missing {len(wanted)} files")
    print("Extracted", n, mode, "to", root / mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="a new output directory outside the tracked files")
    parser.add_argument("--scripts", action="store_true", help="also unpack archived sources")
    args = parser.parse_args()
    dest = args.out.resolve()
    dest.mkdir(exist_ok=False, parents=True)
    unpack(dest, "metrics")
    if args.scripts:
        unpack(dest, "scripts")
