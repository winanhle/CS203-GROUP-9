"""Check the public release and recompute all paired FullSR effects on CPU."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(key, "2")
from analyze import K, M, R, panel

ROOT = R.parent


def require(ok, text):
    if not ok:
        raise ValueError(text)


def check_hashes():
    sums = (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines()
    for line in sums:
        digest, rel = line.split("  ", 1)
        file = ROOT / rel
        require(hashlib.sha256(file.read_bytes()).hexdigest() == digest, rel)
    print("Verified", len(sums), "public files")


def read_csv(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def check_history():
    hist = ROOT / "history"
    expected = read_csv(hist / "index.csv")
    files = {}
    for archive in sorted({r["file"] for r in expected}):
        with gzip.open(hist / archive, "rt", encoding="utf8") as src:
            for line in src:
                item = json.loads(line)
                name, value = item["run"], item["csv"]
                require(name not in files, name)
                files[name] = (hashlib.sha256(value.encode()).hexdigest(),
                               len(list(csv.reader(value.splitlines()))) - 1)
    for r in expected:
        name = r["duplicate_of"] or r["run"]
        require(files[name] == (r["sha256_csv"], int(r["rows"])), name)
    require(len(files) == sum(not r["duplicate_of"] for r in expected), "history count")
    print("Verified", len(expected), "historical score tables,", len(files), "distinct exports")
    for mode in ("shell_default", "table5"):
        rows = read_csv(hist / ("cat300_" + mode + ".csv"))
        require(len(rows) == 300 and len({r["index"] for r in rows}) == 300, mode)
        print(mode, *(f"{m} {sum(float(r[m]) for r in rows)/300:.6f}" for m in ("psnr", "lpips")))


def paired_rows():
    design = json.loads((R / "design.json").read_text(encoding="utf8"))["records"]
    planned = {(r["group"], r["index"], r["sigma"]): r for r in design}
    keys = {(t, i, s) for t in ("cat", "bed") for i in range(300) for s in (25, 50)}
    require(len(design) == 1200 and set(planned) == keys, "design coverage")
    require(len({r["rgb"] for r in design}) == 600, "unique images")
    cases = {}
    rows = read_csv(R / "tables/scores.csv")
    require(len(rows) == 11200, "method rows")
    for r in rows:
        key = (r["domain"], int(r["index"]), int(r["sigma"]))
        require(planned[key]["status"] == r["source"], str(key))
        runs = cases.setdefault(key, {"status": r["source"], "runs": {}})["runs"]
        require(r["method"] not in runs, f"duplicate {key} {r['method']}")
        v = {m: float(r[m]) for m in M}
        require(all(map(math.isfinite, v.values())), f"nonfinite {key}")
        runs[r["method"]] = v
    require(set(cases) == keys, "missing case")
    for (t, i, s), group in cases.items():
        peer = planned[t, i, 75-s]
        require(planned[t, i, s]["rgb"] == peer["rgb"] and group["status"] == peer["status"],
                f"unpaired {t} {i}")
        expected = K if group["status"] in {"additional", "historic"} else K[:2]
        require(set(group["runs"]) == set(expected), f"incomplete {t} {i} {s}")
    require(sum(r["status"] == "additional" for r in design) == 868, "new coverage")
    print("600 images x 2 noise levels,", len(rows), "method rows. New panel 434 images.")
    return cases


def check_values(x, y, key=""):
    if isinstance(y, dict):
        require(set(x) == set(y), key)
        for k in y:
            check_values(x[k], y[k], key + "/" + k)
    elif isinstance(y, list):
        require(len(x) == len(y), key)
        for j, (a, b) in enumerate(zip(x, y)):
            check_values(a, b, key + "/" + str(j))
    elif isinstance(y, float):
        require(math.isclose(x, y, abs_tol=1e-9, rel_tol=1e-8), f"{key} {x} != {y}")
    else:
        require(x == y, f"{key} {x} != {y}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skip-hashes", action="store_true", help="only check the numerical results")
    if not p.parse_args().skip_hashes:
        check_hashes()
    check_history()
    cases = paired_rows()
    saved = json.loads((R / "tables/effects.json").read_text(encoding="utf8"))
    for name in ("full", "new"):
        result = panel(cases, name, False)
        check_values(result, saved[name], name)
        stats = result["macro_pooled"]["effects"]["loop-delta"]["avg"]
        print(name, "A1 - CM4IR", *(f"{m} {stats[m]:+.6f}" for m in ("psnr", "lpips", "ssim")))
    print("All paired means, bootstrap intervals, win counts and tails agree.")
