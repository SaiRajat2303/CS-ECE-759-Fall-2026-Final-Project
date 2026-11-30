#!/usr/bin/env python3
"""Summarise Nsight Compute counters.

  python3 analysis/counters_summary.py RESULTS_DIR
  python3 analysis/counters_summary.py --check FILE.ncu.csv karras|onepass
"""
import csv
import glob
import os
import re
import sys

READ = "dram__bytes_read.sum"
WRITE = "dram__bytes_write.sum"
HIT = "lts__t_sector_hit_rate.pct"
RHIT = "lts__t_sector_op_read_hit_rate.pct"
WHIT = "lts__t_sector_op_write_hit_rate.pct"
LANES = "smsp__thread_inst_executed_per_inst_executed.ratio"
METRICS = [READ, WRITE, HIT, RHIT, WHIT, LANES]
EXPECTED = {"karras": {"hierarchy", "refit"}, "onepass": {"onepass"}}


def number(text):
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None


def stage(kernel):
    for name in ("hierarchy", "refit", "onePass"):
        if name in kernel:
            return name.lower()
    return None


def parse(path):
    """{stage: {metric: value}} from ncu's CSV, either one column per metric or one row per metric."""
    with open(path, newline="") as f:
        lines = [line for line in f if line.startswith('"')]
    out = {}
    for row in csv.DictReader(lines):
        s = stage(row.get("Kernel Name") or "")
        if not s:
            continue
        values = out.setdefault(s, {})
        if "Metric Name" in row:
            found = {row["Metric Name"]: row.get("Metric Value", "")}
        else:
            found = row
        for metric in METRICS:
            if metric in found and number(found[metric] or "") is not None:
                values[metric] = number(found[metric])
    return out


def check(path, algo):
    got = parse(path)
    missing = [f"{s}:{m}" for s in sorted(EXPECTED[algo]) for m in METRICS if m not in got.get(s, {})]
    if missing:
        print(f"{path}: missing counters {missing}", file=sys.stderr)
    return 1 if missing else 0


def summarise(directory):
    rows, bad = [], 0
    for path in glob.glob(os.path.join(directory, "*.ncu.csv")):
        base = path[: -len(".ncu.csv")]
        m = re.match(r"(all|none)_(aos|soa)_(karras|onepass)_(uniform|mesh)_(.+)$", os.path.basename(base))
        if not m or not os.path.exists(base + ".done"):
            continue
        cache, layout, algo, kind, name = m.groups()
        with open(base + ".app.csv") as f:
            app = list(csv.DictReader(f))
        bad += sum(x["verified"] != "1" for x in app)
        n = int(app[0]["n"])
        label = name if kind == "mesh" else f"uniform 2^{name}"
        for s, v in parse(path).items():
            rows.append((cache, n, label, layout, algo, s, v))
    print(f"cases: {len(rows)} kernel rows   builds not verified against the CPU reference: {bad}")
    print("DRAM B/prim = bytes read and written to device memory per primitive. L2 hit = share of L2 sector lookups that hit.")
    print("lanes = active threads per instruction, out of 32.  'total' adds the two Karras kernels.\n")
    order = {"hierarchy": 0, "refit": 1, "onepass": 2}
    rows.sort(key=lambda r: (r[0], r[1], r[2], r[3], r[4], order[r[5]]))
    print(f"{'cache':5} {'input':16} {'n':>8} {'layout':6} {'kernel':10} {'read B/prim':>11} {'write B/prim':>12} {'L2 hit %':>8} {'read hit %':>10} {'write hit %':>11} {'lanes':>6}")
    totals = {}
    for cache, n, label, layout, algo, s, v in rows:
        r, w = v[READ] / n, v[WRITE] / n
        print(f"{cache:5} {label:16} {n:>8} {layout:6} {s:10} {r:>11.1f} {w:>12.1f} {v[HIT]:>8.1f} {v[RHIT]:>10.1f} {v[WHIT]:>11.1f} {v[LANES]:>6.1f}")
        t = totals.setdefault((cache, n, label, layout, algo), [0.0, 0.0])
        t[0] += r
        t[1] += w
    print("\nDRAM bytes per primitive for the whole tree build")
    print(f"{'cache':5} {'input':16} {'n':>8} {'layout':6} {'method':8} {'read':>8} {'write':>8} {'total':>8}")
    for (cache, n, label, layout, algo), (r, w) in sorted(totals.items()):
        print(f"{cache:5} {label:16} {n:>8} {layout:6} {algo:8} {r:>8.1f} {w:>8.1f} {r + w:>8.1f}")
    return 1 if bad or not rows else 0


if len(sys.argv) == 4 and sys.argv[1] == "--check":
    sys.exit(check(sys.argv[2], sys.argv[3]))
if len(sys.argv) != 2:
    sys.exit(__doc__)
sys.exit(summarise(sys.argv[1]))
