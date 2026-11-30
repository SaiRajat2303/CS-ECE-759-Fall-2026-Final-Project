#!/usr/bin/env python3
"""Compare the two build methods: python3 analysis/onepass_summary.py RESULTS_DIR"""
import collections
import csv
import glob
import os
import re
import statistics
import sys

if len(sys.argv) != 2:
    sys.exit(__doc__)

cases = collections.defaultdict(dict)
bad = rows = skipped = 0
for path in sorted(glob.glob(os.path.join(sys.argv[1], "r*.csv"))):
    m = re.match(r"r(\d+)_", os.path.basename(path))
    if not m or not os.path.exists(path + ".done"):
        skipped += 1
        continue
    per_algo = collections.defaultdict(list)
    with open(path) as f:
        for x in csv.DictReader(f):
            rows += 1
            bad += x["verified"] != "1"
            per_algo[x["algo"]].append(x)
    if set(per_algo) != {"karras", "onepass"}:
        skipped += 1
        continue
    first = per_algo["karras"][0]
    key = (first["layout"], first["input"], int(first["n"]))
    med = {}
    for algo, xs in per_algo.items():
        med[algo] = (
            statistics.median(float(x["hierarchy_ms"]) + float(x["refit_ms"]) for x in xs),
            statistics.median(float(x["total_ms"]) for x in xs),
        )
    cases[key][m.group(1)] = med

print(f"rows: {rows}   rows not verified against the CPU reference: {bad}   files skipped: {skipped}")
print("tree = hierarchy + refit (karras) or the single kernel (onepass). Speed-up = karras time / onepass time,")
print("paired within a round; shown as median [lowest, highest] over rounds. Above 1 means onepass is faster.\n")
print(f"{'layout':6} {'input':12} {'n':>8} {'rounds':>6} {'karras ms':>10} {'onepass ms':>10}   {'tree speed-up':20} {'whole-build speed-up':20}")
for (layout, dist, n), rounds in sorted(cases.items()):
    def column(algo, i):
        return statistics.median(r[algo][i] for r in rounds.values())

    def ratio(i):
        v = [r["karras"][i] / r["onepass"][i] for r in rounds.values()]
        return f"{statistics.median(v):.2f} [{min(v):.2f}, {max(v):.2f}]"

    print(f"{layout:6} {dist:12} {n:>8} {len(rounds):>6} {column('karras', 0):>10.3f} {column('onepass', 0):>10.3f}   {ratio(0):20} {ratio(1):20}")
sys.exit(1 if bad or not rows else 0)
