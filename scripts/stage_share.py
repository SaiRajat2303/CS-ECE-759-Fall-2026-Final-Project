#!/usr/bin/env python3
"""Per-stage share of the GPU build, from CSVs written with --stages.

    python3 scripts/stage_share.py BASELINE.csv [OTHER.csv ...]

For every (input, n) in the first CSV: the median time of each stage over all
reps, and the refit share of the five GPU stages (bounds + morton + sort +
hierarchy + refit; the host-to-device transfer is reported but not counted).
For every further CSV, the median refit and hierarchy times of that file and
their change against the first one. Example: fence vs. smem refit
(scripts/refit_share.sbatch). Standard library only.
"""
import csv
import os
import statistics
import sys
from collections import defaultdict

STAGES = ["bounds_ms", "morton_ms", "sort_ms", "hierarchy_ms", "refit_ms"]


def load(path):
    groups = defaultdict(lambda: defaultdict(list))
    bad = 0
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if float(row["refit_ms"]) < 0:
                continue  # no stage times (graph launch or no --stages)
            if row["verified"] == "0":
                bad += 1
            key = (row["input"], int(row["n"]))
            for col in STAGES + ["transfer_ms"]:
                groups[key][col].append(float(row[col]))
    return groups, bad


def median(groups, key, col):
    return statistics.median(groups[key][col])


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    paths = sys.argv[1:]
    names = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    loaded = [load(p) for p in paths]
    base = loaded[0][0]
    if not base:
        sys.exit(f"no rows with stage times in {paths[0]} (run with --stages --launch separate)")

    print(f"median ms per stage, baseline = {names[0]}")
    print(f"{'input':<10} {'n':>9} {'xfer':>7} " + " ".join(f"{s[:-3]:>9}" for s in STAGES) +
          f" {'refit %':>8}")
    for key in sorted(base, key=lambda k: (k[1], k[0])):
        med = {c: median(base, key, c) for c in STAGES + ["transfer_ms"]}
        total = sum(med[s] for s in STAGES)
        print(f"{key[0]:<10} {key[1]:>9} {med['transfer_ms']:>7.3f} " +
              " ".join(f"{med[s]:>9.3f}" for s in STAGES) +
              f" {100 * med['refit_ms'] / total:>7.1f}%")

    for name, (other, _) in zip(names[1:], loaded[1:]):
        print(f"\n{name} vs {names[0]}: refit and hierarchy (median ms, change), "
              "and the whole five-stage GPU build")
        print(f"{'input':<10} {'n':>9} {'refit':>9} {'change':>8} {'hierarchy':>10} {'change':>8} "
              f"{'build':>9} {'change':>8}")
        for key in sorted(base, key=lambda k: (k[1], k[0])):
            if key not in other:
                print(f"{key[0]:<10} {key[1]:>9}   (missing)")
                continue
            line = f"{key[0]:<10} {key[1]:>9}"
            for col in ("refit_ms", "hierarchy_ms"):
                b, o = median(base, key, col), median(other, key, col)
                width = 9 if col == "refit_ms" else 10
                line += f" {o:>{width}.3f} {100 * (o - b) / b:>+7.1f}%"
            b = sum(median(base, key, s) for s in STAGES)
            o = sum(median(other, key, s) for s in STAGES)
            line += f" {o:>9.3f} {100 * (o - b) / b:>+7.1f}%"
            print(line)

    bad = sum(b for _, b in loaded)
    if bad:
        print(f"\nWARNING: {bad} row(s) did not match the CPU reference")


if __name__ == "__main__":
    main()
