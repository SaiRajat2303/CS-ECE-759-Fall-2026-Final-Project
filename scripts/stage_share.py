#!/usr/bin/env python3
"""Per-stage share of the GPU build, from CSVs written with --stages.

    python3 scripts/stage_share.py FIXED.csv [BASELINE.csv]

For every (input, n): the median time of each stage over all reps, and the
refit share of the five GPU stages (bounds + morton + sort + hierarchy +
refit; the host-to-device transfer is reported but not counted). With a
second CSV, also the refit median of that file and the difference, e.g. the
cost of the reader-side acquire fence (scripts/refit_share.sbatch).
Standard library only.
"""
import csv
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


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    fixed, bad = load(sys.argv[1])
    base, badBase = load(sys.argv[2]) if len(sys.argv) == 3 else ({}, 0)
    if not fixed:
        sys.exit(f"no rows with stage times in {sys.argv[1]} (run with --stages --launch separate)")

    head = f"{'input':<10} {'n':>9} {'xfer':>7} " + " ".join(
        f"{s[:-3]:>9}" for s in STAGES) + f" {'refit %':>8}"
    if base:
        head += f" {'refit base':>10} {'diff':>8}"
    print("median ms per stage" + (" (second file = baseline)" if base else ""))
    print(head)
    for key in sorted(fixed, key=lambda k: (k[1], k[0])):
        med = {c: statistics.median(v) for c, v in fixed[key].items()}
        total = sum(med[s] for s in STAGES)
        line = f"{key[0]:<10} {key[1]:>9} {med['transfer_ms']:>7.3f} " + " ".join(
            f"{med[s]:>9.3f}" for s in STAGES) + f" {100 * med['refit_ms'] / total:>7.1f}%"
        if base and key in base:
            b = statistics.median(base[key]["refit_ms"])
            line += f" {b:>10.3f} {100 * (med['refit_ms'] - b) / b:>+7.1f}%"
        print(line)
    if bad or badBase:
        print(f"WARNING: {bad + badBase} row(s) did not match the CPU reference")


if __name__ == "__main__":
    main()
