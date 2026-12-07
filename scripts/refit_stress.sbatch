#!/usr/bin/env bash
# Correctness stress test of the smem refit hand-off on the GPU.
#
#   mkdir -p logs && sbatch scripts/refit_stress.sbatch
#   sbatch --export=ALL,SEEDS="1 2 3 4 5 6",REPS=10 scripts/refit_stress.sbatch   # needs more --time
#
# A wrong scope choice in the refit hand-off tends to fail only on some runs,
# so one passing run proves little. This job builds the smem variant for every
# block size and node layout and checks the tree against the CPU reference
# after EVERY build (--verify-every), over all distributions, sizes that are
# not multiples of any block size, several seeds, and both launch modes.
# Exit code 3 from the driver means a tree mismatch; any failure is listed at
# the end and makes the job fail.
#SBATCH --job-name=lbvh-refit-stress
#SBATCH --partition=instruction
#SBATCH --gres=gpu:rtx4000ada:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=logs/refit_stress_%j.out
set -uo pipefail   # no -e: keep going after a failing run and report all of them

cd "${SLURM_SUBMIT_DIR:-$PWD}"

# Toolchain, as in scripts/refit_share.sbatch.
module load conda/miniforge gcc/13.2.0 2>/dev/null || true
if [ -f cuda-toolchain/env.sh ]; then source cuda-toolchain/env.sh; fi
command -v nvcc >/dev/null || module load nvidia/cuda 2>/dev/null || module load cuda 2>/dev/null || true
for tool in nvcc g++; do
  command -v "$tool" >/dev/null || { echo "missing $tool (see README.md, Build)"; exit 1; }
done

BLOCKS=${BLOCKS:-"128 256 512 1024"}
LAYOUTS=${LAYOUTS:-"aos soa"}
DISTS=${DISTS:-"uniform gaussian clusters surface duplicates"}
SIZES=${SIZES:-"2 1000 100003 1000003"}   # primes and n=2: partial last blocks
SEEDS=${SEEDS:-"1 2 3"}
REPS=${REPS:-5}
OUT=results/refit_stress/${SLURM_JOB_ID:-local}
mkdir -p "$OUT"

echo "host=$(hostname) commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
nvidia-smi --query-gpu=name,clocks.current.sm,temperature.gpu --format=csv,noheader || true
echo "nvcc: $(nvcc --version | tail -1)"

bins=()
for b in $BLOCKS; do
  for l in $LAYOUTS; do
    make -s -j"${SLURM_CPUS_PER_TASK:-4}" BLOCK="$b" LAYOUT="$l" REFIT=smem || { echo "build failed: $b $l"; exit 1; }
    bins+=("bin/lbvh_b${b}_${l}_default_r0_smem")
  done
done

runs=0
failures=()
for bin in "${bins[@]}"; do
  for n in $SIZES; do
    for dist in $DISTS; do
      for seed in $SEEDS; do
        runs=$((runs + 1))
        if ! "$bin" --n "$n" --dist "$dist" --seed "$seed" --reps "$REPS" --warmup 0 --warmup-ms 0 \
             --hostmem pinned --launch separate,graph --verify-every --csv "$OUT/stress.csv" \
             2>> "$OUT/errors.log"; then
          failures+=("$bin --n $n --dist $dist --seed $seed")
        fi
      done
    done
  done
done

builds=$((runs * REPS * 2))   # two launch modes per run
echo "runs: $runs, checked builds: $builds, failing runs: ${#failures[@]}"
if [ ${#failures[@]} -gt 0 ]; then
  printf 'FAILED: %s\n' "${failures[@]}"
  echo "details: $OUT/errors.log"
  exit 1
fi
echo "PASS: every smem tree matched the CPU reference"
