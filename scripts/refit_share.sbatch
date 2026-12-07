#!/usr/bin/env bash
# Refit timing on Euler: how much of the build is refit, and how the refit
# hand-off variants compare.
#
#   mkdir -p logs && sbatch scripts/refit_share.sbatch            # fence vs smem
#   sbatch --export=ALL,BLOCK=1024 scripts/refit_share.sbatch
#   sbatch --export=ALL,VARIANTS="fence noacquire" scripts/refit_share.sbatch
#
# Variants of the default binary (BLOCK, aos, default, r0); the first one is
# the baseline of the summary:
#   fence      global counters, release + acquire fences  bin/lbvh_b<B>_aos_default_r0
#   smem       shared-memory counters for block-local     bin/lbvh_b<B>_aos_default_r0_smem
#              nodes, acq_rel atomics (make REFIT=smem)
#   noacquire  fence without the acquire fence, for       build/noacquire_b<B>/lbvh
#              measuring that fence only (not in bin/,
#              so the sweep never picks it up)
# All variants run on every input in random order, with per-stage CUDA-event
# timing and --verify, and scripts/stage_share.py prints the summary.
# For the dragon update path use test/run/bvh_bench.sh (REFIT=fence|smem).
#SBATCH --job-name=lbvh-refit-share
#SBATCH --partition=instruction
#SBATCH --gres=gpu:rtx4000ada:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=logs/refit_share_%j.out
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"

# Toolchain: a recent g++ and Python from modules (README.md); nvcc from
# cuda-toolchain/ (scripts/setup_cuda_toolchain.sh) if it was installed, else
# from Euler's nvidia/cuda module.
module load conda/miniforge gcc/13.2.0 2>/dev/null || true
if [ -f cuda-toolchain/env.sh ]; then source cuda-toolchain/env.sh; fi
command -v nvcc >/dev/null || module load nvidia/cuda 2>/dev/null || module load cuda 2>/dev/null || true
for tool in nvcc g++ python3; do
  command -v "$tool" >/dev/null || { echo "missing $tool (see README.md, Build)"; exit 1; }
done

BLOCK=${BLOCK:-256}
VARIANTS=${VARIANTS:-"fence smem"}
SIZES=${SIZES:-"1000000 10000000 30000000"}
DISTS=${DISTS:-"uniform clusters surface"}
REPS=${REPS:-10}
OUT=results/refit_share/${SLURM_JOB_ID:-local}_b${BLOCK}
mkdir -p "$OUT"

echo "host=$(hostname) commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown) block=$BLOCK variants=[$VARIANTS]"
nvidia-smi --query-gpu=name,clocks.current.sm,temperature.gpu --format=csv,noheader || true
echo "nvcc: $(nvcc --version | tail -1)"

# Build every variant; remember its binary.
JOBS=${SLURM_CPUS_PER_TASK:-4}
declare -A BIN
for v in $VARIANTS; do
  case "$v" in
    fence)
      make -s -j"$JOBS" BLOCK="$BLOCK"
      BIN[$v]=bin/lbvh_b${BLOCK}_aos_default_r0 ;;
    smem)
      make -s -j"$JOBS" BLOCK="$BLOCK" REFIT=smem
      BIN[$v]=bin/lbvh_b${BLOCK}_aos_default_r0_smem ;;
    noacquire)
      dir=build/noacquire_b${BLOCK}
      make -s -j"$JOBS" BLOCK="$BLOCK" OBJ="$dir" BIN="$dir/lbvh" EXTRA_NVCCFLAGS=-DLBVH_REFIT_ACQUIRE=0
      BIN[$v]=$dir/lbvh ;;
    *) echo "unknown variant '$v' (fence | smem | noacquire)"; exit 1 ;;
  esac
done

# All variants for each input, in random order, so clock drift does not
# favour one of them. One CSV per variant.
for n in $SIZES; do
  for dist in $DISTS; do
    for v in $(printf '%s\n' $VARIANTS | shuf); do
      "${BIN[$v]}" --n "$n" --dist "$dist" --seed 1 --reps "$REPS" --warmup 3 \
        --hostmem pinned --launch separate --stages --verify --csv "$OUT/$v.csv"
    done
  done
done

csvs=()
for v in $VARIANTS; do csvs+=("$OUT/$v.csv"); done
python3 scripts/stage_share.py "${csvs[@]}" | tee "$OUT/summary.txt"

