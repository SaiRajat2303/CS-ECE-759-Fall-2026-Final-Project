#!/usr/bin/env bash
# Step 2 of refit-optimization-progress.md: how much of the build is refit,
# and what does the reader-side acquire fence (step 1) cost?
#
#   mkdir -p logs && sbatch scripts/refit_share.sbatch
#   sbatch --export=ALL,BLOCK=512 scripts/refit_share.sbatch
#
# Builds two binaries of the default variant (BLOCK, aos, default, r0):
#   acquire     the fixed refit (reader-side fence), the normal binary in bin/
#   noacquire   the old refit (-DLBVH_REFIT_ACQUIRE=0), kept out of bin/ so the
#               sweep never picks it up
# runs both with per-stage CUDA-event timing, and prints the summary of
# scripts/stage_share.py. Also prints the per-kernel summary of the existing
# dragon profile (results/explode_60) if nsys is available.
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
# from Euler's nvidia/cuda module (which also provides nsys).
module load conda/miniforge gcc/13.2.0 2>/dev/null || true
if [ -f cuda-toolchain/env.sh ]; then source cuda-toolchain/env.sh; fi
command -v nvcc >/dev/null || module load nvidia/cuda 2>/dev/null || module load cuda 2>/dev/null || true
for tool in nvcc g++ python3; do
  command -v "$tool" >/dev/null || { echo "missing $tool (see README.md, Build)"; exit 1; }
done

BLOCK=${BLOCK:-256}
SIZES=${SIZES:-"1000000 10000000 30000000"}
DISTS=${DISTS:-"uniform clusters surface"}
REPS=${REPS:-10}
OUT=results/refit_share/${SLURM_JOB_ID:-local}_b${BLOCK}
mkdir -p "$OUT"

echo "host=$(hostname) commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown) block=$BLOCK"
nvidia-smi --query-gpu=name,clocks.current.sm,temperature.gpu --format=csv,noheader || true

ACQ=bin/lbvh_b${BLOCK}_aos_default_r0
NOACQ_DIR=build/noacquire_b${BLOCK}
echo "nvcc: $(nvcc --version | tail -1)"
make -s -j"${SLURM_CPUS_PER_TASK:-4}" BLOCK="$BLOCK"
make -s -j"${SLURM_CPUS_PER_TASK:-4}" BLOCK="$BLOCK" OBJ="$NOACQ_DIR" BIN="$NOACQ_DIR/lbvh" EXTRA_NVCCFLAGS=-DLBVH_REFIT_ACQUIRE=0

# Both binaries for each input, in random order, so clock drift does not
# favour one of them. One CSV per binary (the CSV has no column for this).
for n in $SIZES; do
  for dist in $DISTS; do
    for pair in $(printf '%s\n' "acquire:$ACQ" "noacquire:$NOACQ_DIR/lbvh" | shuf); do
      name=${pair%%:*}
      bin=${pair#*:}
      "$bin" --n "$n" --dist "$dist" --seed 1 --reps "$REPS" --warmup 3 \
        --hostmem pinned --launch separate --stages --verify --csv "$OUT/$name.csv"
    done
  done
done

python3 scripts/stage_share.py "$OUT/acquire.csv" "$OUT/noacquire.csv" | tee "$OUT/summary.txt"

# Refit share in the dragon update path, from the profile already in the repo.
command -v nsys >/dev/null || module load nvidia/cuda 2>/dev/null || true
if command -v nsys >/dev/null; then
  nsys stats --report cuda_gpu_kern_sum results/explode_60/bvh_explode.nsys-rep \
    | tee "$OUT/dragon_kernels.txt"
else
  echo "nsys not available: run 'nsys stats --report cuda_gpu_kern_sum results/explode_60/bvh_explode.nsys-rep' by hand"
fi
