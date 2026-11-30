#!/usr/bin/env bash
#SBATCH -J lbvh_counters
#SBATCH -p instruction
#SBATCH --gres=gpu:rtx4000ada:1
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 0-00:30:00
#SBATCH -o counters_%j.out
#SBATCH -e counters_%j.out

# Nsight Compute counters for the tree-building kernels: L2 hit rate, DRAM bytes and active threads per warp.
# Each input is built once per method and layout, in two cache modes:
#   all   ncu empties the caches before each kernel, so every kernel starts cold
#   none  caches are left alone; passes of the same kernel can warm each other, so treat it as a cross-check
# Submit from the repository root, with the meshes in data/meshes/:  sbatch scripts/counters.sbatch
# Resume:  sbatch --export=ALL,RUN_DIR=results/counters_<jobid> scripts/counters.sbatch

if ! command -v module >/dev/null 2>&1; then
  for f in /usr/share/lmod/lmod/init/bash /etc/profile.d/lmod.sh /etc/profile.d/modules.sh; do
    [ -f "$f" ] && . "$f" && break
  done
fi
module load nvidia/cuda/13.0.0 || exit 1
set -u
cd "${SLURM_SUBMIT_DIR:?run through sbatch}"
command -v ncu >/dev/null || { echo "ncu not found" >&2; exit 1; }

DIR="${RUN_DIR:-results/counters_${SLURM_JOB_ID}}"
read -ra LAYOUTS <<< "${LAYOUTS:-aos soa}"
read -ra MESHES <<< "${MESHES-armadillo dragon asian_dragon}"
read -ra LOGSIZES <<< "${LOGSIZES-17 18 19 20}"
read -ra CACHES <<< "${CACHES:-all none}"
MESH_DIR=${MESH_DIR:-data/meshes}
ARCH=${ARCH:-sm_89}
METRICS=dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,lts__t_sector_op_read_hit_rate.pct,lts__t_sector_op_write_hit_rate.pct,smsp__thread_inst_executed_per_inst_executed.ratio
KERNELS='regex:^(hierarchyKernel|refitKernel|refitBoxKernel|onePassKernel|onePassBoxKernel)$'
mkdir -p "$DIR" || exit 1
for m in "${MESHES[@]}"; do
  [[ -f "$MESH_DIR/$m.ply" ]] || { echo "missing $MESH_DIR/$m.ply" >&2; exit 1; }
done

for l in "${LAYOUTS[@]}"; do
  make -B ARCH="$ARCH" LAYOUT="$l" || exit 1
done

{
  echo "job=${SLURM_JOB_ID} node=$(hostname) commit=$(git rev-parse --short HEAD 2>/dev/null || cat COMMIT 2>/dev/null || echo unknown) start=$(date -Is)"
  ncu --version | tail -1
  nvidia-smi --query-gpu=name,pci.bus_id,driver_version --format=csv,noheader
  "./bin/lbvh_b256_${LAYOUTS[0]}_default_r0" --info
} | tee -a "$DIR/run_info.txt"

inputs=()
for k in "${LOGSIZES[@]}"; do inputs+=("uniform $k"); done
for m in "${MESHES[@]}"; do inputs+=("mesh $m"); done

failed=0
first=1
for cache in "${CACHES[@]}"; do
  for in_ in "${inputs[@]}"; do
    read -r kind k <<< "$in_"
    if [[ $kind == mesh ]]; then input=(--mesh "$MESH_DIR/$k.ply"); else input=(--n $((1 << k)) --dist uniform --seed 1); fi
    for l in "${LAYOUTS[@]}"; do
      for a in karras onepass; do
        base="$DIR/${cache}_${l}_${a}_${kind}_${k}"
        [[ -f "$base.done" ]] && continue
        rm -f "$base.ncu.csv" "$base.app.csv"
        # No warm-up and one build, so ncu sees each tree kernel exactly once.
        if ncu --metrics "$METRICS" --kernel-name "$KERNELS" --cache-control "$cache" --target-processes all \
             --csv --page raw --print-units base --log-file "$base.ncu.csv" \
             "./bin/lbvh_b256_${l}_default_r0" "${input[@]}" --reps 1 --warmup 0 --warmup-ms 0 --algo "$a" \
             --hostmem pinned --launch separate --verify --csv "$base.app.csv" > "$base.log" 2>&1 \
           && python3 analysis/counters_summary.py --check "$base.ncu.csv" "$a"; then
          touch "$base.done"
        else
          echo "FAILED: $base"
          tail -n 15 "$base.log"
          [[ -f "$base.ncu.csv" ]] && head -n 15 "$base.ncu.csv"
          failed=1
          # A broken first case would repeat in every other one.
          [[ $first == 1 ]] && exit 1
        fi
        first=0
      done
    done
  done
  echo "cache mode $cache finished $(date -Is)"
done

python3 analysis/counters_summary.py "$DIR" | tee "$DIR/summary.txt"
echo "results in $DIR"
exit $failed
