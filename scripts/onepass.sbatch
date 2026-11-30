#!/usr/bin/env bash
#SBATCH -J lbvh_onepass
#SBATCH -p instruction
#SBATCH --gres=gpu:rtx4000ada:1
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 0-00:25:00
#SBATCH -o onepass_%j.out
#SBATCH -e onepass_%j.out

# Karras (hierarchy + refit) against the one-pass build, in one job so the two are comparable.
# The main inputs are triangle meshes; a few generated point sizes are kept to compare against earlier runs.
# Submit from the repository root, with the meshes in data/meshes/:  sbatch scripts/onepass.sbatch
# Resume a run that hit the time limit:  sbatch --export=ALL,RUN_DIR=results/onepass_<jobid> scripts/onepass.sbatch
# Also record one Nsight Systems report per method:  sbatch --export=ALL,NSYS=1 scripts/onepass.sbatch

if ! command -v module >/dev/null 2>&1; then
  for f in /usr/share/lmod/lmod/init/bash /etc/profile.d/lmod.sh /etc/profile.d/modules.sh; do
    [ -f "$f" ] && . "$f" && break
  done
fi
module load nvidia/cuda/13.0.0 || exit 1
set -u
cd "${SLURM_SUBMIT_DIR:?run through sbatch}"

DIR="${RUN_DIR:-results/onepass_${SLURM_JOB_ID}}"
NODE="${SLURMD_NODENAME:-$(hostname)}"
read -ra LAYOUTS <<< "${LAYOUTS:-aos soa}"
read -ra MESHES <<< "${MESHES-bunny armadillo dragon happy asian_dragon}"
MESH_DIR=${MESH_DIR:-data/meshes}
read -ra DISTS <<< "${DISTS-uniform}"
read -ra LOGSIZES <<< "${LOGSIZES-18 19}"
ARCH=${ARCH:-sm_89}
ROUNDS=${ROUNDS:-3}
REPS=${REPS:-15}
mkdir -p "$DIR" || exit 1
for m in "${MESHES[@]}"; do
  [[ -f "$MESH_DIR/$m.ply" ]] || { echo "missing $MESH_DIR/$m.ply (unpack meshes.tar.gz into data/)" >&2; exit 1; }
done

if git rev-parse --short HEAD >/dev/null 2>&1; then
  COMMIT=$(git rev-parse --short HEAD)
  [[ -n "$(git status --porcelain --untracked-files=no)" ]] && COMMIT="${COMMIT}-dirty"
else
  COMMIT=$(cat COMMIT 2>/dev/null || echo unknown)
fi

{
  echo "job=${SLURM_JOB_ID} node=${NODE} commit=${COMMIT} start=$(date -Is)"
  nvcc --version | tail -1
  nvidia-smi --query-gpu=name,pci.bus_id,driver_version,clocks_event_reasons.active --format=csv,noheader
  echo "jobs on this node: $(squeue -w "$NODE" -h -t RUNNING -O JobID | wc -l)"
} | tee -a "$DIR/run_info.txt"

for l in "${LAYOUTS[@]}"; do
  make -B ARCH="$ARCH" LAYOUT="$l" || exit 1
done

# Which card this is: L2 size and SM count from the CUDA runtime, power and clock limits from the driver.
"./bin/lbvh_b256_${LAYOUTS[0]}_default_r0" --info | tee -a "$DIR/run_info.txt"
nvidia-smi -q -d POWER,CLOCK > "$DIR/gpu_query.txt"

TELEM="$DIR/telemetry.log"
[[ -s "$TELEM" ]] || echo "ts_ms,sm_clock_mhz,power_w,temp_c,throttle" > "$TELEM"
( while true; do
    echo "$(date +%s%3N),$(nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active \
      --format=csv,noheader,nounits | head -1 | tr -d ' ')"
    sleep 1
  done ) >> "$TELEM" &
TELEM_PID=$!
trap 'kill $TELEM_PID 2>/dev/null' EXIT

# Every round covers the whole matrix in a new random order, so a run cut short still has complete rounds.
failed=0
for ((r = 1; r <= ROUNDS; r++)); do
  cases=()
  for l in "${LAYOUTS[@]}"; do
    for m in "${MESHES[@]}"; do cases+=("$l mesh $m"); done
    for d in "${DISTS[@]}"; do for k in "${LOGSIZES[@]}"; do cases+=("$l $d $k"); done; done
  done
  while read -r l d k <&3; do
    if [[ $d == mesh ]]; then
      input=(--mesh "$MESH_DIR/$k.ply")
    else
      input=(--n $((1 << k)) --dist "$d" --seed 1)
    fi
    out="$DIR/r${r}_${l}_${d}_${k}.csv"
    [[ -f "$out.done" ]] && continue
    rm -f "$out"
    echo "$(date +%s%3N),$r,$l,$d,$k" >> "$DIR/order.log"
    if ./bin/lbvh_b256_${l}_default_r0 "${input[@]}" --reps $REPS --warmup 2 --warmup-ms 300 \
         --algo all --hostmem pinned --launch separate --stages --shuffle --verify --csv "$out"; then
      touch "$out.done"
    else
      echo "FAILED: round=$r layout=$l input=$d $k"
      failed=1
    fi
  done 3< <(printf '%s\n' "${cases[@]}" | shuf)
  echo "round $r finished $(date -Is)"
done

if [[ "${NSYS:-0}" == 1 ]]; then
  for a in karras onepass; do
    nsys profile --trace=cuda,nvtx --force-overwrite=true -o "$DIR/nsys_$a" \
      ./bin/lbvh_b256_aos_default_r0 --n $((1 << 20)) --dist uniform --reps 5 \
      --algo $a --hostmem pinned --launch separate || failed=1
  done
fi

python3 analysis/onepass_summary.py "$DIR" | tee "$DIR/summary.txt"
echo "results in $DIR"
exit $failed
