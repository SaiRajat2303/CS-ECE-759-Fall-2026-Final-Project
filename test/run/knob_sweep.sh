#!/usr/bin/env bash
# =============================================================================
# knob_sweep.sh -- test each knob of the main README separately, under Nsight
# Systems, with the LBVH from include/lbvh/ on the animated Stanford Dragon.
#
# One knob changes at a time; the others stay at the baseline
#   block_size=256  node_layout=aos  host_memory=pageable  launch_mode=separate
# and every run reads the same NUM_FRAMES (5) frames in the same order.
# Everything is compiled from scratch and run inside this job.
#
# Output, in results/knobs_<job id>/ at the repository root:
#   <knob>/<value>.nsys-rep   timeline
#   <knob>/<value>.csv        per-frame numbers
#   <knob>/<value>_stats/     nsys stats tables (kernels, API, memory, NVTX)
#   <knob>/<value>.log
#   summary.csv, run_info.txt, build_<variant>.log
#
# Before the first submission, on the LOGIN node:
#   test/3D_dragon/prefetch.sh
#   mkdir -p logs
# Submit from the repository root:
#   sbatch test/run/knob_sweep.sh
#   sbatch --export=ALL,KNOBS="block_size host_memory",MODE=wave test/run/knob_sweep.sh
# Options: NCU=1 (Nsight Compute reports, slow), GPU_METRICS=1, GRAPH_TRACE=node.
# =============================================================================

# ----------------------------- Slurm resources (EDIT ME) --------------------
#SBATCH --job-name=bvh-knobs
#SBATCH --partition=instruction
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out      # the logs/ dir must exist before sbatch
#SBATCH --error=logs/%x-%j.out

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "ERROR: submit this with sbatch; it compiles and runs on a compute node"; exit 1
fi

# ----------------------------- Modules (EDIT ME) ----------------------------
module load cuda          # nvcc, nsys, ncu
module load cmake         # needs >= 3.24

# ----------------------------- Settings -------------------------------------
SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
REPO_ROOT="${REPO_ROOT:-$(git -C "$SUBMIT_DIR" rev-parse --show-toplevel 2>/dev/null || echo "$SUBMIT_DIR")}"
SRC_DIR="$REPO_ROOT/test/3D_dragon"
ASSET_DIR="$REPO_ROOT/assets/graphics"
MESH="${MESH:-$ASSET_DIR/dragon_recon/dragon_vrip.ply}"
KNOBS="${KNOBS:-block_size node_layout host_memory launch_mode}"
MODE="${MODE:-explode}"                 # rigid | twist | wave | explode
NUM_FRAMES="${NUM_FRAMES:-5}"
AMOUNT="${AMOUNT:-1.0}"
CAM_RES="${CAM_RES:-1024}"
RND_RAYS="${RND_RAYS:-1048576}"
REPEATS="${REPEATS:-5}"
CUDA_ARCH="${CUDA_ARCH:-native}"
NCU="${NCU:-0}"
NCU_FRAMES="${NCU_FRAMES:-2}"
GPU_METRICS="${GPU_METRICS:-0}"
GRAPH_TRACE="${GRAPH_TRACE:-graph}"     # graph | node: how nsys records CUDA graphs
if (( NCU_FRAMES > NUM_FRAMES )); then NCU_FRAMES="$NUM_FRAMES"; fi
NCU_KERNELS='regex:traceKernel|refitTriKernel|triBoundsKernel|mortonKernel|hierarchyKernel'

RESULTS="$REPO_ROOT/results/knobs_$SLURM_JOB_ID"
SCRATCH="${TMPDIR:-/tmp}/bvh-knobs-$SLURM_JOB_ID"
FRAMES="$SCRATCH/frames"
mkdir -p "$RESULTS" "$SCRATCH"
trap 'rm -rf "$SCRATCH"' EXIT
failed=()

log() { echo "[$(date '+%H:%M:%S')] $*"; }

counterHint() {
    if grep -q "ERR_NVGPUCTRPERM" "$1" 2>/dev/null; then
        echo "  -> the driver blocks GPU performance counters for non-admin users on this node."
        echo "     Rerun without NCU/GPU_METRICS, or ask the cluster admins."
    fi
}

valuesOf() {
    case "$1" in
        block_size)  echo "128 256 512 1024" ;;
        node_layout) echo "aos soa" ;;
        host_memory) echo "pageable pinned unified unified_prefetch" ;;
        launch_mode) echo "separate graph" ;;
        *) return 1 ;;
    esac
}

# ----------------------------- Checks ---------------------------------------
for tool in nsys nvcc cmake; do
    command -v "$tool" > /dev/null || { echo "ERROR: $tool not found (module loaded?)"; exit 1; }
done
if [[ "$NCU" == 1 ]]; then
    command -v ncu > /dev/null || { echo "ERROR: NCU=1 but ncu not found"; exit 1; }
fi
[[ -f "$SRC_DIR/CMakeLists.txt" ]] || { echo "ERROR: $SRC_DIR/CMakeLists.txt not found; submit from the repository root"; exit 1; }
[[ -d "$SRC_DIR/_deps/tinyobjloader" && -d "$SRC_DIR/_deps/happly" ]] \
    || { echo "ERROR: $SRC_DIR/_deps is missing; run test/3D_dragon/prefetch.sh on the login node first"; exit 1; }
for k in $KNOBS; do
    valuesOf "$k" > /dev/null || { echo "ERROR: unknown knob '$k' (block_size|node_layout|host_memory|launch_mode)"; exit 1; }
done
case "$MODE" in rigid|twist|wave|explode) ;; *) echo "ERROR: unknown mode '$MODE'"; exit 1 ;; esac
if [[ ! -f "$MESH" && -f "$ASSET_DIR/dragon_recon.tar.gz" ]]; then
    log "Extracting $ASSET_DIR/dragon_recon.tar.gz"
    tar xzf "$ASSET_DIR/dragon_recon.tar.gz" -C "$ASSET_DIR"
fi
[[ -f "$MESH" ]] || { echo "ERROR: mesh not found: $MESH"; exit 1; }

{
    echo "job:      $SLURM_JOB_ID on $(hostname), $(date)"
    echo "commit:   $(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
    echo "mesh:     $MESH"
    echo "run:      knobs=[$KNOBS] mode=$MODE frames=$NUM_FRAMES amount=$AMOUNT cam=${CAM_RES}x${CAM_RES} rnd=$RND_RAYS repeats=$REPEATS"
    echo "baseline: block_size=256 node_layout=aos host_memory=pageable launch_mode=separate"
    echo "extras:   ncu=$NCU (frames=$NCU_FRAMES) gpu_metrics=$GPU_METRICS graph_trace=$GRAPH_TRACE"
    echo "nsys:     $(nsys --version)"
    echo "nvcc:     $(nvcc --version | tail -1)"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | sed 's/^/gpu:      /'
} | tee "$RESULTS/run_info.txt"

# ----------------------------- Build ----------------------------------------
# buildVariant BLOCK LAYOUT TARGET...
# Called as an `if` condition, where set -e is off: check each step explicitly.
buildVariant() {
    local block="$1" layout="$2"; shift 2
    local tag="b${block}_${layout}"
    local out="$RESULTS/build_$tag.log"
    log "Building $tag"
    if cmake -S "$SRC_DIR" -B "$SCRATCH/build/$tag" -DCMAKE_BUILD_TYPE=Release \
             -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
             -DLBVH_BLOCK_SIZE="$block" -DLBVH_LAYOUT="$layout" > "$out" 2>&1 \
       && cmake --build "$SCRATCH/build/$tag" -j "${SLURM_CPUS_PER_TASK:-8}" --target "$@" >> "$out" 2>&1
    then return 0; fi
    echo "ERROR: building $tag failed, see $out"; tail -20 "$out"
    return 1
}

buildVariant 256 aos make_frames bvh_cuda_bench || exit 1      # baseline, needed by every knob
if [[ " $KNOBS " == *" block_size "* ]]; then
    for b in 128 512 1024; do buildVariant "$b" aos bvh_cuda_bench || failed+=("build b${b}_aos"); done
fi
if [[ " $KNOBS " == *" node_layout "* ]]; then
    buildVariant 256 soa bvh_cuda_bench || failed+=("build b256_soa")
fi

# ----------------------------- Frames (once, shared by all runs) -------------
log "Generating $NUM_FRAMES '$MODE' frames"
"$SCRATCH/build/b256_aos/make_frames" "$MESH" "$MODE" "$NUM_FRAMES" "$FRAMES" --amount "$AMOUNT" \
    > "$RESULTS/make_frames.log" 2>&1 \
    || { echo "ERROR: make_frames failed, see $RESULTS/make_frames.log"; exit 1; }

# ----------------------------- One run per knob value ------------------------
runOne() {
    local knob="$1" value="$2"
    local block=256 layout=aos hostmem=pageable launch=separate
    case "$knob" in
        block_size)  block="$value" ;;
        node_layout) layout="$value" ;;
        host_memory) hostmem="$value" ;;
        launch_mode) launch="$value" ;;
    esac
    local exe="$SCRATCH/build/b${block}_${layout}/bvh_cuda_bench"
    local base="$RESULTS/$knob/$value" name="$knob=$value"
    mkdir -p "$RESULTS/$knob"
    if [[ ! -x "$exe" ]]; then echo "SKIP $name: not built"; failed+=("$name"); return 0; fi

    local args=(--cam-res "$CAM_RES" --rnd-rays "$RND_RAYS" --label "$name"
                --hostmem "$hostmem" --launch "$launch")
    local nsysArgs=(--trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true
                    --cuda-graph-trace="$GRAPH_TRACE")
    local reports=(cuda_gpu_kern_sum cuda_api_sum cuda_gpu_mem_time_sum cuda_gpu_mem_size_sum nvtx_sum)
    if [[ "$GPU_METRICS" == 1 ]]; then nsysArgs+=(--gpu-metrics-devices=all); fi
    if [[ "$knob" == host_memory ]]; then
        nsysArgs+=(--cuda-um-cpu-page-faults=true --cuda-um-gpu-page-faults=true)
        reports+=(um_sum)
    fi

    log "[$name] nsys"
    local status=0
    nsys profile "${nsysArgs[@]}" --output="$base" \
        "$exe" "$FRAMES/frame_%04d.ply" "$NUM_FRAMES" "$base.csv" --repeats "$REPEATS" "${args[@]}" \
        > "$base.log" 2>&1 || status=$?
    tr '\r' '\n' < "$base.log" | grep -E '^frame' || true
    if (( status != 0 )) || [[ ! -f "$base.nsys-rep" ]]; then
        echo "ERROR: $name failed (exit $status), see $base.log"; tail -5 "$base.log"
        counterHint "$base.log"
        failed+=("$name"); return 0
    fi

    mkdir -p "${base}_stats"
    local r
    for r in "${reports[@]}"; do            # one call each, so one bad report loses only itself
        nsys stats --report "$r" --format csv --force-overwrite=true \
            --output "${base}_stats/$value" "$base.nsys-rep" >> "${base}_stats/nsys_stats.log" 2>&1 \
            || echo "WARNING: [$name] nsys stats $r failed, see ${base}_stats/nsys_stats.log"
        if ! compgen -G "${base}_stats/*${r}*.csv" > /dev/null; then
            echo "NOTE: [$name] no $r table (nothing recorded, or failed)"
        fi
    done
    rm -f "$base.sqlite"                     # large; nsys stats recreates it if needed

    if [[ ! -f "$RESULTS/summary.csv" ]]; then
        echo "knob,value,$(head -1 "$base.csv")" > "$RESULTS/summary.csv"
    fi
    tail -n +2 "$base.csv" | sed "s/^/$knob,$value,/" >> "$RESULTS/summary.csv"

    if [[ "$NCU" == 1 ]]; then
        log "[$name] ncu ($NCU_FRAMES frames)"
        status=0
        ncu --target-processes all --kernel-name "$NCU_KERNELS" \
            --section LaunchStats --section Occupancy --section SpeedOfLight \
            --section MemoryWorkloadAnalysis --section MemoryWorkloadAnalysis_Tables \
            --section SourceCounters --section WarpStateStats --section SchedulerStats \
            --import-source yes --force-overwrite -o "${base}_ncu" \
            "$exe" "$FRAMES/frame_%04d.ply" "$NCU_FRAMES" "${base}_ncu.csv" --repeats 1 "${args[@]}" \
            > "${base}_ncu.log" 2>&1 || status=$?
        if (( status != 0 )) || [[ ! -f "${base}_ncu.ncu-rep" ]]; then
            echo "ERROR: ncu failed for $name (exit $status), see ${base}_ncu.log"
            counterHint "${base}_ncu.log"
            failed+=("$name ncu")
        fi
    fi
}

for knob in $KNOBS; do
    for value in $(valuesOf "$knob"); do runOne "$knob" "$value"; done
done

# ----------------------------- Sanity checks ---------------------------------
# Columns are looked up by name. Every knob must give the same tree, so SAH per
# frame and strategy must agree, and refit must find the same hits as rebuild.
if [[ -f "$RESULTS/summary.csv" ]]; then
    awk -F, 'NR==1 { for (i=1;i<=NF;i++) c[$i]=i; next }
        { key=$c["frame"] "/" $c["strategy"]; s=$c["sah"]; tol=1e-3*(s<0?-s:s)
          if (!(key in ref)) ref[key]=s
          else if (s-ref[key]>tol || ref[key]-s>tol) { print "WARNING: SAH differs at " key " for " $1 "=" $2 ": " s " vs " ref[key]; bad=1 }
          if ($c["mismatch_vs_rebuild"]+0>0) { print "WARNING: " $c["mismatch_vs_rebuild"] " mismatches at " key " for " $1 "=" $2; bad=1 } }
        END { if (!bad) print "All runs agree: same SAH, 0 mismatches" }' \
        "$RESULTS/summary.csv" | tee "$RESULTS/check.txt"
fi

log "Results in $RESULTS:"
find "$RESULTS" -name '*.nsys-rep' | sort
if (( ${#failed[@]} )); then
    printf 'FAILED: %s\n' "${failed[@]}"
    exit 1
fi
