# Refit optimization: progress

Tracks the work on the idea in [`refit-scoped-optimization.md`](refit-scoped-optimization.md)
(scoped synchronization for block-local nodes in the refit stage). That file
holds the design; this one holds what we checked, what we changed, what we
measured, and what comes next.

| Step | What | Status |
| --- | --- | --- |
| 0 | Check the design against the code | **Done** (2026-12-06) |
| 1 | Fix the missing reader-side acquire in both refit kernels | **Done** (2026-12-06), CPU-tested, not yet compiled with nvcc or run on a GPU |
| 2 | Measure refit's share of the build, and what the fix costs | **Ready to run** on Euler: `sbatch scripts/refit_share.sbatch` |
| 3 | `smem` variant: block-scope shared-memory counters for block-local nodes | **Planned.** Go/no-go depends on step 2 |

---

## Step 0: is the design implementable? (yes)

### The design's preconditions, checked against the code

| Design says | What the code shows |
| --- | --- |
| §1: the reader side has no acquire | **Correct.** In `refitBody` (`include/lbvh/kernels_impl.h`) and `refitTriBody` (`include/lbvh/tri_impl.h`), the only fence is before the `atomicAdd`. The thread that arrives second then reads the sibling's box with nothing ordering that read after the atomic. Fixed in step 1. |
| §5: one leaf per thread, `i = blockIdx.x*blockDim.x+threadIdx.x` | **Holds,** in `refitKernel` (`src/kernels.cu`) and `refitTriKernel` (`test/3D_dragon/lbvh_user_bvh.cuh`). Both launch with `LBVH_BLOCK_SIZE` (`src/builder.cu`, `lbvh_user_bvh.cuh:156,193`), so the locality test can use the compile-time constant. |
| §9: does `hierarchyKernel` store each node's range? | **No.** `hierarchyBody` computes `first`/`last` and then throws them away. Step 3 needs that information stored (see below). |
| §5: internal node `p` is always an endpoint of its range | **Holds.** The Karras construction guarantees it, and we checked it explicitly on 15 inputs (5 distributions × 100K, 1M, 10M points). So the shared-memory slot `p − blockIdx.x·BLOCK` is unique and lies in `[0, BLOCK)`. |
| §5: partial last block | **Needs a change.** The kernels test `if (i < n)` before calling the body. To add the initial `__syncthreads()`, that check has to move after the shared counters are set up. |
| §4.1: `cuda::atomic_ref` with `acq_rel` | **Available** with CUDA 13 on sm_89. But the refit bodies are also compiled with g++ for the CPU tests, so this has to sit behind `__CUDA_ARCH__`, as the existing `atomicFetchInc` does. |

**Mixing the two scopes at the boundary is safe.** The design doesn't argue
this, but it holds. At a node that spans blocks, the second thread reads the
sibling's box. That box was written by the thread arriving from the other side,
which is the same thread doing the device-scope release, so that release covers
it. Nothing written under block-scope operations ever needs to be visible
across blocks.

### Upper bound on the gain: fraction of block-local internal nodes

This is computed on the CPU with the real `hierarchyBody`. A node counts as
block-local when its whole leaf range falls inside one block. Every internal
node gets exactly two arrivals, so this is also the fraction of refit atomics
and fences that step 3 would move from device scope to block scope (shared
memory).

| Block size | 128 | 256 | 512 | 1024 |
| --- | --- | --- | --- | --- |
| Block-local fraction (uniform, gaussian, clusters, surface, duplicates; 100K–10M points) | 94–96% | 96–98% | 98–99% | 99% |

That's roughly 8 nodes spanning blocks per block boundary at block size 256.
There is plenty of room for a gain, **if** the device-scope fences and
atomics are a meaningful part of refit time. Step 2 answers that.

---

## Step 1: reader-side acquire (done)

### What changed

- **`include/lbvh/kernels_impl.h`:** a new helper, `acquireStores()`, which is
  `__threadfence()` on the device and nothing on the host. `refitBody` calls it
  right after winning the counter, before it reads the sibling's box.
- **`include/lbvh/tri_impl.h`:** the same call in `refitTriBody`, which covers
  the dragon benchmark's rebuild and update paths.
- **`LBVH_REFIT_ACQUIRE`:** a compile-time switch, default 1. Building with
  `-DLBVH_REFIT_ACQUIRE=0` removes the fence again. It exists **only** so
  step 2 can measure what the fix costs. Never use it for real results.

The handoff is now the textbook message-passing pattern:

```
writer (first to arrive)          reader (second to arrive)
  store own box                     ...
  __threadfence()   (release)       atomicAdd(&flags[p]) returns 1
  atomicAdd(&flags[p])  -> 0, stop  __threadfence()   (acquire)   <- new
                                    load sibling box (__ldcg), merge, climb
```

### Why it's needed

`atomicAdd` is a relaxed atomic. Without the acquire fence, the CUDA memory
model doesn't guarantee the sibling-box loads happen after the atomic. The
compiler or the hardware could issue them earlier and see a stale box. `__ldcg`
only bypasses L1; it doesn't order anything. The old code worked in practice,
but it wasn't guaranteed to.

On the host (CPU tests), `atomicFetchInc` is a sequentially consistent
`__atomic_fetch_add`, which already acts as an acquire. The emulated build was
already correct, so the host version is a no-op.

### Expected cost

The fence runs once per climb step, only on the thread that continues. There
are n−1 such steps per refit (one per internal node), on about half as many
threads as the existing writer fence. Step 2 measures it.

### Verification

- `make test`: 354 cases per layout, 0 failures. This only shows the host
  path is unchanged; the CPU can't test the GPU memory model.
- **Not yet done:** compiling with nvcc (no nvcc on the dev machine) and GPU
  runs with `--verify`. `scripts/refit_share.sbatch` does both.

---

## Step 2: refit's share of the build (ready to run)

### What to run

```bash
mkdir -p logs && sbatch scripts/refit_share.sbatch                 # BLOCK=256
sbatch --export=ALL,BLOCK=1024 scripts/refit_share.sbatch          # optional
```

The job:

1. Builds the default variant twice:
   - `bin/lbvh_b256_aos_default_r0`, with the fix;
   - `build/noacquire_b256/lbvh`, without it. This one is kept out of `bin/`
     so the sweep never picks it up.
2. Runs both on 1M / 10M / 30M points × uniform / clusters / surface, in
   random order, with `--stages --launch separate --hostmem pinned --verify`
   and 10 reps.
3. Prints `scripts/stage_share.py`'s summary: the median time of each stage,
   **refit's share of the five GPU stages**, and **refit time with the fix vs.
   without it**. Everything goes to `results/refit_share/<job>_b<BLOCK>/`.
4. If `nsys` is available after `module load cuda`, prints the per-kernel
   summary of the dragon profile already in the repo,
   `results/explode_60/bvh_explode.nsys-rep`. That profile is from commit
   `bf43f84`, before the fix. It shows how much of the dragon `update_ms`
   (about 1.33 ms per frame for 871K triangles) is `refitTriKernel` and how
   much is `triBoundsKernel` plus the flag memset.

To see the fix's effect on the dragon path, re-run
`sbatch --export=ALL,MODES="explode",NUM_FRAMES=20 test/run/bvh_bench.sh` and
compare `update_ms` with `results/explode_60/bvh_explode.csv`.

### Decision rule for step 3

Go ahead with step 3 if **both** of these hold:

- **Refit matters.** Refit is at least about 20% of the five GPU stages at
  10M points or more, **or** `refitTriKernel` is most of the dragon
  `update_ms`. (Update is triangle boxes plus refit, so the latter is
  likely.)
- **Fences matter.** Adding the acquire fence costs a measurable amount of
  refit time, say 3% or more. Step 3 makes about 97% of the fences and
  atomics block-scope. If one extra device-scope fence per step is free, the
  existing ones probably are too, and the time is going elsewhere: warp
  divergence during the climb, or memory latency on the parent/child loads.

If refit matters but the fences don't, step 3 is the wrong lever. Record that
result: "correct, but not worth it" is a valid finding for the report.

### Results

_Fill in from `results/refit_share/*/summary.txt` and `dragon_kernels.txt`._

| Input | n | refit ms (fixed) | refit share | refit ms (no acquire) | fix cost |
| --- | --- | --- | --- | --- | --- |
| | | | | | |

Dragon (`results/explode_60`, before the fix): `refitTriKernel` = __ ms of
__ ms per update.

---

## Step 3: `smem` variant (planned)

Start with only two values of a new compile-time knob, `REFIT_SYNC`: `fence`
(today's code with the step 1 fix) and `smem`. Leave `acqrel`/`scoped` from
the design's §6 for later. Adding all four would turn the 16 compiled variants
into 64 and make the sweep 4× longer.

### Changes

1. **Store locality.** `hierarchyBody` writes one byte per internal node,
   `local[p] = (first / BLOCK == last / BLOCK)`. This needs a new
   `uint8_t* local` buffer in `Builder` and in `UserBVH`.
   - A byte rather than the range: the test only needs a yes/no answer, so a
     byte is 4–8× less memory traffic.
   - Not as a −1 marker in `flags`: the dragon `update()` path clears `flags`
     with `cudaMemsetAsync(…, 0, …)` before every refit, which would wipe the
     markers. A separate array survives updates, because the tree structure
     doesn't change.
2. **Counter helper.** `arrive(parent, isLocal)`. On the device, a local node
   uses `cuda::atomic_ref<int, thread_scope_block>` on
   `__shared__ localFlags[p - blockIdx.x*BLOCK]` with `acq_rel`; any other node
   uses `cuda::atomic_ref<int, thread_scope_device>` on `flags[p]` with
   `acq_rel`. That replaces both explicit fences. On the host it's an
   `__atomic_fetch_add(…, __ATOMIC_ACQ_REL)`, with one counter array per
   emulated block.
3. **Kernel restructure.** Set `localFlags[threadIdx.x] = 0`, then
   `__syncthreads()`, then `if (i < n) body`. Every thread in a partial last
   block has to reach the barrier. Shared memory is `BLOCK × 4` bytes (1–4 KB),
   too little to affect occupancy.
4. **Both kernels.** `refitBody` / `refitKernel` and `refitTriBody` /
   `refitTriKernel`.
5. **Build plumbing.** A `REFIT_SYNC` knob in the `Makefile` and
   `scripts/build_all.sh`. Off by default in the full sweep.

### Validation

- **CPU tests:** emulate blocks and assert that a local node is only ever
  reached by threads from its own block. That checks the locality logic and
  the slot mapping. It can't check the memory-model argument.
- **GPU stress runs:** `--verify-every` across both variants × 4 block sizes ×
  many seeds × repeated runs. Include clustered and duplicate-heavy inputs, and
  n that isn't a multiple of BLOCK. A wrong scope choice tends to fail only on
  some runs.
- **Dragon:** `mismatch_vs_rebuild` must stay at 0 for every frame of the
  explode run.

### Measurement

- Refit time, `fence` vs. `smem`, per block size and size, using
  `scripts/refit_share.sbatch` extended to the new binary.
- Dragon `update_ms`, `fence` vs. `smem`. This is the most sensitive test,
  because update is almost entirely refit.
- If performance counters are available (`NCU=1` in `bvh_bench.sh`): global
  atomic throughput and `membar` stall reasons for `refitTriKernel`.

Design §4.4 (refitting entire block-local subtrees with their boxes in shared
memory) stays deferred until `smem` shows the handoff cost matters.

---

## Log

- **2026-12-06:** Checked the design against the code (step 0). Measured the
  block-local fraction (94–99%) and confirmed the endpoint property.
  Implemented the reader-side acquire in `refitBody` and `refitTriBody` with a
  measurement-only `LBVH_REFIT_ACQUIRE` switch (step 1). Added
  `scripts/refit_share.sbatch` and `scripts/stage_share.py` (step 2).
  `make test` passes. The CUDA build and GPU runs are pending on Euler.
