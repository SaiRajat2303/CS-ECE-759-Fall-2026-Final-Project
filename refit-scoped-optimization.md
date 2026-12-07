# Refit optimization: scoped synchronization for block-local nodes

Status: idea, not implemented, not measured. Nothing has run on a GPU yet, so every speedup claim below is a hypothesis to test.

## 1. Current refit (baseline)

`refitKernel` launches one thread per leaf: thread `i = blockIdx.x * blockDim.x + threadIdx.x` handles sorted leaf `i`.

1. **Write the leaf.** The thread finds its primitive through `sortedPrims` and writes the leaf's box (the point itself, or the triangle's AABB), its primitive index, and -1 for both children.
2. **Walk up.** The thread moves to the parent `p` and does `atomicAdd(&flags[p], 1)`. The hierarchy stage reset all counters to 0.
   - Old value 0 (first to arrive): the sibling subtree isn't finished yet, so the thread stops.
   - Old value 1 (second to arrive): both children are done. The thread merges its own box with the sibling's, stores the result as `p`'s box, and keeps climbing.
3. It repeats until a thread reaches the root (parent -1).

Each internal node is written once, by the thread that finishes last under it. One kernel, with no level-by-level launches.

**Current ordering:** store box → `__threadfence()` (`publishStores()`) → `atomicAdd`. The sibling's box is read with `__ldcg` (`boxShared`).

### Correctness gap in the baseline

Only the writer side is fenced. The second thread should also have an acquire (a `__threadfence()` after the atomic returns 1) before it reads the sibling's box. `__ldcg` avoids a stale L1 line but doesn't order the load after the atomic. The pattern works in practice, but the CUDA memory model doesn't guarantee it. Fix it in the baseline, or state explicitly that it was left out.

## 2. Why some ordering is always required

The counter decides **which** thread continues. It does not make the first thread's box **visible** to the second. The box store and the counter atomic are independent memory operations at different addresses, so:

- the compiler may reorder or delay the store;
- the atomic can complete at its L2 slice while the box store is still in flight to another slice;
- the reader's load can be issued early or served from a stale L1 line.

This is the classic message-passing pattern. Without a release on the writer and an acquire on the reader, the PTX memory model allows the stale result. GPUs are weakly ordered by default because keeping many memory requests in flight is how they hide latency. A fence is the opt-in, in-order behavior, used only at handoff points.

Consequence: the optimization below makes the ordering **cheaper** for most nodes. It never removes it.

## 3. Background: CUDA scopes

A scope says which threads are guaranteed to observe a write. It's about observers, not about which memory the data lives in.

| Scope | Observers | Fence equivalent |
|---|---|---|
| `thread_scope_block` | threads in the same block | `__threadfence_block()` |
| `thread_scope_device` | all threads on this GPU | `__threadfence()` |
| `thread_scope_system` | this GPU + CPU + other GPUs | `__threadfence_system()` |

"Device scope" doesn't mean multiple GPUs; it's the right scope for a single GPU when the two threads may be in different blocks. Because scope is about observers, a block-scope release/acquire on a shared-memory counter also orders global-memory box stores and loads between threads of the same block.

## 4. The idea

### 4.1 Replace fences with one acq_rel atomic

```cpp
#include <cuda/atomic>

cuda::atomic_ref<int, cuda::thread_scope_device> c(flags[p]);
int prev = c.fetch_add(1, cuda::memory_order_acq_rel);
if (prev == 0) return;   // first to arrive
// second to arrive: sibling's box is guaranteed visible
```

`acq_rel` is needed because a thread doesn't know in advance whether it will arrive first or second. Release publishes its box if it's first; acquire makes the sibling's box visible if it's second. On sm_70+ this compiles to `atom.acq_rel.gpu`, not a full `fence.sc` plus a plain atomic. With proper acquire ordering, `__ldcg` is no longer required for correctness.

### 4.2 Choose the scope per node

Each internal node covers a contiguous range of sorted leaves `[first, last]`. Every thread that reaches `p` started at a leaf in `p`'s range. Block `b` holds the threads for leaves `b·BLOCK … (b+1)·BLOCK − 1`. So:

```cpp
bool local = (first / BLOCK) == (last / BLOCK);
```

If `local`, both arrivals at `p` come from the same block, and block scope is enough. Otherwise, use device scope.

- `first`, `last`: the leaf range of the **parent** `p` (leaf numbers 0…n−1, not node indices; leaf `k` is node `n−1+k`).
- `BLOCK`: the refit kernel's threads per block (the compile-time block-size knob, = `blockDim.x`).

Most internal nodes are low in the tree, so most should be local. Only nodes whose range crosses a block boundary (near the top, root included) take the device-scope path.

### 4.3 Put block-local counters in shared memory

A further step: block-local counters live in shared memory, which makes the atomic much cheaper and keeps it on the SM. The boxes stay in global memory.

**Indexing:** in a Karras tree, internal node `i` always has `i` as one endpoint of its range (`first == i` or `last == i`). So a block-local node of block `b` has its index inside `[b·BLOCK, (b+1)·BLOCK − 1]`, and `p − blockIdx.x·BLOCK` is a unique slot in `[0, BLOCK)`.

```cpp
__shared__ int localFlags[BLOCK];
localFlags[threadIdx.x] = 0;
__syncthreads();   // once, before any thread climbs

// at each parent p:
bool local = (first / BLOCK) == (last / BLOCK);
int prev = local
  ? cuda::atomic_ref<int, cuda::thread_scope_block >(localFlags[p - blockIdx.x * BLOCK])
        .fetch_add(1, cuda::memory_order_acq_rel)
  : cuda::atomic_ref<int, cuda::thread_scope_device>(flags[p])
        .fetch_add(1, cuda::memory_order_acq_rel);
if (prev == 0) return;
```

Side benefit: the global `flags` reset is only needed for cross-block nodes.

### 4.4 Possible later step: boxes in shared memory

Refit block-local subtrees entirely in shared memory, write only their boxes (and subtree roots) to global memory, and finish the cross-block nodes with the device-scope handoff. This saves global traffic, but needs a mapping from node indices to shared slots for the boxes and a write-back step. Do it only if 4.3 shows that the handoff cost matters.

## 5. Preconditions and pitfalls

- **One leaf per thread, `i = blockIdx.x * blockDim.x + threadIdx.x`.** A grid-stride loop or any other mapping breaks the locality test and causes silent races. Check `refitKernel` first.
- **Range storage.** The hierarchy kernel computes `[first, last]` (Karras `determineRange`) but may not store it. If it doesn't, add `rangeFirst[]`/`rangeLast[]` (2 ints per internal node) or pack them into the node.
- **Verify the index property** (`first == p || last == p`) for every internal node in the CPU reference build before relying on 4.3.
- **Partial last block** (`n` not a multiple of `BLOCK`): threads with `i >= n` must still reach the initial `__syncthreads()` before returning.
- **`n == 1`:** the root is a leaf; no climbing.
- **Standalone refit** (re-fitting after primitives move, without a rebuild): global counters must be zeroed before every call; shared counters reset themselves at kernel start.
- **Shared memory is per block.** It can never replace the device-scope handoff for cross-block nodes.
- **Shared memory still needs ordering.** Warps (and, since Volta, threads within a warp) run independently, so block-scope ordering is still required.

## 6. Variants to build (compile-time knob)

Suggested knob, e.g. `REFIT_SYNC`:

| Variant | Counter location | Ordering |
|---|---|---|
| `fence` (baseline, with reader-side fence added) | global | `__threadfence()` + `atomicAdd` + `__threadfence()` |
| `acqrel` | global | device-scope `fetch_add(acq_rel)` everywhere |
| `scoped` | global | block scope for local nodes, device scope otherwise |
| `smem` | shared for local, global for cross-block | as `scoped` |

## 7. Validation

- Run `--verify-every` over all variants × block sizes, with many random seeds and repeated runs. A wrong scope choice tends to fail only on some runs, so a single pass proves little.
- Include clustered inputs (many duplicate Morton codes) and `n` not a multiple of `BLOCK`.
- CPU tests and TSan don't model the GPU memory model; they can't confirm any of this. Correctness has to come from the memory-model argument plus GPU stress runs.

## 8. Measurement

- Primary metric: `refitKernel` time per variant, per block size, across input sizes.
- Record the fraction of block-local internal nodes per block size (count it in the CPU reference); it bounds the possible gain.
- Nsight Compute, if counter access is available: global atomic throughput, L2 traffic, and stall reasons (memory throttle, membar) for each variant.
- Compare refit time with total build time. If refit is a small share of the build, the result may be "correct but not worth it," which is still a valid finding for the report.

## 9. Open questions

- Does `hierarchyKernel` already store each node's range?
- Is the fence a measurable cost at all on the RTX 4000 SFF Ada, or does warp divergence during the climb dominate?
- How does the local-node fraction change with block size (128 vs 1024), and does that interact with the existing block-size knob in the cost model?

