# Enhancements

Changes made on top of the baseline pipeline, why we made them, and how to
measure them.

---

## 1. Threaded, NUMA-local host copy in `setPoints()`

### The problem

Every timed rep in `src/main.cu` starts with `Builder::setPoints()`. It copies
the input points from the application's buffer into the builder's host-side
buffer, which is the one the GPU reads from:

```
points (std::vector)  --setPoints()-->  hostPoints_  --issueTransfer()-->  GPU
                         memcpy,           pageable /       cudaMemcpyAsync or
                         set_points_ms     pinned / managed page migration
```

This copy happens on the CPU and is timed separately (`set_points_ms`). At
30M points it moves 343 MB, which takes tens of milliseconds, often longer than
the GPU build itself. It used to be a single `std::memcpy`. One core can only
keep a limited number of memory requests in flight, so one thread uses only
part of the memory bandwidth a server socket has.

### What changed

| File | Change |
| --- | --- |
| `include/lbvh/parallel_copy.h` (new) | `parallelCopy()`, `copyThreadsFor()`, `availableCpus()`. Host-only, no CUDA, so the CPU tests can use it. |
| `include/lbvh/builder.h`, `src/builder.cu` | `Builder(n, hostMem, launch, copyThreads = 1)`. `setPoints()` calls `parallelCopy()`. New `copyThreads()` accessor. |
| `src/main.cu` | `--copy-threads LIST` runtime knob, swept like `--hostmem`. New CSV column `copy_threads`, added at the end of each row. |
| `Makefile` | `-Xcompiler -pthread` for `std::thread`. |
| `tests/test_cpu.cpp` | 56 new cases for `parallelCopy()`. |

The default is 1 thread, which is exactly the old behaviour. Existing scripts
and the sweep produce the same results unless they pass `--copy-threads`.

### How it works

1. **Split the buffer into slices.** With T threads the buffer is cut into T
   contiguous slices. The calling thread copies slice 0, and T−1 new
   `std::thread`s copy the rest. `setPoints()` returns only after all of them
   have finished, so the existing rule that the stream is idle during
   `setPoints()` still holds.
2. **Page-aligned boundaries.** Slice boundaries are rounded down to 4 KiB, so
   no two threads write the same page. That avoids false sharing. In unified
   mode it also means each page fault that brings a page back from the GPU is
   handled by exactly one thread.
3. **Minimum work per thread.** `copyThreadsFor()` caps the thread count so
   that each thread copies at least 4 MiB (`kCopyMinBytesPerThread`). Starting
   a thread costs tens of microseconds, so small inputs (below about 350K
   points) automatically fall back to one plain `memcpy`. The CSV records the
   count that was actually **used**, not the one requested.
4. **`auto`** means the number of CPUs the process may run on, read with
   `sched_getaffinity`. This respects the CPU limits Slurm puts on the job,
   unlike `std::thread::hardware_concurrency()`, which reports all 96 CPUs of
   an Euler node.

The threads are created on every call rather than kept in a pool. That cost is
included in `set_points_ms`, so the measurement is honest. A persistent pool
would save a little more for mid-sized inputs.

### The NUMA part

The Euler GPU nodes have two sockets (checked on `euler04`):

```
NUMA node0 CPU(s): 0-23,48-71    <- the GPU is attached here (NUMA Affinity 0)
NUMA node1 CPU(s): 24-47,72-95
```

Linux places a page on the NUMA node of the thread that **first writes** to
it. Both buffers in the copy are first written by the main thread: `points` by
`generatePoints()`/`loadXYZ()`, and `hostPoints_` by `malloc`/`cudaHostAlloc`
and the first `setPoints()`. New threads start with the process's CPU
restrictions, so:

- **Job bound to socket 0:** every slice is read and written locally, and the
  pinned buffer the GPU reads from is on the socket the GPU is attached to.
  This is the fast case.
- **Job spread across both sockets:** threads on socket 1 reach node-0 memory
  over the link between the sockets (UPI). Their slices take longer, and the
  copy finishes only when the slowest slice does.

So the threaded copy only pays off when the job runs on socket 0. Without
`numactl` (not installed on Euler), Slurm has to place the job there.

### How to use it on Euler

```bash
srun --partition=instruction --gres=gpu:rtx4000ada:1 --gres-flags=enforce-binding \
     --cpus-per-task=12 --time=00:10:00 bash -c '
  grep Cpus_allowed_list /proc/self/status       # should list CPUs from 0-23,48-71 only
  bin/lbvh_b256_aos_default_r0 --n 30000000 --dist uniform --seed 1 \
      --hostmem pageable,pinned,unified --launch separate \
      --copy-threads 1,2,4,8,12 --reps 10 --warmup 2 --shuffle --csv copy_threads.csv'
```

- **`--gres-flags=enforce-binding`** asks Slurm to give the job only CPUs on
  the GPU's socket. This works only if the cluster's GPU configuration
  (`gres.conf`) records which cores belong to the GPU, so check the
  `Cpus_allowed_list` line.
- **`--cpus-per-task`** must be at least the largest thread count you test.
  More threads than CPUs makes the copy slower, not faster.
- Then compare `set_points_ms` across the `copy_threads` values for each
  `host_mem`.

`scripts/sweep.sbatch` is unchanged: it still asks for 4 CPUs and uses the
default of 1 copy thread, so the full sweep measures what it did before.

### What it does not change

- **`total_ms` and the per-stage GPU times.** `setPoints()` runs before
  `build()` and is timed separately.
- **The host-to-GPU transfer (`transfer_ms`).** One pinned `cudaMemcpyAsync`
  already uses the full PCIe link. Issuing the transfer from several threads
  would only queue the requests behind each other on the GPU's copy engine, so
  we did not do that.
- **The tree.** It is the same byte for byte, and `--verify` still checks it.

### Verification

- `make test`: 354 cases per layout, 0 failures, including the 56 new
  `parallelCopy()` cases. Those cover sizes from 0 bytes to 64 MiB + 7,
  sizes that don't split evenly, 1–64 requested threads, a guard byte after
  the destination, and the minimum-work cap.
- ThreadSanitizer: no warnings on the copy benchmark.
- The CUDA files were **not** compiled here (no `nvcc` on the dev machine).
  Build on Euler with `make` / `scripts/build_all.sh` before running.

### Measured so far (dev workstation, not Euler)

1 NUMA node, 24 CPUs. Median of 7 copies, both buffers first written by the
main thread:

| Points | Size | 1 thread | best threaded | speedup |
| --- | --- | --- | --- | --- |
| 1M | 11 MB | 1.16 ms | 0.25 ms (2 thr) | ~4.6× (fits in cache) |
| 10M | 114 MB | 7.9 ms | 7.1 ms (4 thr) | ~1.1× |
| 30M | 343 MB | 23.4 ms | 21.0 ms (2–4 thr) | ~1.1× |

On this machine one thread already reaches about 30 GB/s, close to what its
memory can deliver, so threading barely helps for large inputs. 12–16 threads
were **slower** at 10M, because hyperthreads and the extra threads compete for
the same memory channels. The 1M gain comes mostly from the cache, since the
data stays in cache between reps.

Euler's Xeons have more memory channels per socket but much less bandwidth per
core, so the gain there is expected to be larger. **That is a hypothesis until
the command above has been run on a socket-0 node.** Our earlier estimate of
"about 40 ms → 5 ms at 30M points" is not supported by any measurement yet.

### Possible follow-ups

- **Have the producer write directly into the builder's buffer.** Expose
  `hostPoints_` and generate or animate the points in place. In pinned mode
  this removes the copy entirely, which beats any amount of threading.
- **Keep a persistent thread pool,** to cut thread start-up cost for inputs
  between about 1M and 10M points.
- **Dragon benchmark:** pin the frame buffers and upload frame f+1 on a second
  stream while frame f is being built. This shortens wall-clock time per
  frame, though not `update_ms`.
