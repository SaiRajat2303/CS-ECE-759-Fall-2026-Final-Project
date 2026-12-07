// parallel_copy.h -- host-side memcpy split across several threads.
//
// One core can only keep a limited number of cache misses in flight, so a
// single memcpy of a large buffer reaches a fraction of the socket's memory
// bandwidth. Builder::setPoints() uses this to copy the input points into the
// builder's host buffer with several threads, each copying its own slice.
//
// NUMA: Linux places a page on the node of the thread that first writes it,
// and the source points and the builder's buffer are both first written by
// the main thread. The copy threads inherit the process's CPU affinity, so
// when the job is bound to the GPU's socket (Slurm --gres-flags=enforce-binding)
// every slice is copied with local reads and local writes. See parallel-copy.md.
//
// Host-only code: no CUDA, so the CPU tests can exercise it.
#pragma once

#include <sched.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <thread>
#include <vector>

namespace lbvh {

// Each thread gets at least this much to copy; below it, starting a thread
// (tens of microseconds) costs more than it saves.
constexpr size_t kCopyMinBytesPerThread = size_t(4) << 20;  // 4 MiB

// Slice boundaries are rounded down to a page, so no two threads write the
// same page (no false sharing, and for unified memory each page fault is
// taken by one thread).
constexpr size_t kCopyAlign = 4096;

// Number of threads parallelCopy() will use for `bytes` when `requested`
// threads are asked for: at least 1, at most one per kCopyMinBytesPerThread.
inline int copyThreadsFor(size_t bytes, int requested) {
  if (requested < 1) requested = 1;
  const size_t byWork = std::max<size_t>(1, bytes / kCopyMinBytesPerThread);
  return static_cast<int>(std::min<size_t>(static_cast<size_t>(requested), byWork));
}

// CPUs this process may run on (respects Slurm/cgroup limits, unlike
// std::thread::hardware_concurrency(), which reports every CPU of the node).
inline int availableCpus() {
  cpu_set_t set;
  if (sched_getaffinity(0, sizeof set, &set) == 0) return std::max(1, CPU_COUNT(&set));
  return std::max(1u, std::thread::hardware_concurrency());
}

// Copies `bytes` from src to dst with `threads` threads (the calling thread
// copies the first slice). `threads` should come from copyThreadsFor(), which
// guarantees every slice is non-empty.
inline void parallelCopy(void* dst, const void* src, size_t bytes, int threads) {
  if (bytes == 0) return;  // memcpy with a null pointer is undefined even for 0 bytes
  if (threads <= 1) {
    std::memcpy(dst, src, bytes);
    return;
  }
  char* d = static_cast<char*>(dst);
  const char* s = static_cast<const char*>(src);
  auto boundary = [bytes, threads](int t) -> size_t {
    if (t >= threads) return bytes;
    return (bytes / threads * t) / kCopyAlign * kCopyAlign;
  };
  std::vector<std::thread> pool;
  pool.reserve(threads - 1);
  for (int t = 1; t < threads; ++t) {
    const size_t lo = boundary(t), hi = boundary(t + 1);
    pool.emplace_back([=] { std::memcpy(d + lo, s + lo, hi - lo); });
  }
  std::memcpy(d, s, boundary(1));
  for (auto& th : pool) th.join();
}

}  // namespace lbvh
