// test_cpu.cpp -- runs the kernel bodies on the CPU and checks the result
// against the independent reference builder. No GPU needed.
//
// Build twice, with -DLBVH_LAYOUT_SOA=0 and =1 (see `make test`).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <thread>
#include <vector>

#include "lbvh/export.h"
#include "lbvh/kernels_impl.h"
#include "lbvh/parallel_copy.h"
#include "lbvh/pointgen.h"
#include "lbvh/tree.h"

using namespace lbvh;

namespace {

int failures = 0;

void fail(const char* what, Dist dist, int n, uint64_t seed, const std::string& why) {
  std::printf("FAIL %s: dist=%s n=%d seed=%llu: %s\n", what, distName(dist), n,
              static_cast<unsigned long long>(seed), why.c_str());
  ++failures;
}

std::vector<int> shuffledRange(int count, Rng& rng) {
  std::vector<int> order(count);
  std::iota(order.begin(), order.end(), 0);
  for (int i = count - 1; i > 0; --i) std::swap(order[i], order[rng.next() % (i + 1)]);
  return order;
}

// Runs the five build stages on the CPU by calling the kernel bodies once per
// "thread", in random order (the result must not depend on the order).
// With numThreads > 1 the refit stage runs on real threads, which exercises
// the atomic hand-off between sibling subtrees.
void emulateBuild(const std::vector<Vec3>& pts, uint64_t seed, int numThreads, HostTree& out,
                  std::vector<char>& nodeStorage) {
  const int n = static_cast<int>(pts.size());
  Rng rng(seed ^ 0xABCDEFull);
  out.resize(n);

  // Stage 1: scene bounds (CUB reduction on the GPU).
  AABB scene = emptyBox();
  for (int i : shuffledRange(n, rng)) scene = merge(scene, pointBox(pts[i]));
  out.scene = scene;

  // Stage 2: Morton codes.
  std::vector<uint32_t> keys(n), vals(n);
  for (int i : shuffledRange(n, rng)) mortonBody(i, pts.data(), &scene, keys.data(), vals.data());

  // Stage 3: stable sort of (key, value) pairs (CUB radix sort on the GPU).
  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return keys[a] < keys[b]; });
  for (int i = 0; i < n; ++i) {
    out.keys[i] = keys[order[i]];
    out.prims[i] = vals[order[i]];
  }

  // Node storage starts as garbage so that any field the kernels forget to
  // write shows up as a mismatch.
  const int numNodes = 2 * n - 1;
  nodeStorage.assign(nodeStorageBytes(numNodes), static_cast<char>(0xCD));
  const NodeView view = makeNodeView(nodeStorage.data(), numNodes);
  std::vector<int> flags(n - 1, 0x5A5A5A5A);
  std::vector<uint8_t> local(n - 1, 0xEE);  // written by hierarchyBody with LBVH_REFIT_SMEM

  // Stage 4: hierarchy.
  for (int i : shuffledRange(n - 1, rng))
    hierarchyBody(i, out.keys.data(), n, view, flags.data(), local.data());

  // Stage 5: refit. With LBVH_REFIT_SMEM every emulated thread block gets its
  // own zeroed counter array, standing in for the kernel's shared memory; a
  // block-local node reached by a thread of another block would index outside
  // [0, BLOCK) and trip the assert in refitArrive.
  constexpr int B = LBVH_BLOCK_SIZE;
  const int numBlocks = (n + B - 1) / B;
  std::vector<int> blockFlags(static_cast<size_t>(numBlocks) * B, 0);
  auto refitLeaf = [&](int i) {
    RefitSync sync;
#if LBVH_REFIT_SMEM
    const int b = i / B;
    sync = RefitSync{local.data(), blockFlags.data() + static_cast<size_t>(b) * B, b * B};
#endif
    refitBody(i, n, pts.data(), out.prims.data(), view, flags.data(), sync);
  };
  const std::vector<int> leafOrder = shuffledRange(n, rng);
  if (numThreads <= 1) {
    for (int i : leafOrder) refitLeaf(i);
  } else {
    std::vector<std::thread> workers;
    for (int w = 0; w < numThreads; ++w) {
      workers.emplace_back([&, w] {
        for (size_t k = w; k < leafOrder.size(); k += numThreads) refitLeaf(leafOrder[k]);
      });
    }
    for (auto& t : workers) t.join();
  }

  // Every internal node must have been reached exactly twice, on the counter
  // its hand-off uses: the global one, or (smem, block-local nodes) the slot
  // of its block. Block-local nodes must leave the global counter untouched.
  for (int p = 0; p < n - 1; ++p) {
    int visits = flags[p];
#if LBVH_REFIT_SMEM
    if (local[p] > 1) {
      std::printf("FAIL: locality byte of node %d not written (%d)\n", p, local[p]);
      ++failures;
      break;
    }
    if (local[p]) {
      if (flags[p] != 0) {
        std::printf("FAIL: block-local node %d also used its global counter\n", p);
        ++failures;
        break;
      }
      // Node p lies in its own block b = p / B, at slot p - b*B of that
      // block's array, which starts at b*B: the overall index is p itself.
      visits = blockFlags[p];
    }
#endif
    if (visits != 2) {
      std::printf("FAIL: internal node %d was visited %d times instead of 2\n", p, visits);
      ++failures;
      break;
    }
  }
  exportNodes(view, n, out);
}

void checkBuild(Dist dist, int n, uint64_t seed, int numThreads) {
  const std::vector<Vec3> pts = generatePoints(dist, n, seed);
  HostTree got, want;
  std::vector<char> storage;
  emulateBuild(pts, seed, numThreads, got, storage);
  buildReference(pts.data(), n, want);

  std::string why;
  if (!validateTree(got, why)) fail("validate", dist, n, seed, why);
  if (!compareTrees(got, want, why)) fail("compare", dist, n, seed, why);

  // Query check against brute force on a few query points.
  const NodeView view = makeNodeView(storage.data(), 2 * n - 1);
  Rng rng(seed + 99);
  for (int q = 0; q < 8; ++q) {
    const Vec3 query = pts[rng.next() % n];
    const float radius = 0.02f + 0.1f * rng.uniform();
    const float r2 = radius * radius;
    int brute = 0;
    for (const Vec3& p : pts) {
      if (distanceSquared(query, pointBox(p)) <= r2) ++brute;
    }
    const int fromTree = radiusCountBody(view, query, r2);
    if (brute != fromTree) {
      fail("query", dist, n, seed, "tree count " + std::to_string(fromTree) + " != brute force " +
                                       std::to_string(brute));
      break;
    }
  }
}

}  // namespace

int main() {
  const Dist dists[] = {Dist::Uniform, Dist::Gaussian, Dist::Clusters, Dist::Surface,
                        Dist::Duplicates};
  const int sizes[] = {2, 3, 4, 5, 7, 8, 16, 17, 31, 100, 257, 1000, 4096, 20000};
  int cases = 0;
  for (Dist d : dists) {
    for (int n : sizes) {
      for (uint64_t seed = 1; seed <= 4; ++seed) {
        checkBuild(d, n, seed, 1);
        ++cases;
      }
    }
    checkBuild(d, 200000, 7, 1);
    checkBuild(d, 200000, 8, 4);  // refit on 4 real threads
    checkBuild(d, 50000, 9, 8);
    cases += 3;
  }

  // Degenerate inputs: all points identical; points on a line; points on a plane.
  {
    HostTree got, want;
    std::vector<char> storage;
    std::string why;
    std::vector<Vec3> same(1000, Vec3{0.25f, 0.5f, 0.75f});
    std::vector<Vec3> line(1000), plane(1000);
    Rng rng(5);
    for (auto& p : line) p = {rng.uniform(), 0.5f, 0.5f};
    for (auto& p : plane) p = {rng.uniform(), rng.uniform(), -3.0f};
    const std::vector<Vec3>* inputs[] = {&same, &line, &plane};
    const char* names[] = {"identical", "line", "plane"};
    for (int k = 0; k < 3; ++k) {
      emulateBuild(*inputs[k], 11, 1, got, storage);
      buildReference(inputs[k]->data(), 1000, want);
      if (!validateTree(got, why) || !compareTrees(got, want, why)) {
        std::printf("FAIL degenerate input '%s': %s\n", names[k], why.c_str());
        ++failures;
      }
      ++cases;
    }
  }

  // Threaded host copy used by Builder::setPoints(): every byte copied, none
  // written outside the destination, for sizes that do not divide evenly.
  {
    const size_t MB = size_t(1) << 20;
    const size_t sizes[] = {0, 1, 4095, 4 * MB - 1, 4 * MB, 12 * MB + 123, 64 * MB + 7};
    const int threadCounts[] = {1, 2, 3, 4, 7, 8, 16, 64};
    for (size_t bytes : sizes) {
      std::vector<unsigned char> src(bytes);
      for (size_t i = 0; i < bytes; ++i) src[i] = static_cast<unsigned char>(i * 2654435761u >> 13);
      for (int req : threadCounts) {
        const int t = copyThreadsFor(bytes, req);
        const bool countOk = t >= 1 && t <= req &&
                             (t == 1 || bytes / static_cast<size_t>(t) >= kCopyMinBytesPerThread);
        std::vector<unsigned char> dst(bytes + 2, 0xAB);  // guard byte after the end
        parallelCopy(dst.data(), src.data(), bytes, t);
        const bool dataOk = std::equal(src.begin(), src.end(), dst.begin()) &&
                            dst[bytes] == 0xAB && dst[bytes + 1] == 0xAB;
        if (!countOk || !dataOk) {
          std::printf("FAIL parallelCopy: bytes=%zu requested=%d used=%d (%s)\n", bytes, req, t,
                      countOk ? "data" : "thread count");
          ++failures;
        }
        ++cases;
      }
    }
  }

  std::printf("layout=%s refit=%s block=%d: %d cases, %d failures\n", layoutName(),
              refitSyncName(), LBVH_BLOCK_SIZE, cases, failures);
  return failures == 0 ? 0 : 1;
}
