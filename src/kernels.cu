// kernels.cu -- the GPU kernels. Each one maps a thread to an index and calls
// the matching body from kernels_impl.h.
//
// Compiled separately from the rest so that -maxrregcount (the register-cap
// knob) only affects these kernels. Compile-time knobs used here:
//   LBVH_BLOCK_SIZE       threads per block, also given to __launch_bounds__
//   LBVH_LAYOUT_SOA       node layout (through NodeView and its accessors)
//   LBVH_STREAM_HINT_CG   cache policy of read-once loads (through loadStream)
//   LBVH_REFIT_SMEM       refit hand-off: global fences, or shared-memory
//                         counters for block-local nodes (see common.h)
//
// The refit kernel must be launched with exactly LBVH_BLOCK_SIZE threads per
// block: the hierarchy stage decides block locality with that constant.
#include "lbvh/kernels.h"
#include "lbvh/kernels_impl.h"

namespace lbvh {

extern const int LBVH_ABI_TAG = 1;

__global__ void __launch_bounds__(LBVH_BLOCK_SIZE)
mortonKernel(const Vec3* points, const AABB* sceneBox, uint32_t* keys, uint32_t* vals, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) mortonBody(i, points, sceneBox, keys, vals);
}

__global__ void __launch_bounds__(LBVH_BLOCK_SIZE)
hierarchyKernel(const uint32_t* sortedKeys, int n, NodeView nodes, int* flags, uint8_t* local) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n - 1) hierarchyBody(i, sortedKeys, n, nodes, flags, local);
}

__global__ void __launch_bounds__(LBVH_BLOCK_SIZE)
refitKernel(const Vec3* points, const uint32_t* sortedPrims, int n, NodeView nodes, int* flags,
            const uint8_t* local) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
#if LBVH_REFIT_SMEM
  // Counters of this block's block-local nodes. Every thread of the block,
  // including those past n in the last block, must reach the barrier.
  __shared__ int blockFlags[LBVH_BLOCK_SIZE];
  for (int k = threadIdx.x; k < LBVH_BLOCK_SIZE; k += blockDim.x) blockFlags[k] = 0;
  __syncthreads();
  const RefitSync sync{local, blockFlags, static_cast<int>(blockIdx.x) * LBVH_BLOCK_SIZE};
#else
  (void)local;
  const RefitSync sync{};
#endif
  if (i < n) refitBody(i, n, points, sortedPrims, nodes, flags, sync);
}

__global__ void __launch_bounds__(kQueryBlockSize)
radiusCountKernel(NodeView nodes, const Vec3* queries, int numQueries, float radiusSquared,
                  int* counts) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < numQueries) counts[i] = radiusCountBody(nodes, queries[i], radiusSquared);
}

}  // namespace lbvh
