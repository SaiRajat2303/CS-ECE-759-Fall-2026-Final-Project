/* boxes.h -- primitives that are bounding boxes (one per triangle) instead of points. The Morton code comes from the box centre, quantized against the bounds of all centres. */
#pragma once

#include "lbvh/common.h"

namespace lbvh {

/* Same expression on host and device. An add then a multiply cannot be fused, so both round identically. */
LBVH_HD LBVH_INLINE Vec3 boxCentre(const AABB& b) {
  return {(b.lo.x + b.hi.x) * 0.5f, (b.lo.y + b.hi.y) * 0.5f, (b.lo.z + b.hi.z) * 0.5f};
}

}  // namespace lbvh
