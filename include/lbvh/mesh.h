/* mesh.h -- host side of triangle input: PLY file to one box per triangle, and the CPU reference tree over boxes. */
#pragma once

#include <string>
#include <vector>

#include "lbvh/boxes.h"
#include "lbvh/ply.h"
#include "lbvh/tree.h"

namespace lbvh {

inline bool loadTriangleBoxes(const std::string& path, std::vector<AABB>& out, std::string& err) {
  PlyMesh m;
  if (!load_ply(path, m, err)) return false;
  out.resize(m.triangles());
  for (size_t t = 0; t < out.size(); ++t) {
    AABB b = emptyBox();
    for (int k = 0; k < 3; ++k) {
      const float* v = &m.xyz[3 * static_cast<size_t>(m.tris[3 * t + k])];
      b = merge(b, pointBox({v[0], v[1], v[2]}));
    }
    out[t] = b;
  }
  return true;
}

/* The topology comes from buildReference over the box centres; the leaf boxes are then replaced by the real boxes and merged bottom up. */
inline void buildReferenceBoxes(const AABB* boxes, int n, HostTree& out) {
  std::vector<Vec3> centres(n);
  for (int i = 0; i < n; ++i) centres[i] = boxCentre(boxes[i]);
  buildReference(centres.data(), n, out);
  const int leafBase = n - 1;
  for (int k = 0; k < n; ++k) out.box[leafBase + k] = boxes[out.prim[leafBase + k]];
  std::vector<int> preorder, stack{0};
  while (!stack.empty()) {
    const int id = stack.back();
    stack.pop_back();
    if (id >= leafBase) continue;
    preorder.push_back(id);
    stack.push_back(out.left[id]);
    stack.push_back(out.right[id]);
  }
  for (auto it = preorder.rbegin(); it != preorder.rend(); ++it)
    out.box[*it] = merge(out.box[out.left[*it]], out.box[out.right[*it]]);
}

}  // namespace lbvh
