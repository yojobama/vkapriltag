#pragma once

#include "vkapriltag/Types.h"

namespace apriltag_vulkan {

// What the GPU (gpu/GpuRefiner.h) found for a quad: whether its whole-pixel pass succeeded, the corners it gave, and
// the distance to move the sides out for clipped exposure.
struct GpuRefined {
  float p[4][2];
  float delta, ok;
  float shrink, pad;
};

// Refines `quad`'s corners in place against the full-resolution image `im`: dense edge profiles (every ~1.5 px along a
// side) with the gradient lobe's centre of mass and a strength-weighted line fit. `decimation` is the detector's
// (it sets the search radius); `width_at_border` is the tag family's border width in cells, 0 if unknown.
// `gpu`, if given, stands in for the first pass.
void RefineEdges(int decimation, int width_at_border, const Image *im, Quad *quad, const GpuRefined *gpu = nullptr);

}  // namespace apriltag_vulkan
