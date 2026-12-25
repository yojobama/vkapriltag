#pragma once

#include "vkapriltag/Types.h"

namespace vkat {

// What the GPU (gpu/GpuRefiner.h) found for a quad: whether its whole-pixel pass succeeded, the corners it gave, and
// the distance to move the sides out for clipped exposure.
struct GpuRefined {
  float p[4][2];
  float Delta, ok;
  float Shrink, Pad;
};

// Refines a quad's corners in place: dense edge profiles (every ~1.5 px along a side) with the gradient lobe's centre
// of mass and a strength-weighted line fit.
// Decimation: the detector's; it sets the search radius.
// WidthAtBorder: the tag family's border width in cells, 0 if unknown.
// pImage: the full-resolution image.
// pQuad: the quad to refine.
// pGpu: if given, stands in for the first pass.
void RefineEdges(int Decimation, int WidthAtBorder, const Image *pImage, Quad *pQuad, const GpuRefined *pGpu = nullptr);

}  // namespace vkat
