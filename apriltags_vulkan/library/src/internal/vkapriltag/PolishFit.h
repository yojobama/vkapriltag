#pragma once

#include <cstdint>

#include "vkapriltag/Detection.h"
#include "vkapriltag/Types.h"

namespace apriltag_vulkan {

// Refits a decoded tag's homography to the whole tag: every cell edge of the known code, blurred by a
// fitted Gaussian per axis, with fitted black, white and outside levels and sensor clipping. Updates
// det->H, det->c and det->p and returns true; returns false, leaving det as it was, if the tag is
// unsupported or the fit is rejected. `im` is the full-resolution image.
bool PolishDetection(const Image *im, Detection *det);

// A tag set up for the fit on the GPU (gpu/GpuPolisher.h).
struct PolishTask {
  // As Task in shaders/polish.comp; the last four numbers before the cells are the polisher's to fill in.
  struct Gpu {
    float g[8] = {};
    float cx = 0, cy = 0, scale = 0, half_window = 0;
    float reach = 0, widest = 0, smax = 0, sigma = 0;
    float tol = 0, pad0 = 0;
    int32_t cells = 0, iterations = 0;
    int32_t x0 = 0, y0 = 0, columns = 0, rows = 0;
    int32_t thin = 1, shift = 1;
    uint32_t pixels = 0, stride = 0, points = 0, capacity = 0;
    uint32_t cls[21] = {};
    uint32_t pad1 = 0;
  } gpu;
  double cx = 0, cy = 0, scale = 0, cell_px = 0;
  double start_corners[4][2] = {};
};
static_assert(sizeof(PolishTask::Gpu) == 208);

// What the shader returns: the parameters, the costs, the pixels used and 1 when the fit ran (2: too many pixels).
struct PolishFit {
  float p[15];
  float cost, start_cost;
  int32_t n;
  uint32_t status, evaluations;
};
static_assert(sizeof(PolishFit) == 80);

// The part of PolishDetection before the fit; false if the tag must take PolishDetection instead.
bool PreparePolish(const Image *im, const Detection *det, PolishTask *task);

// The part after it. kUnsuited: the tag needs PolishDetection after all; kRejected: det keeps its corners.
enum class PolishOutcome { kPolished, kRejected, kUnsuited };
PolishOutcome FinishPolish(const PolishTask &task, const PolishFit &fit, Detection *det);

}  // namespace apriltag_vulkan
