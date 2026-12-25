#pragma once

#include <cstdint>

#include "vkapriltag/Detection.h"
#include "vkapriltag/Types.h"

namespace vkat {

// Refits a decoded tag's homography to the whole tag: every cell edge of the known code, blurred by a fitted Gaussian
// per axis, with fitted black, white and outside levels and sensor clipping. Updates H, c and p of the detection and
// returns true; returns false, leaving it as it was, if the tag is unsupported or the fit is rejected.
// pImage: the full-resolution image.
// pDetection: the detection to refit.
bool PolishDetection(const Image *pImage, Detection *pDetection);

// A tag set up for the fit on the GPU (gpu/GpuPolisher.h).
struct PolishTask {
  // As Task in shaders/polish.comp; the last four numbers before the cells are the polisher's to fill in.
  struct Gpu {
    float g[8] = {};
    float cx = 0, cy = 0, Scale = 0, HalfWindow = 0;
    float Reach = 0, Widest = 0, Smax = 0, Sigma = 0;
    float Tol = 0, Pad0 = 0;
    int32_t Cells = 0, Iterations = 0;
    int32_t x0 = 0, y0 = 0, Columns = 0, Rows = 0;
    int32_t Thin = 1, Shift = 1;
    uint32_t Pixels = 0, Stride = 0, Points = 0, Capacity = 0;
    uint32_t Cls[21] = {};
    uint32_t Pad1 = 0;
  } GpuTask;
  double cx = 0, cy = 0, Scale = 0, CellPx = 0;
  double StartCorners[4][2] = {};
};
static_assert(sizeof(PolishTask::Gpu) == 208);

// What the shader returns: the parameters, the costs, the pixels used and the status: 1, or 2 for too many pixels.
struct PolishFit {
  float p[15];
  float Cost, StartCost;
  int32_t n;
  uint32_t PolishStatus, Evaluations;
};
static_assert(sizeof(PolishFit) == 80);

// Does the part of PolishDetection before the fit. Returns false if the tag must take PolishDetection instead.
// pImage: the full-resolution image.
// pDetection: the detection; not changed.
// pTask: receives the set-up for the GPU fit.
bool PreparePolish(const Image *pImage, const Detection *pDetection, PolishTask *pTask);

// How FinishPolish ended. kUnsuited: the tag needs PolishDetection after all; kRejected: the detection keeps its
// corners.
enum class PolishOutcome { kPolished, kRejected, kUnsuited };

// Does the part of PolishDetection after the fit. Returns kUnsuited if the tag needs PolishDetection after all and
// kRejected if it keeps its corners; the detection is changed only on kPolished.
// Task: the set-up from PreparePolish.
// FittedTask: what the shader returned.
// pDetection: the detection to update.
PolishOutcome FinishPolish(const PolishTask &Task, const PolishFit &FittedTask, Detection *pDetection);

}  // namespace vkat
