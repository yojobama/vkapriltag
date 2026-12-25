#pragma once

#include <vector>

#include "vkapriltag/Family.h"

namespace vkat {

// One decoded tag. H maps tag coordinates ([-1, 1] across the border square, x right, y down) to pixels, row-major.
// p are the corners of the border square: bottom left, bottom right, top right, top left as the tag is printed, which
// is counter-clockwise on screen. c is the centre. In pixels, (0, 0) is the top left corner of the image, so the centre
// of its first pixel is (0.5, 0.5). An id that is visible twice is reported twice.
struct Detection {
  const Family *pFamily = nullptr;
  int Id = 0;
  int Hamming = 0;              // wrong bits corrected
  float DecisionMargin = 0.0f;  // how clearly the bits read, in grey levels from the threshold
  double H[9] = {};
  double c[2] = {};
  double p[4][2] = {};
};

using DetectionList = std::vector<Detection>;

}  // namespace vkat
