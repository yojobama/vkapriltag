#pragma once

#include <vector>

#include "vkapriltag/Family.h"

namespace apriltag_vulkan {

// One decoded tag. H maps tag coordinates ([-1, 1] across the border square, x right, y down) to pixels, row-major.
// p are the corners of the border square: bottom left, bottom right, top right, top left as the tag is printed, which
// is counter-clockwise in the image. In pixels, (0, 0) is the top left corner of the image, so the centre of its first
// pixel is (0.5, 0.5). An id that is visible twice is reported twice.
struct Detection {
  const Family *family = nullptr;
  int id = 0;
  int hamming = 0;  // wrong bits corrected
  float decision_margin = 0.0f;
  double H[9] = {};
  double c[2] = {};
  double p[4][2] = {};
};

using DetectionList = std::vector<Detection>;

}  // namespace apriltag_vulkan
