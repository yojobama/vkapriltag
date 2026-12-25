#pragma once

#include <cstdint>

namespace vkat {

// A non-owning view of an 8-bit grey image: row y starts at data + y * stride.
struct Image {
  const uint8_t *pData = nullptr;
  int32_t Width = 0;
  int32_t Height = 0;
  int32_t Stride = 0;
};

// A tag candidate: corners in full-resolution pixels, counter-clockwise on screen.
struct Quad {
  float p[4][2] = {};
  bool ReversedBorder = false;
};

}  // namespace vkat
