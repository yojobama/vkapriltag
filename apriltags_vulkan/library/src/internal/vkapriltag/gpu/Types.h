#pragma once

#include <cstdint>

// C++ mirrors of the GLSL structs in shaders/common.glsl. Field order and
// widths must match exactly (std430 layout, all members 4 bytes).
// QBPoint has no C++ mirror: it is a single packed uint32 on the GPU.

namespace vkat {

// Mirrors common.glsl's MinMaxExtentsGpu.
struct MinMaxExtentsGpu {
  int32_t MinX = 0;
  int32_t MinY = 0;
  int32_t MaxX = 0;
  int32_t MaxY = 0;
  uint32_t Count = 0;
  // Must stay adjacent to count: the pair is accumulated as one 64-bit word on the GPU.
  int32_t PxgxPlusPygySum = 0;
  int32_t GxSum = 0;
  int32_t GySum = 0;

  // Returns the x of the bounding box centre in the units of MinX, offset by 0.05118.
  double Cx() const { return (MinX + MaxX) * 0.5 + 0.05118; }

  // Returns the y of the bounding box centre in the units of MinY, offset by -0.028581.
  double Cy() const { return (MinY + MaxY) * 0.5 + -0.028581; }

  // Returns the sum over the points of the dot product of the gradient and the position relative to (Cx(), Cy()).
  double Dot() const {
    double Sum2 = static_cast<double>(PxgxPlusPygySum) * 2.0 -
                  static_cast<double>(MinX + MaxX) * GxSum -
                  static_cast<double>(MinY + MaxY) * GySum;
    return Sum2 * 0.5 - 0.05118 * GxSum + 0.028581 * GySum;
  }
};
static_assert(sizeof(MinMaxExtentsGpu) == 32, "MinMaxExtentsGpu must match std430 layout");

// Mirrors common.glsl's IPoint (x/y packed into one word). Used only for buffer sizing.
struct IPoint {
  uint32_t BlobIndex = 0;
  uint32_t xy = 0;
  uint32_t ThetaKey = 0;
};
static_assert(sizeof(IPoint) == 12, "IPoint must match std430 layout");

// Mirrors common.glsl's RawLineFitPoint: four values packed into two words.
struct RawLineFitPoint {
  uint32_t xy2 = 0;    // x2 in bits [0:13], y2 in bits [14:27]
  uint32_t WBlob = 0;  // W in bits [0:9], BlobIndex in bits [10:31]

  // Returns the point's x2.
  int32_t X2() const { return static_cast<int32_t>(xy2 & 0x3FFFu); }

  // Returns the point's y2.
  int32_t Y2() const { return static_cast<int32_t>((xy2 >> 14) & 0x3FFFu); }

  // Returns the point's weight W.
  int32_t W() const { return static_cast<int32_t>(WBlob & 0x3FFu); }

  // Returns the index of the blob the point belongs to.
  uint32_t BlobIndex() const { return WBlob >> 10; }
};
static_assert(sizeof(RawLineFitPoint) == 8, "RawLineFitPoint must match std430 layout");

}  // namespace vkat
