#pragma once

namespace apriltag_vulkan {

// The on/off choices of the per-candidate decode steps; the defaults are TagDecoder's.
struct DecodeSwitches {
  bool small_rescue = false;
  bool polish = false;
  float probe_margin = 0.0f;
};

}  // namespace apriltag_vulkan
