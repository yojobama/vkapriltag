#pragma once

namespace vkat {

// The on/off choices of the per-candidate decode steps; the defaults are TagDecoder's.
struct DecodeSwitches {
  bool SmallRescue = false;
  bool Polish = false;
  float ProbeMargin = 0.0f;
};

}  // namespace vkat
