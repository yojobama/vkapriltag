#pragma once

#include <cstdint>

namespace apriltag_vulkan {

// For each 4-bit mask of 32-bit lanes: the byte order that moves the chosen lanes to the front, and their number.
struct PackTable {
  uint8_t order[16][16];
  uint8_t count[16];
  constexpr PackTable() : order(), count() {
    for (int m = 0; m < 16; ++m) {
      int to = 0;
      for (int l = 0; l < 4; ++l) {
        if (((m >> l) & 1) == 0) continue;
        for (int b = 0; b < 4; ++b) order[m][4 * to + b] = static_cast<uint8_t>(4 * l + b);
        ++to;
      }
      count[m] = static_cast<uint8_t>(to);
    }
  }
};
inline constexpr PackTable kPack;

}  // namespace apriltag_vulkan
