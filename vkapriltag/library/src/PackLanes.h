#pragma once

#include <cstdint>

namespace vkat {

// For each 4-bit mask of 32-bit lanes: the byte order that moves the chosen lanes to the front, and their number.
struct PackTable {
  uint8_t Order[16][16];
  uint8_t Count[16];

  // Fills both tables.
  constexpr PackTable() : Order(), Count() {
    for (int m = 0; m < 16; ++m) {
      int to = 0;
      for (int l = 0; l < 4; ++l) {
        if (((m >> l) & 1) == 0) continue;
        for (int b = 0; b < 4; ++b) Order[m][4 * to + b] = static_cast<uint8_t>(4 * l + b);
        ++to;
      }
      Count[m] = static_cast<uint8_t>(to);
    }
  }
};
inline constexpr PackTable kPack;

}  // namespace vkat
