#pragma once

#include <cstdint>
#include <span>
#include <string_view>

namespace vkat {

// A tag family: its code words and the cells that carry them. The tables are static; a Family is a
// small value, so a copy with another `MaxHamming` is cheap.
struct Family {
  const char *pName;
  uint32_t NumCodes;
  const uint64_t *pCodes;
  int WidthAtBorder;
  int TotalWidth;
  bool ReversedBorder;
  uint32_t NumBits;
  const uint32_t *pBitX;  // NumBits entries: cell of the k-th bit from the top of a code, from the border's top left
  const uint32_t *pBitY;
  uint32_t h;  // minimum Hamming distance between any two codes
  int MaxHamming = 2;  // wrong bits the decode corrects, 0 to 3

  // Returns the built-in family of that name (tag36h11, tag25h9, tag16h5, tagCircle21h7, tagCircle49h12,
  // tagStandard41h12, tagStandard52h13 or tagCustom48h12), or null. The family is static: the pointer stays valid for
  // the whole program.
  // Name: the family's name, matched exactly.
  static const Family *ByName(std::string_view Name);

  // Returns every built-in family. The list and the families are static and stay valid for the whole program.
  static std::span<const Family *const> All();
};

}  // namespace vkat
