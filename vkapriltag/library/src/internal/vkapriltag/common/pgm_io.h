#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vkat {

// Loads a binary (P5) 8-bit PGM into a tightly packed buffer. Returns false, leaving the outputs unchanged, if the file
// cannot be read or is not a P5 PGM with maxval <= 255.
// Path: the file to read.
// pOutPixels: receives width x height bytes, row by row.
// pOutWidth: receives the width in pixels.
// pOutHeight: receives the height in pixels.
bool LoadGreyPgm(const std::string &Path, std::vector<uint8_t> *pOutPixels, uint32_t *pOutWidth,
                 uint32_t *pOutHeight);

}  // namespace vkat
