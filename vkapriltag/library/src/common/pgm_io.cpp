#include "vkapriltag/common/pgm_io.h"

#include <cctype>
#include <cstdint>
#include <fstream>
#include <new>

namespace vkat {
namespace {

// Skips whitespace and '#' comments in the PGM header.
// in: the stream, positioned in the header.
void SkipWhitespaceAndComments(std::istream &in) {
  for (;;) {
    int c = in.peek();
    if (c == '#') {
      std::string Line;
      std::getline(in, Line);
      continue;
    }
    if (c != EOF && std::isspace(c)) {
      in.get();
      continue;
    }
    break;
  }
}

// Reads the next integer of the PGM header. Returns false if there is none.
// in: the stream, positioned in the header.
// pValue: receives the integer.
bool ReadHeaderToken(std::istream &in, int *pValue) {
  SkipWhitespaceAndComments(in);
  return static_cast<bool>(in >> *pValue);
}

}  // namespace

bool LoadGreyPgm(const std::string &Path, std::vector<uint8_t> *pOutPixels, uint32_t *pOutWidth,
                 uint32_t *pOutHeight) {
  std::ifstream f(Path, std::ios::binary);
  if (!f) return false;

  char Magic[2] = {0, 0};
  f.get(Magic[0]);
  f.get(Magic[1]);
  if (Magic[0] != 'P' || Magic[1] != '5') return false;

  int Width = 0, Height = 0, Maxval = 0;
  if (!ReadHeaderToken(f, &Width)) return false;
  if (!ReadHeaderToken(f, &Height)) return false;
  if (!ReadHeaderToken(f, &Maxval)) return false;
  if (Width <= 0 || Height <= 0 || Maxval <= 0 || Maxval > 255) return false;

  f.get();  // Consume the single separator after maxval.

  // The header's size must be backed by the file before anything is allocated for it.
  const std::streampos DataStart = f.tellg();
  f.seekg(0, std::ios::end);
  const std::streamoff Available = f.tellg() - DataStart;
  f.seekg(DataStart);
  const uint64_t Bytes = static_cast<uint64_t>(Width) * static_cast<uint64_t>(Height);
  if (!f || DataStart < 0 || Available < 0 || Bytes > static_cast<uint64_t>(Available)) {
    return false;
  }

  std::vector<uint8_t> Pixels;
  try {
    Pixels.resize(static_cast<size_t>(Bytes));
  } catch (const std::bad_alloc &) {
    return false;
  }
  f.read(reinterpret_cast<char *>(Pixels.data()), static_cast<std::streamsize>(Pixels.size()));
  if (!f) return false;

  *pOutPixels = std::move(Pixels);
  *pOutWidth = static_cast<uint32_t>(Width);
  *pOutHeight = static_cast<uint32_t>(Height);
  return true;
}

}  // namespace vkat
