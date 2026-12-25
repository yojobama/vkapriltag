#pragma once

#include "vkapriltag/Types.h"

namespace vkat {

// Grey levels read around a tag's border, from the row-major homography H (9 values) of its black square
// (tag coordinates [-1, 1] across the W-cell square).
struct BorderLevels {
  double Black = 0;  // median of the border cells
  double White = 0;  // median of the quiet ring half a cell outside the border
  int Dark = 0;      // border cells darker than the midpoint
  int Cells = 0;     // border cells read (4 * (W - 1) when all fall inside the image)
  // Each side's non-corner border cells, from the tag's black (0) to its white (1): near 0 for a
  // side fitted on the border, near 1 when it was fitted a cell too far out.
  double SideLevel[4] = {0, 0, 0, 0};
};

// Samples the border cells and the quiet ring of a tag. Returns false if WidthCells is outside [4, 16], any sample
// falls outside the image or the quiet ring is not brighter than the border.
// H: row-major homography (9 values) of the black square, tag coordinates [-1, 1] across it.
// pImage: the grey image.
// WidthCells: width of the black square in cells.
// pOut: receives the levels; only partly written when false is returned.
bool ReadBorder(const double *H, const Image *pImage, int WidthCells, BorderLevels *pOut);

}  // namespace vkat
