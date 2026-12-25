#pragma once

#include <cstdint>

namespace vkat {

// Fits a quad to the dark blob inside a region of a full-resolution grey image: Otsu threshold, the largest dark
// component clear of the region's edge, then the minimum-area rectangle of its hull. Returns false, leaving Out
// unchanged, if nothing quad-like is found.
// pGrey: the image.
// Width, Height: its size in pixels.
// Stride: bytes from one row to the next.
// x0, y0, x1, y1: the region as a box in pixel-index coordinates; it is grown by a margin.
// Out: receives four corners, counter-clockwise on screen.
bool FitSmallQuad(const uint8_t *pGrey, int Width, int Height, int Stride, double x0, double y0, double x1,
                  double y1, double Out[4][2]);

}  // namespace vkat
