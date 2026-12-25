#pragma once

#include <cstdint>

namespace vkat {

// Fits a quad to the dark blob inside a region of a full-resolution grey image: Otsu threshold, the largest dark
// component clear of the region's edge, then the minimum-area rectangle of its hull. Returns false, leaving Out
// unchanged, if nothing quad-like is found.
// pGrey: the image.
// Width, Height: its size in pixels.
// Stride: bytes from one row to the next.
// x0, y0, x1, y1: a box around the tag in pixel-index coordinates; a square about its centre, somewhat
// larger than the box but limited to about 90 pixels a side, is searched.
// Out: receives four corners, clockwise on screen (y down), in pixel-index coordinates.
bool FitSmallQuad(const uint8_t *pGrey, int Width, int Height, int Stride, double x0, double y0, double x1,
                  double y1, double Out[4][2]);

}  // namespace vkat
