#include "BorderSample.h"

#include "Geometry.h"
#include "OwnDecode.h"

#include <algorithm>
#include <cmath>

namespace vkat {

bool ReadBorder(const double *H, const Image *pImage, int WidthCells, BorderLevels *pOut) {
  const int w = WidthCells;
  if (w < 4 || w > 16) return false;
  const double Cells = w;
  // The cell (c, r) of the W x W square has its centre at (c + 0.5, r + 0.5) cells from the corner.
  auto at = [&](double cu, double cv, double *pValue) {
    double x, y;
    own::Project(H, -1.0 + 2.0 * cu / Cells, -1.0 + 2.0 * cv / Cells, &x, &y);
    return geom::SampleEdge<double>(pImage, x, y, pValue);
  };
  double Border[64], Ring[80];
  int nb = 0, nr = 0;
  double SideSum[4] = {0, 0, 0, 0};
  int SideN[4] = {0, 0, 0, 0};
  for (int r = 0; r < w; ++r) {
    for (int c = 0; c < w; c += (r == 0 || r == w - 1) ? 1 : w - 1) {
      double v;
      if (!at(c + 0.5, r + 0.5, &v)) return false;
      Border[nb++] = v;
      // a non-corner cell belongs to one side
      if (r == 0 && c > 0 && c < w - 1) SideSum[0] += v, ++SideN[0];
      if (r == w - 1 && c > 0 && c < w - 1) SideSum[2] += v, ++SideN[2];
      if (c == 0 && r > 0 && r < w - 1) SideSum[3] += v, ++SideN[3];
      if (c == w - 1 && r > 0 && r < w - 1) SideSum[1] += v, ++SideN[1];
    }
  }
  for (int i = 0; i < w + 2; ++i) {
    double v;
    if (!at(i - 0.5, -0.5, &v)) return false;
    Ring[nr++] = v;
    if (!at(i - 0.5, w + 0.5, &v)) return false;
    Ring[nr++] = v;
  }
  for (int i = 1; i < w + 1; ++i) {
    double v;
    if (!at(-0.5, i - 0.5, &v)) return false;
    Ring[nr++] = v;
    if (!at(w + 0.5, i - 0.5, &v)) return false;
    Ring[nr++] = v;
  }
  double Sorted[64];
  std::copy(Border, Border + nb, Sorted);
  pOut->Black = geom::MedianInPlace(Sorted, nb);
  pOut->White = geom::MedianInPlace(Ring, nr);
  pOut->Cells = nb;
  if (pOut->White <= pOut->Black) return false;
  const double Mid = 0.5 * (pOut->Black + pOut->White);
  pOut->Dark = 0;
  for (int i = 0; i < nb; ++i) pOut->Dark += Border[i] < Mid;
  for (int k = 0; k < 4; ++k) {
    pOut->SideLevel[k] = SideN[k] > 0 ? (SideSum[k] / SideN[k] - pOut->Black) / (pOut->White - pOut->Black) : 0;
  }
  return true;
}

}  // namespace vkat
