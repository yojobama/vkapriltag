#include "SmallQuad.h"

#include "Geometry.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace vkat {
namespace {

struct Pt {
  double x, y;
};

// Returns the cross product of a - o and b - o.
// o: the common start.
// a, b: the two end points.
double Cross(const Pt &o, const Pt &a, const Pt &b) {
  return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

// Returns the convex hull by Andrew's monotone chain; fewer than three distinct points are returned as they are.
// p: the points; sorted and made unique in place.
std::vector<Pt> ConvexHull(std::vector<Pt> &p) {
  std::sort(p.begin(), p.end(),
            [](const Pt &a, const Pt &b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
  p.erase(std::unique(p.begin(), p.end(),
                      [](const Pt &a, const Pt &b) { return a.x == b.x && a.y == b.y; }),
          p.end());
  const size_t n = p.size();
  if (n < 3) return p;
  std::vector<Pt> h(2 * n);
  h.resize(geom::MonotoneChain(p.data(), n, h.data(), Cross));
  return h;
}

// Returns Otsu's threshold of a histogram; levels up to it are the dark class.
// Hist: count of each grey level.
// Total: sum of the counts.
// pGap: receives the difference of the two classes' means, 0 if there is only one class.
int OtsuThreshold(const int Hist[256], int Total, double *pGap) {
  double Sum = 0;
  for (int i = 0; i < 256; ++i) Sum += static_cast<double>(i) * Hist[i];
  double sum_b = 0, Best = -1;
  int w_b = 0, BestT = 0;
  *pGap = 0;
  for (int t = 0; t < 256; ++t) {
    w_b += Hist[t];
    if (w_b == 0) continue;
    const int w_f = Total - w_b;
    if (w_f == 0) break;
    sum_b += static_cast<double>(t) * Hist[t];
    const double m_b = sum_b / w_b, m_f = (Sum - sum_b) / w_f;
    const double Between = static_cast<double>(w_b) * w_f * (m_b - m_f) * (m_b - m_f);
    if (Between > Best) {
      Best = Between;
      BestT = t;
      *pGap = m_f - m_b;
    }
  }
  return BestT;
}

// Largest fraction of a region's edge pixels that may be dark for a retry to be worth flooding.
constexpr double kRetryRingMax = 0.05;

struct Roi {
  int x0, y0, w, h;
};

// kFit: a quad was written; kEdge: the region's edge is too dark, or every large enough dark component touches it;
// kNone: no tag-like blob.
enum class Fit { kFit, kEdge, kNone };

// Fits a quad to the largest 8-connected dark component that stays clear of the region's edge. Out is written only when
// kFit is returned.
// pGrey: the image.
// Stride: bytes from one row to the next.
// Region: the pixels searched.
// Thr: pixels up to this level are dark.
// MaxRingDark: returns kEdge at once if more than this fraction of the region's edge pixels is dark; 1 or more turns
// the check off.
// Out: receives the four corners.
Fit FitAtThreshold(const uint8_t *pGrey, int Stride, const Roi &Region, int Thr, double MaxRingDark, double Out[4][2]) {
  const int rx0 = Region.x0, ry0 = Region.y0, rw = Region.w, rh = Region.h;
  // Dark pixels (<= Thr) in 8-connected components; keep the largest that stays clear of the edge.
  const int pw = rw + 2;
  static thread_local std::vector<uint8_t> g_Blocked;
  static thread_local std::vector<int> g_Stack, g_Cur, g_BestPixels;
  g_Blocked.assign(static_cast<size_t>(pw) * (rh + 2), 1);
  for (int y = 0; y < rh; ++y) {
    const uint8_t *pRow = pGrey + static_cast<size_t>(ry0 + y) * Stride + rx0;
    uint8_t *pOutRow = g_Blocked.data() + static_cast<size_t>(y + 1) * pw + 1;
    for (int x = 0; x < rw; ++x) pOutRow[x] = pRow[x] > Thr;
  }
  if (MaxRingDark < 1.0) {
    int Ring = 0;
    for (int x = 0; x < rw; ++x) Ring += !g_Blocked[pw + 1 + x] + !g_Blocked[rh * pw + 1 + x];
    for (int y = 0; y < rh; ++y) Ring += !g_Blocked[(y + 1) * pw + 1] + !g_Blocked[(y + 1) * pw + rw];
    if (Ring > MaxRingDark * (2 * (rw + rh))) return Fit::kEdge;
  }
  const int Step[8] = {-1, 1, -pw, pw, -pw - 1, -pw + 1, pw - 1, pw + 1};
  auto Flood = [&](int Start, bool Keep) {
    g_Cur.clear();
    g_Stack.assign(1, Start);
    g_Blocked[Start] = 1;
    while (!g_Stack.empty()) {
      const int p = g_Stack.back();
      g_Stack.pop_back();
      if (Keep) g_Cur.push_back(p);
      for (int k = 0; k < 8; ++k) {
        const int q = p + Step[k];
        if (g_Blocked[q]) continue;
        g_Blocked[q] = 1;
        g_Stack.push_back(q);
      }
    }
  };
  bool AnyTouch = false;
  g_BestPixels.clear();
  auto EdgePixel = [&](int Idx) {
    if (g_Blocked[Idx]) return;
    AnyTouch = true;
    Flood(Idx, false);
  };
  for (int x = 0; x < rw; ++x) {
    EdgePixel(pw + 1 + x);
    EdgePixel(rh * pw + 1 + x);
  }
  for (int y = 0; y < rh; ++y) {
    EdgePixel((y + 1) * pw + 1);
    EdgePixel((y + 1) * pw + rw);
  }
  for (int y = 1; y <= rh; ++y) {
    for (int x = 1; x <= rw; ++x) {
      const int Idx = y * pw + x;
      if (g_Blocked[Idx]) continue;
      Flood(Idx, true);
      if (g_Cur.size() > g_BestPixels.size()) g_BestPixels.swap(g_Cur);
    }
  }
  if (g_BestPixels.size() < 12) return AnyTouch ? Fit::kEdge : Fit::kNone;

  std::vector<Pt> Pts;
  Pts.reserve(g_BestPixels.size() * 4);
  for (int p : g_BestPixels) {
    const double px = rx0 + p % pw - 1, py = ry0 + p / pw - 1;
    Pts.push_back({px - 0.5, py - 0.5});
    Pts.push_back({px + 0.5, py - 0.5});
    Pts.push_back({px + 0.5, py + 0.5});
    Pts.push_back({px - 0.5, py + 0.5});
  }
  const std::vector<Pt> Hull = ConvexHull(Pts);
  if (Hull.size() < 3) return Fit::kNone;

  double BestArea = 1e30, BestC[4][2] = {}, BestW = 0, BestH = 0;
  for (size_t i = 0; i < Hull.size(); ++i) {
    const Pt &a = Hull[i], &b = Hull[(i + 1) % Hull.size()];
    const double Len = std::hypot(b.x - a.x, b.y - a.y);
    if (Len < 1e-9) continue;
    const double ux = (b.x - a.x) / Len, uy = (b.y - a.y) / Len, vx = -uy, vy = ux;
    double Umin = 1e30, Umax = -1e30, Vmin = 1e30, Vmax = -1e30;
    for (const Pt &p : Hull) {
      const double u = p.x * ux + p.y * uy, v = p.x * vx + p.y * vy;
      Umin = std::min(Umin, u);
      Umax = std::max(Umax, u);
      Vmin = std::min(Vmin, v);
      Vmax = std::max(Vmax, v);
    }
    const double Area = (Umax - Umin) * (Vmax - Vmin);
    if (Area < BestArea) {
      BestArea = Area;
      BestW = Umax - Umin;
      BestH = Vmax - Vmin;
      const double us[4] = {Umin, Umax, Umax, Umin}, vs[4] = {Vmin, Vmin, Vmax, Vmax};
      for (int k = 0; k < 4; ++k) {
        BestC[k][0] = us[k] * ux + vs[k] * vx;
        BestC[k][1] = us[k] * uy + vs[k] * vy;
      }
    }
  }
  if (BestArea > 1e29) return Fit::kNone;
  const double lo = std::min(BestW, BestH), hi = std::max(BestW, BestH);
  if (lo < 5.0 || hi > 1.4 * lo) return Fit::kNone;
  const double Fill = static_cast<double>(g_BestPixels.size()) / BestArea;
  if (Fill < 0.4 || Fill > 0.92) return Fit::kNone;
  for (int k = 0; k < 4; ++k) {
    Out[k][0] = BestC[k][0];
    Out[k][1] = BestC[k][1];
  }
  return Fit::kFit;
}

// Thresholds a square region by Otsu and fits a quad in it, retrying at a lower threshold if the dark components reach
// the edge.
// pGrey: the image.
// Width, Height: its size in pixels.
// Stride: bytes from one row to the next.
// cx, cy: centre of the region, in pixel-index coordinates.
// Half: half its side, in pixels; it is clipped to the image.
// FirstLimit: MaxRingDark of FitAtThreshold for the first attempt.
// LowLimit: the same for the retry.
// Out: receives the four corners.
Fit FitInRegion(const uint8_t *pGrey, int Width, int Height, int Stride, double cx, double cy, double Half,
                double FirstLimit, double LowLimit, double Out[4][2]) {
  const int rx0 = std::max(0, static_cast<int>(std::floor(cx - Half)));
  const int ry0 = std::max(0, static_cast<int>(std::floor(cy - Half)));
  const int rx1 = std::min(Width - 1, static_cast<int>(std::ceil(cx + Half)));
  const int ry1 = std::min(Height - 1, static_cast<int>(std::ceil(cy + Half)));
  const int rw = rx1 - rx0 + 1, rh = ry1 - ry0 + 1;
  if (rw < 8 || rh < 8) return Fit::kNone;

  int Hist[256] = {};
  for (int y = ry0; y <= ry1; ++y) {
    const uint8_t *pRow = pGrey + static_cast<size_t>(y) * Stride;
    for (int x = rx0; x <= rx1; ++x) ++Hist[pRow[x]];
  }
  double Gap;
  const int Thr = OtsuThreshold(Hist, rw * rh, &Gap);
  if (Gap < 20.0) return Fit::kNone;
  int Below = 0, p5 = 0;
  for (; p5 < 255 && Below < rw * rh / 20; ++p5) Below += Hist[p5];
  const Fit First = FitAtThreshold(pGrey, Stride, {rx0, ry0, rw, rh}, Thr, FirstLimit, Out);
  const int Low = (p5 + Thr) / 2;
  if (First != Fit::kEdge || Low >= Thr) return First;
  return FitAtThreshold(pGrey, Stride, {rx0, ry0, rw, rh}, Low, LowLimit, Out);
}

}  // namespace

bool FitSmallQuad(const uint8_t *pGrey, int Width, int Height, int Stride, double x0, double y0, double x1,
                  double y1, double Out[4][2]) {
  const double cx = 0.5 * (x0 + x1), cy = 0.5 * (y0 + y1);
  const double Half = std::max(0.75 * std::max(x1 - x0, y1 - y0), 10.0) + 4.0;
  const Fit Small = FitInRegion(pGrey, Width, Height, Stride, cx, cy, std::min(28.0, Half), 1.0, kRetryRingMax, Out);
  if (Small != Fit::kEdge) return Small == Fit::kFit;
  return FitInRegion(pGrey, Width, Height, Stride, cx, cy, std::min(44.0, 1.8 * Half), kRetryRingMax, kRetryRingMax, Out) == Fit::kFit;
}

}  // namespace vkat
