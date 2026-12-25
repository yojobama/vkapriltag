#include "vkapriltag/RefineEdges.h"

#include "Geometry.h"
#include "LobeKernels.h"
#include "TapKernels.h"
#include "TestHooks.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace vkat {
namespace {

using geom::BilinearAt;

constexpr int kMaxProfilePoints = 96;

// Moves each corner to the intersection of its two adjacent fitted lines; a degenerate intersection keeps the corner.
// Lines: [Ex Ey nx ny] of each side, side i running from corner i to corner i + 1.
// pQuad: the quad whose corners are moved.
void IntersectLines(const double Lines[4][4], Quad *pQuad) {
  for (int i = 0; i < 4; i++) {
    double x, y, Det;
    geom::LineCorner(Lines[i], Lines[(i + 1) & 3], &x, &y, &Det);
    // As upstream.
    if (std::fabs(Det) > 0.001) {
      pQuad->p[(i + 1) & 3][0] = x;
      pQuad->p[(i + 1) & 3][1] = y;
    }
  }
}

// The frame of one side of a quad: its unit normal (flipped for a reversed border) and midpoint, the
// points along the side where profiles are taken, and the line stored for the side.
struct SideSampler {
  const Quad *pQuad;
  int a, b;
  double nx, ny, Mag, xm, ym;
  float Fnx, Fny;

  // Sets up the frame of one side.
  // q: the quad, which must outlive this.
  // Edge: the side, 0 to 3, from corner Edge to the next.
  SideSampler(const Quad *q, int Edge) : pQuad(q), a(Edge), b((Edge + 1) & 3) {
    nx = q->p[b][1] - q->p[a][1];
    ny = -q->p[b][0] + q->p[a][0];
    Mag = std::sqrt(nx * nx + ny * ny);
    nx /= Mag;
    ny /= Mag;
    if (q->ReversedBorder) {
      nx = -nx;
      ny = -ny;
    }
    Fnx = static_cast<float>(nx);
    Fny = static_cast<float>(ny);
    xm = 0.5 * (q->p[a][0] + q->p[b][0]);
    ym = 0.5 * (q->p[a][1] + q->p[b][1]);
  }

  // Gives the point a fraction of the way from corner b to corner a.
  // Alpha: the fraction, 0 to 1.
  // x, y: receive the point.
  void PointAt(double Alpha, double *x, double *y) const {
    *x = Alpha * pQuad->p[a][0] + (1 - Alpha) * pQuad->p[b][0];
    *y = Alpha * pQuad->p[a][1] + (1 - Alpha) * pQuad->p[b][1];
  }

  // Returns the number of profiles, one per Spacing pixels, at least 8 and at most kMaxProfilePoints.
  // Spacing: in pixels.
  int Profiles(double Spacing) const {
    return std::min(kMaxProfilePoints, std::max(8, static_cast<int>(Mag / Spacing)));
  }

  // Gives the side's line as it was.
  // Line: receives [Ex Ey nx ny].
  void KeepLine(double Line[4]) const {
    Line[0] = xm;
    Line[1] = ym;
    Line[2] = nx;
    Line[3] = ny;
  }

  // Gives the side's line from a fit relative to the midpoint.
  // mx, my: offset of the line's centre from the midpoint.
  // NormalTheta: angle of its normal, in radians.
  // Line: receives [Ex Ey nx ny].
  void FittedLine(double mx, double my, double NormalTheta, double Line[4]) const {
    Line[0] = xm + mx;
    Line[1] = ym + my;
    Line[2] = std::cos(NormalTheta);
    Line[3] = std::sin(NormalTheta);
  }
};

// Refines a quad by upstream's gradient search: along each side the squared gradient's centre of mass, then a line fit.
// Decimation: the detector's decimation; it sets the search radius.
// pImage: the image.
// pQuad: the quad, refined in place.
template <typename Sample>
void RefineEdgesT(int Decimation, const Image *pImage, Quad *pQuad) {
  double Lines[4][4];  // for each line, [Ex Ey nx ny]

  for (int Edge = 0; Edge < 4; Edge++) {
    const SideSampler Side(pQuad, Edge);
    const double nx = Side.nx, ny = Side.ny;

    const int Nsamples = std::max(16, static_cast<int>(Side.Mag / 8));

    double Mx = 0, My = 0, Mxx = 0, Mxy = 0, Myy = 0, N = 0;

    const int Range = Decimation + 1;
    const int StepsPerUnit = 4;
    const int MaxSteps = 2 * StepsPerUnit * Range + 1;
    const Sample StepLength = Sample(1) / StepsPerUnit;
    const Sample Grange = 1;
    const Sample Snx = static_cast<Sample>(nx);
    const Sample Sny = static_cast<Sample>(ny);

    for (int s = 0; s < Nsamples; s++) {
      const double Alpha = (1.0 + s) / (Nsamples + 1);
      double x0, y0;
      Side.PointAt(Alpha, &x0, &y0);

      const Sample sx0 = static_cast<Sample>(x0);
      const Sample sy0 = static_cast<Sample>(y0);

      Sample Mn = 0;
      Sample Mcount = 0;

      // Bilinear tap at n + grange for virtual step v; false when it falls outside the image.
      auto Tap = [&](int v, Sample *g) {
        const Sample n = -Range + StepLength * v;
        int xi, yi;
        Sample fx, fy;
        geom::TapAlong<Sample, true>(sx0, sy0, n + Grange, Snx, Sny, &xi, &yi, &fx, &fy);
        if (!geom::BlockInside(pImage, xi, yi)) return false;
        *g = BilinearAt<Sample>(pImage, xi, yi, fx, fy);
        return true;
      };

      // The tap at n - grange is the n + grange tap of kLag = 2 * grange * StepsPerUnit steps
      // earlier, kept in a ring.
      constexpr int kLag = 8;
      Sample RingG[kLag];
      bool RingIn[kLag];
      for (int v = -kLag; v < 0; ++v) RingIn[v + kLag] = Tap(v, &RingG[v + kLag]);

      for (int Step = 0; Step < MaxSteps; ++Step) {
        Sample g1 = 0;
        const bool in1 = Tap(Step, &g1);
        const int Slot = Step & (kLag - 1);
        const bool in2 = RingIn[Slot];
        const Sample g2 = RingG[Slot];
        RingIn[Slot] = in1;
        RingG[Slot] = g1;
        if (!in1 || !in2) continue;
        if (g1 < g2) continue;  // gradient points the wrong way

        const Sample n = -Range + StepLength * Step;
        const Sample Weight = (g2 - g1) * (g2 - g1);
        Mn += Weight * n;
        Mcount += Weight;
      }

      if (Mcount == 0) continue;

      const double n0 = static_cast<double>(Mn) / static_cast<double>(Mcount);
      const double Bestx = x0 + n0 * nx;
      const double Besty = y0 + n0 * ny;

      Mx += Bestx;
      My += Besty;
      Mxx += Bestx * Bestx;
      Mxy += Bestx * Besty;
      Myy += Besty * Besty;
      N++;
    }

    const double Ex = Mx / N, Ey = My / N;
    const double Cxx = Mxx / N - Ex * Ex;
    const double Cxy = Mxy / N - Ex * Ey;
    const double Cyy = Myy / N - Ey * Ey;

    // Float atan2f/cosf/sinf, as upstream.
    const double NormalTheta = .5 * atan2f(-2 * Cxy, (Cyy - Cxx));
    Lines[Edge][0] = Ex;
    Lines[Edge][1] = Ey;
    Lines[Edge][2] = cosf(NormalTheta);
    Lines[Edge][3] = sinf(NormalTheta);
  }

  IntersectLines(Lines, pQuad);
}

// Dense-profile refinement. Along each side a profile of bilinear taps across the edge is taken
// every ~1.5 px; the edge sits at the centre of mass of the positive gradient lobe around the
// profile's strongest step (unsquared weights are exact for an area-sampled edge at any blur
// width), and a strength-weighted total-least-squares line is fitted through the points.
constexpr float kProfileStep = 0.25f;  // pixels between taps
constexpr double kProfileSpacing = 1.5;  // pixels between profiles along a side
constexpr float kLobeCut = 0.05f;        // the lobe ends where the gradient falls below this fraction
constexpr float kMinStep = 3.0f;         // weakest accepted step, in grey levels over two taps

constexpr double kTruncatedFraction = 0.25;  // profiles touching a window end that mark a blurred quad
constexpr double kMinBlurRamp = 2.0;  // narrowest 20% to 80% rise, in pixels, of a blurred edge
constexpr double kLevelTaps = 20;  // taps across the window of the level pass (finest step 0.25 px)
constexpr double kMinLevelContrast = 50.0;  // smallest white minus black, in grey levels, the level pass accepts
constexpr double kLevelSpacing = 1.5;  // pixels between its profiles along a side
constexpr int kMaxProfileTaps = 96;
constexpr double kMinShrinkRatio = 1.0 / 3.0;  // least payload shrink, relative to the border's, taken as clipping
constexpr double kPixelReach = 4.0;      // widest window of the whole-pixel pass, in pixels either side
constexpr double kPixelTruncated = 0.1;  // its profiles touching a window end that mark a blurred quad
constexpr double kSmoothCell = 6.0;      // cells at least this wide, in pixels, are smoothed along the side
constexpr int kMaxPixelProfiles = 512;   // its profiles per side
constexpr int kMaxDifferences = 32;      // its pixel differences per profile
constexpr int kPrefetchProfiles = 8;     // how far ahead it asks for the pixels of its profiles
constexpr double kCrossingCells = 0.6;  // ramps wider than this many cells use the halfway crossing

// Fits a weighted total-least-squares line through points given relative to the side's midpoint. Points far from the
// line are dropped and the line refitted.
// pBxs, pBys: the points; compacted in place when some are dropped.
// ws: their weights, compacted with them.
// Used: number of points.
// Range: search radius in pixels; it sets how far a point may lie from the line.
// mx, my: receive the line's centre.
// pNormalTheta: receives the angle of its normal, in radians.
void FitSide(double *pBxs, double *pBys, double *ws, int Used, double Range, double *mx, double *my,
             double *pNormalTheta) {
  auto Fit = [&](int n) {
    double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0;
    for (int i = 0; i < n; ++i) {
      sw += ws[i];
      sx += ws[i] * pBxs[i];
      sy += ws[i] * pBys[i];
      sxx += ws[i] * pBxs[i] * pBxs[i];
      sxy += ws[i] * pBxs[i] * pBys[i];
      syy += ws[i] * pBys[i] * pBys[i];
    }
    *mx = sx / sw;
    *my = sy / sw;
    const double Cxx = sxx / sw - *mx * *mx;
    const double Cxy = sxy / sw - *mx * *my;
    const double Cyy = syy / sw - *my * *my;
    *pNormalTheta = 0.5 * std::atan2(-2 * Cxy, Cyy - Cxx);
  };
  Fit(Used);
  // Drop points further than about a pixel from the line and refit, if most of them agree.
  const double Tol = 1.0 + 0.1 * Range;
  const double lx = -std::sin(*pNormalTheta), ly = std::cos(*pNormalTheta);  // the line's direction
  int Kept = 0;
  for (int i = 0; i < Used; ++i) {
    if (std::fabs((pBxs[i] - *mx) * -ly + (pBys[i] - *my) * lx) > Tol) continue;
    pBxs[Kept] = pBxs[i];
    pBys[Kept] = pBys[i];
    ws[Kept] = ws[i];
    ++Kept;
  }
  if (Kept < Used && Kept >= 3 && 2 * Kept >= Used) Fit(Kept);
}

// Takes profiles within Range either side of each side, refits the sides and intersects them into new corners. With
// Cell > 0, an edge whose ramp is wider than 0.6 of a cell is placed where the image crosses halfway between the white
// and black a half cell either side of it, which stays exact for any symmetric blur under about two cells (the
// gradient's centre of mass does not). Returns false, leaving the quad as it was, if Range needs too many taps.
// Range: search radius in pixels.
// Cell: cell size in pixels, 0 if unknown.
// pImage: the image.
// pQuad: the quad, refined in place.
// pEdgeWidth: receives the mean width of the gradient lobes in pixels, 0 if none.
// pTruncated: if given, receives the fraction of lobes that run into a window end.
bool ProfilePass(float Range, double Cell, const Image *pImage, Quad *pQuad,
                 double *pEdgeWidth, double *pTruncated = nullptr) {
  const int Taps = 2 * static_cast<int>(Range / kProfileStep) + 3;
  constexpr int kMaxTaps = 96;
  if (Taps > kMaxTaps) return false;
  double WidthSum = 0;
  int WidthN = 0, Touching = 0;
  double Lines[4][4];

  for (int Edge = 0; Edge < 4; Edge++) {
    const SideSampler Side(pQuad, Edge);
    const double nx = Side.nx, ny = Side.ny, xm = Side.xm, ym = Side.ym;
    const float Fnx = Side.Fnx, Fny = Side.Fny;
    const int np = Side.Profiles(kProfileSpacing);
    // The refined points of this side, relative to its midpoint, and their weights.
    double Bxs[kMaxProfilePoints], Bys[kMaxProfilePoints], ws[kMaxProfilePoints];
    int Used = 0;

    for (int s = 0; s < np; s++) {
      const double Alpha = (1.0 + s) / (np + 1);
      double x0, y0;
      Side.PointAt(Alpha, &x0, &y0);
      float Prof[kMaxTaps];
      if (!geom::SampleLine(pImage, static_cast<float>(x0), static_cast<float>(y0), -Range - kProfileStep, kProfileStep, Fnx,
                            Fny, Taps, Prof)) {
        continue;
      }

      // Gradient along the normal (outside brighter than inside for a normal border).
      float g[kMaxTaps];
      float Best;
      int bj;
      geom::GradientPeak(Prof, Taps, g, &Best, &bj);
      if (bj < 0 || Best < kMinStep) continue;
      int jl = bj, jr = bj;
      while (jl > 1 && g[jl - 1] > kLobeCut * Best) jl--;
      while (jr < Taps - 2 && g[jr + 1] > kLobeCut * Best) jr++;
      double gs = 0, gj = 0;
      for (int j = jl; j <= jr; ++j) {
        gs += g[j];
        gj += static_cast<double>(g[j]) * j;
      }
      if (jl == 1 || jr == Taps - 2) ++Touching;
      WidthSum += (jr - jl + 1) * kProfileStep;
      ++WidthN;
      double cj = gj / gs;  // the edge's position, in taps
      if (Cell > 0 && (jr - jl + 1) * kProfileStep > kCrossingCells * Cell) {
        const double Half = 0.5 * Cell;
        for (int Iter = 0; Iter < 3; ++Iter) {
          const double Pos = -Range - kProfileStep + kProfileStep * cj;
          double White, Black;
          if (!geom::SampleEdge<float>(pImage, x0 + (Pos - Half) * nx, y0 + (Pos - Half) * ny, &White) ||
              !geom::SampleEdge<float>(pImage, x0 + (Pos + Half) * nx, y0 + (Pos + Half) * ny, &Black)) {
            break;
          }
          const double Mid = 0.5 * (White + Black);  // along +n the image goes from black to white
          // the profile's rising crossing of `Mid` nearest the current estimate
          double BestC = -1, BestD = 1e9;
          for (int j = std::max(0, jl - 2); j + 1 <= std::min(Taps - 1, jr + 2); ++j) {
            if (!(Prof[j] <= Mid && Prof[j + 1] > Mid)) continue;
            const double c = j + (Mid - Prof[j]) / (Prof[j + 1] - Prof[j]);
            if (std::fabs(c - cj) < BestD) {
              BestD = std::fabs(c - cj);
              BestC = c;
            }
          }
          if (BestC < 0) break;
          const bool Settled = std::fabs(BestC - cj) < 1e-3;
          cj = BestC;
          if (Settled) break;
        }
      }
      const double n0 = -Range - kProfileStep + kProfileStep * cj;
      Bxs[Used] = x0 + n0 * nx - xm;
      Bys[Used] = y0 + n0 * ny - ym;
      ws[Used] = Best;
      Used++;
    }
    if (Used < 3) {
      // Too few usable profiles: keep this side where it was.
      Side.KeepLine(Lines[Edge]);
      continue;
    }
    double mx = 0, my = 0, NormalTheta = 0;
    FitSide(Bxs, Bys, ws, Used, Range, &mx, &my, &NormalTheta);
    Side.FittedLine(mx, my, NormalTheta, Lines[Edge]);
  }
  IntersectLines(Lines, pQuad);
  *pEdgeWidth = WidthN > 0 ? WidthSum / WidthN : 0.0;
  if (pTruncated != nullptr) *pTruncated = WidthN > 0 ? static_cast<double>(Touching) / WidthN : 0.0;
  return true;
}

// Refits a motion-blurred quad. Each profile spans the outer quiet zone to the middle of the border; the edge is placed
// where it crosses halfway between the side's white (outer end) and black (inner end) levels, which is exact for a
// symmetric blur. Returns false, leaving the quad as it was, if no side could be refitted.
// Cell: cell size in pixels.
// pImage: the image.
// pQuad: the quad, refined in place.
// pRamp: if given, receives the median 20% to 80% rise in pixels; unchanged if nothing was measured.
bool LevelPass(double Cell, const Image *pImage, Quad *pQuad, double *pRamp = nullptr) {
  const double r_out = std::min(0.5 * Cell, 20.0), r_in = std::min(0.5 * Cell, 20.0);
  const float Step = static_cast<float>(std::max<double>(kProfileStep, std::min(1.0, (r_in + r_out) / kLevelTaps)));
  const int Taps = static_cast<int>((r_in + r_out) / Step) + 1;
  if (Taps < 8 || Taps > kMaxProfileTaps) return false;
  const int Ends = std::max(2, static_cast<int>(1.0f / Step));
  double Lines[4][4];
  bool Any = false;
  double Widths[4 * kMaxProfilePoints];
  int Nwidths = 0;
  float Profiles[kMaxProfilePoints][kMaxProfileTaps];

  for (int Edge = 0; Edge < 4; Edge++) {
    const SideSampler Side(pQuad, Edge);
    const double nx = Side.nx, ny = Side.ny, xm = Side.xm, ym = Side.ym;
    const float Fnx = Side.Fnx, Fny = Side.Fny;
    const int np = Side.Profiles(kLevelSpacing);

    // Tap m of the profile through (x0, y0); false outside the image.
    auto at = [&](float fx0, float fy0, int m, float *v) {
      const float u = static_cast<float>(-r_in) + Step * m;
      int xi, yi;
      float fx, fy;
      geom::TapAlong<float, false>(fx0, fy0, u, Fnx, Fny, &xi, &yi, &fx, &fy);
      if (!geom::BlockInside(pImage, xi, yi)) return false;
      *v = BilinearAt<float>(pImage, xi, yi, fx, fy);
      return true;
    };
    double px[kMaxProfilePoints], py[kMaxProfilePoints], Outer[kMaxProfilePoints], Inner[kMaxProfilePoints];
    int Count = 0;
    // Three profiles whose ends differ by too little rule the side out before the rest are sampled.
    bool Contrast = false;
    for (int k = 1; k <= 3 && !Contrast; ++k) {
      double x0, y0;
      Side.PointAt(k / 4.0, &x0, &y0);
      const float fx0 = static_cast<float>(x0), fy0 = static_cast<float>(y0);
      float lo = 0, hi = 0;
      Contrast = at(fx0, fy0, 0, &lo) && at(fx0, fy0, Taps - 1, &hi) && hi - lo >= kMinLevelContrast;
    }
    for (int s = 0; s < np && Contrast; s++) {
      const double Alpha = (1.0 + s) / (np + 1);
      double x0, y0;
      Side.PointAt(Alpha, &x0, &y0);
      const float *pr = Profiles[Count];
      if (!geom::SampleLine(pImage, static_cast<float>(x0), static_cast<float>(y0), static_cast<float>(-r_in), Step, Fnx, Fny,
                            Taps, Profiles[Count])) {
        continue;
      }
      double lo = 0, hi = 0;
      for (int m = 0; m < Ends; ++m) {
        lo += pr[m];
        hi += pr[Taps - 1 - m];
      }
      Inner[Count] = lo / Ends;
      Outer[Count] = hi / Ends;
      px[Count] = x0;
      py[Count] = y0;
      ++Count;
    }
    double Bxs[kMaxProfilePoints], Bys[kMaxProfilePoints], ws[kMaxProfilePoints];
    int Used = 0;
    if (Count >= 3) {
      double Tmp[kMaxProfilePoints];
      std::copy(Outer, Outer + Count, Tmp);
      const double White = geom::MedianInPlace(Tmp, Count);
      std::copy(Inner, Inner + Count, Tmp);
      const double Black = geom::MedianInPlace(Tmp, Count);
      if (White - Black >= kMinLevelContrast) {
        const double Mid = 0.5 * (White + Black), Margin = 0.25 * (White - Black);
        for (int i = 0; i < Count; ++i) {
          if (Outer[i] < Mid + Margin || Inner[i] > Mid - Margin) continue;
          const float *pr = Profiles[i];
          int Below = 0, Below20 = 0, Below80 = 0;
          for (int m = 0; m < Taps; ++m) {
            Below += pr[m] < Mid;
            Below20 += pr[m] < Mid - 0.3 * (White - Black);
            Below80 += pr[m] < Mid + 0.3 * (White - Black);
          }
          Widths[Nwidths++] = Step * (Below80 - Below20);
          if (Below < 1 || Below >= Taps) continue;
          double Frac = 0.5;
          if (pr[Below] > pr[Below - 1]) {
            Frac = std::min(1.0, std::max(0.0, (Mid - pr[Below - 1]) / (pr[Below] - pr[Below - 1])));
          }
          const double n0 = -r_in + Step * (Below - 1 + Frac);
          Bxs[Used] = px[i] + n0 * nx - xm;
          Bys[Used] = py[i] + n0 * ny - ym;
          ws[Used] = 1.0;
          ++Used;
        }
      }
    }
    if (Used < 3) {
      Side.KeepLine(Lines[Edge]);
      continue;
    }
    Any = true;
    double mx = 0, my = 0, NormalTheta = 0;
    FitSide(Bxs, Bys, ws, Used, 0.5 * (r_in + r_out), &mx, &my, &NormalTheta);
    Side.FittedLine(mx, my, NormalTheta, Lines[Edge]);
  }
  if (!Any) return false;
  if (pRamp != nullptr && Nwidths > 0) {
    *pRamp = geom::MedianInPlace(Widths, Nwidths);
  }
  IntersectLines(Lines, pQuad);
  return true;
}

// Heckbert's projective map of the unit square onto a quad, whose corners 0..3 are the square's (0,0), (1,0), (1,1)
// and (0,1).
struct SquareMap {
  double a, b, c, d, e, f, g, h;

  // Computes the map.
  // q: the quad.
  explicit SquareMap(const Quad *q) {
    const double dx1 = q->p[1][0] - q->p[2][0], dx2 = q->p[3][0] - q->p[2][0];
    const double dy1 = q->p[1][1] - q->p[2][1], dy2 = q->p[3][1] - q->p[2][1];
    const double sx = q->p[0][0] - q->p[1][0] + q->p[2][0] - q->p[3][0];
    const double sy = q->p[0][1] - q->p[1][1] + q->p[2][1] - q->p[3][1];
    const double Den = dx1 * dy2 - dx2 * dy1;
    g = Den != 0 ? (sx * dy2 - dx2 * sy) / Den : 0;
    h = Den != 0 ? (dx1 * sy - sx * dy1) / Den : 0;
    a = q->p[1][0] - q->p[0][0] + g * q->p[1][0];
    b = q->p[3][0] - q->p[0][0] + h * q->p[3][0];
    c = q->p[0][0];
    d = q->p[1][1] - q->p[0][1] + g * q->p[1][1];
    e = q->p[3][1] - q->p[0][1] + h * q->p[3][1];
    f = q->p[0][1];
  }

  // Maps a point of the unit square into the image.
  // u, v: the point in the square.
  // x, y: receive the image position.
  void Apply(double u, double v, double *x, double *y) const {
    const double w = 1.0 / (g * u + h * v + 1);
    *x = (a * u + b * v + c) * w;
    *y = (d * u + e * v + f) * w;
  }
};

// Returns the centre of mass, in taps of pProf, of the strongest gradient lobe in pProf[From..to]; -1 if there is none.
// pProf: the profile; one tap either side of the range is read too.
// From, to: first and last tap, both included, at most 62 apart.
// Falling: takes the strongest negative lobe instead of the strongest positive one.
double LobeCentroid(const float *pProf, int From, int to, bool Falling) {
  float p[64], g[64], Best = 0;
  int bj = -1;
  const int Taps = to - From + 3;
  const float Sign = Falling ? -1.0f : 1.0f;
  for (int j = 0; j < Taps; ++j) p[j] = Sign * pProf[From - 1 + j];
  geom::GradientPeak(p, Taps, g, &Best, &bj);
  if (bj < 0) return -1;
  int jl = bj, jr = bj;
  while (jl > 1 && g[jl - 1] > kLobeCut * Best) jl--;
  while (jr < Taps - 2 && g[jr + 1] > kLobeCut * Best) jr++;
  double sg = 0, sj = 0;
  for (int j = jl; j <= jr; ++j) {
    sg += g[j];
    sj += static_cast<double>(g[j]) * j;
  }
  return From - 1 + sj / sg;
}

// Takes evenly spaced samples from one point to another. Returns false if the points coincide or either is outside the
// image.
// pImage: the image.
// x0, y0: the first sample, in pixel-edge coordinates.
// x1, y1: the last sample.
// n: number of samples, at least 2.
// pProf: receives the samples.
// pStep: receives their spacing in pixels.
bool SampleSegment(const Image *pImage, double x0, double y0, double x1, double y1, int n, float *pProf, double *pStep) {
  const double Length = std::hypot(x1 - x0, y1 - y0);
  *pStep = Length / (n - 1);
  return Length > 0 && geom::SampleLine(pImage, static_cast<float>(x0), static_cast<float>(y0), 0.0f, static_cast<float>(*pStep),
                                        static_cast<float>((x1 - x0) / Length), static_cast<float>((y1 - y0) / Length), n, pProf);
}

// Measures how far the edges between the payload's black and white cells have moved into the black: positive when black
// regions are smaller than their cells, about 0 when only the border is irregular. Fits shift = delta * polarity +
// scale * (line - middle), as the fitted outline may be smaller than the tag. Returns false with too few edges of
// either polarity or more than 16 cells.
// q: the fitted outline.
// WidthCells: border width of the tag in cells.
// pImage: the image.
// Mid: grey level separating black cells from white ones.
// pShrink: receives delta in pixels.
bool PayloadShrink(const Quad *q, int WidthCells, const Image *pImage, double Mid, double *pShrink) {
  constexpr int kN = 17;
  const SquareMap Map(q);
  const double Cells = WidthCells;
  // The payload's cell centres, their positions and their samples, shared by both directions.
  constexpr int kMaxCells = 16;
  if (WidthCells > kMaxCells) return false;
  double xs[kMaxCells][kMaxCells], ys[kMaxCells][kMaxCells];
  bool Inside[kMaxCells][kMaxCells], Light[kMaxCells][kMaxCells];
  for (int r = 1; r < WidthCells - 1; ++r) {
    for (int c = 1; c < WidthCells - 1; ++c) Map.Apply((c + 0.5) / Cells, (r + 0.5) / Cells, &xs[r][c], &ys[r][c]);
    for (int c = 1; c < WidthCells - 1; ++c) {
      double SampleValue = 0;
      Inside[r][c] = geom::SampleEdge<float>(pImage, xs[r][c], ys[r][c], &SampleValue);
      Light[r][c] = Inside[r][c] && SampleValue >= Mid;
    }
  }
  double Spp = 0, Spk = 0, Skk = 0, Sps = 0, Sks = 0;
  int Rising = 0, Falling = 0;
  for (int Axis = 0; Axis < 2; ++Axis) {
    for (int Row = 1; Row < WidthCells - 1; ++Row) {
      for (int Col = 2; Col < WidthCells - 1; ++Col) {
        // The cells before and after the line `Col` across this axis.
        const int r0 = Axis == 0 ? Row : Col - 1, c0 = Axis == 0 ? Col - 1 : Row;
        const int r1 = Axis == 0 ? Row : Col, c1 = Axis == 0 ? Col : Row;
        const bool White = Light[r0][c0];
        if (Inside[r0][c0] && Inside[r1][c1] && Light[r1][c1] != White) {
          const double x0 = xs[r0][c0], y0 = ys[r0][c0];
          float Prof[kN];
          double Step;
          const bool Sampled = SampleSegment(pImage, x0, y0, xs[r1][c1], ys[r1][c1], kN, Prof, &Step);
          const double j = Sampled ? LobeCentroid(Prof, 1, kN - 2, White) : -1;
          if (j >= 0) {
            const double Along = Col / Cells, Across = (Row + 0.5) / Cells;
            double LineX, LineY;
            Map.Apply(Axis == 0 ? Along : Across, Axis == 0 ? Across : Along, &LineX, &LineY);
            const double Shift = j * Step - std::hypot(LineX - x0, LineY - y0);
            const double Polarity = White ? 1 : -1, Line = Col - 0.5 * Cells;
            Spp += 1;
            Spk += Polarity * Line;
            Skk += Line * Line;
            Sps += Polarity * Shift;
            Sks += Line * Shift;
            ++(White ? Falling : Rising);
          }
        }
      }
    }
  }
  const double Det = Spp * Skk - Spk * Spk;
  if (Rising < 3 || Falling < 3 || Det <= 1e-9) return false;
  *pShrink = (Sps * Skk - Sks * Spk) / Det;
  return true;
}

// Clipped exposure shrinks every black region by about the same distance delta, so a border that should be one cell
// wide measures cell - 2 delta while the fitted outline is itself 2 delta small. Measures the border's width across
// white payload cells and returns delta in pixels (0 when the levels are not clipped, too few cells can be measured, or
// the sides disagree).
// q: the fitted outline.
// WidthCells: border width of the tag in cells.
// pImage: the image.
double ClipBias(const Quad *q, int WidthCells, const Image *pImage) {
  const double Cells = WidthCells;
  const SquareMap Map(q);
  double BlackV[64], WhiteV[64];
  int nb = 0, nw = 0;
  auto at = [&](double u, double v, double *pOut) {
    double x, y;
    Map.Apply(u, v, &x, &y);
    return geom::SampleEdge<float>(pImage, x, y, pOut);
  };
  for (int i = 0; i < WidthCells && nb < 62; ++i) {  // border cells along the top and bottom
    double v;
    if (at((i + 0.5) / Cells, 0.5 / Cells, &v)) BlackV[nb++] = v;
    if (at((i + 0.5) / Cells, (Cells - 0.5) / Cells, &v)) BlackV[nb++] = v;
  }
  for (int i = 0; i < WidthCells && nw < 62; ++i) {  // the quiet ring half a cell outside
    double v;
    if (at((i + 0.5) / Cells, -0.5 / Cells, &v)) WhiteV[nw++] = v;
    if (at((i + 0.5) / Cells, (Cells + 0.5) / Cells, &v)) WhiteV[nw++] = v;
  }
  if (nb < 4 || nw < 4) return 0;
  const double Black = geom::MedianInPlace(BlackV, nb), White = geom::MedianInPlace(WhiteV, nw);
  if (White < 250 && Black > 4) return 0;
  const double Mid = 0.5 * (Black + White);

  constexpr int kN = 33;
  double Sum = 0, SideSum[4] = {0, 0, 0, 0};
  int n = 0, SideN[4] = {0, 0, 0, 0};
  for (int Side = 0; Side < 4; ++Side) {
    for (int c = 1; c < WidthCells - 1; ++c) {
      const double a = (c + 0.5) / Cells;
      // (u, v) at depth t (in cells) inward from side `Side`, at position a along it
      auto uv = [&](double t, double *u, double *v) {
        const double tt = t / Cells;
        *u = Side == 0 ? a : Side == 1 ? 1 - tt : Side == 2 ? a : tt;
        *v = Side == 0 ? tt : Side == 1 ? a : Side == 2 ? 1 - tt : a;
      };
      auto Place = [&](double t, double *x, double *y) {
        double u, v;
        uv(t, &u, &v);
        Map.Apply(u, v, x, y);
      };
      double x1, y1, SampleValue;
      Place(1.5, &x1, &y1);
      if (!geom::SampleEdge<float>(pImage, x1, y1, &SampleValue) || SampleValue < Mid) continue;  // a dark payload cell
      double x0, y0, Step;
      Place(-0.5, &x0, &y0);
      float Prof[kN];
      if (!SampleSegment(pImage, x0, y0, x1, y1, kN, Prof, &Step)) continue;
      const double jo = LobeCentroid(Prof, 1, kN / 2 - 1, true);
      const double ji = LobeCentroid(Prof, kN / 2 + 1, kN - 2, false);
      if (jo < 0 || ji < 0) continue;
      const double BorderPx = (ji - jo) * Step;
      double ax, ay, bx, by;
      Place(0.0, &ax, &ay);
      Place(1.0, &bx, &by);
      const double CellPx = std::hypot(bx - ax, by - ay);
      const double d = (CellPx - BorderPx) / (2.0 * (1.0 - 1.0 / Cells));
      Sum += d;
      SideSum[Side] += d;
      ++n;
      ++SideN[Side];
    }
  }
  if (n < 4) return 0;
  const double Delta = Sum / n;
  for (int Side = 0; Side < 4; ++Side) {
    if (SideN[Side] > 0 && std::fabs(SideSum[Side] / SideN[Side] - Delta) > 0.05 + 0.25 * std::fabs(Delta)) {
      return 0;  // the sides disagree: the border is not one cell wide
    }
  }
  if (std::fabs(Delta) <= 0.02 || std::fabs(Delta) >= 1.5) return 0;
  // Clipping moves the payload's edges as well; a border that is not one cell wide leaves them in place.
  double Shrink = 0;
  if (!PayloadShrink(q, WidthCells, pImage, Mid, &Shrink) || Shrink / Delta < kMinShrinkRatio) return 0;
  return Delta;
}

// Moves every side of a quad outward and re-intersects them.
// q: the quad, changed in place.
// d: the distance in pixels.
void GrowQuad(Quad *q, double d) {
  double cx = 0, cy = 0, px[4], py[4], dx[4], dy[4];
  for (int k = 0; k < 4; ++k) {
    cx += 0.25 * q->p[k][0];
    cy += 0.25 * q->p[k][1];
  }
  for (int k = 0; k < 4; ++k) {
    const double ax = q->p[k][0], ay = q->p[k][1];
    const double ex = q->p[(k + 1) & 3][0] - ax, ey = q->p[(k + 1) & 3][1] - ay;
    const double Len = std::hypot(ex, ey);
    double nx = ey / Len, ny = -ex / Len;
    if ((ax - cx) * nx + (ay - cy) * ny < 0) {
      nx = -nx;
      ny = -ny;
    }
    px[k] = ax + nx * d;
    py[k] = ay + ny * d;
    dx[k] = ex / Len;
    dy[k] = ey / Len;
  }
  for (int k = 0; k < 4; ++k) {
    const int p = (k + 3) & 3;
    double x, y;
    if (!geom::IntersectDirected(px[p], py[p], dx[p], dy[p], px[k], py[k], dx[k], dy[k], &x, &y)) return;
    q->p[k][0] = static_cast<float>(x);
    q->p[k][1] = static_cast<float>(y);
  }
}

// Runs the first pass on whole pixels: each profile runs along the pixel row or column nearest the side's normal, one
// per row or column; the edge is the centre of mass of the differences between neighbouring pixels. Returns false,
// leaving the quad as it was, for wide ramps or ones that run into the window ends (a blurred quad).
// Range: search radius in pixels.
// Cell: cell size in pixels.
// pImage: the image.
// pQuad: the quad, refined in place.
bool PixelPass(float Range, double Cell, const Image *pImage, Quad *pQuad) {
  double Lines[4][4], WidthSum = 0, RowsTotal = 0;
  int WidthN = 0, Touching = 0;
  for (int k = 0; k < 4; ++k) {
    const auto &a = pQuad->p[k], &b = pQuad->p[(k + 1) & 3];
    RowsTotal += std::max(std::fabs(a[0] - b[0]), std::fabs(a[1] - b[1]));
  }
  const int Smooth = Cell >= kSmoothCell ? 1 : 0;
  const int Minimum = static_cast<int>(kMinStep) * (Smooth != 0 ? 4 : 1);
#if defined(VKAPRILTAG_LOBE_SIMD)
  int16_t Columns[8][40] = {};
#endif

  for (int Edge = 0; Edge < 4; ++Edge) {
    const SideSampler Side(pQuad, Edge);
    const bool Rows = std::fabs(Side.nx) >= std::fabs(Side.ny);
    const double NAxis = Rows ? Side.nx : Side.ny, Scale = std::fabs(NAxis);
    const int Sign = NAxis > 0 ? 1 : -1;
    const double Reach = Range / Scale;
    // t counts the rows (or columns) along the side, u the pixels across it.
    const auto &a = pQuad->p[Side.a], &b = pQuad->p[Side.b];
    const double ta = a[Rows], tb = b[Rows], ua = a[!Rows], Slope = (b[!Rows] - ua) / (tb - ta);
    const double lo = std::min(ta, tb), hi = std::max(ta, tb), Margin = std::min(1.5, 0.1 * (hi - lo));
    const int End = Rows ? pImage->Height : pImage->Width, u_end = Rows ? pImage->Width : pImage->Height;
    const ptrdiff_t dt = Rows ? pImage->Stride : 1, du = Rows ? 1 : pImage->Stride;
    const int t0 = static_cast<int>(std::ceil(std::min<double>(End, std::max<double>(Smooth, lo + Margin - 0.5))));
    const int t1 = static_cast<int>(std::floor(std::max(-1.0, std::min<double>(End - 1 - Smooth, hi - Margin - 0.5))));
    const int Step = 1 + std::max(0, t1 - t0) / kMaxPixelProfiles;
    double Bxs[kMaxPixelProfiles], Bys[kMaxPixelProfiles], ws[kMaxPixelProfiles];
    int Used = 0;
    // The profile at t: difference j of its n lies on the pixel boundary first + j. False if it leaves the image.
    auto Window = [&](int t, int *pFirst, int *n) {
      const double ue = ua + (t + 0.5 - ta) * Slope;
      if (!(ue - Reach > 0 && ue + Reach < u_end)) return false;
      *pFirst = static_cast<int>(std::ceil(ue - Reach));
      *n = static_cast<int>(std::floor(ue + Reach)) - *pFirst + 1;
      return *n >= 2 && *n <= kMaxDifferences;
    };
    // Adds the edge found at t; false once too many run into the window ends.
    auto AddLobe = [&](int t, int pFirst, int n, const lobe::Lobe &l) {
      if (l.First == 0 || l.Last == n - 1) ++Touching;
      if (Touching > kPixelTruncated * RowsTotal) return false;
      WidthSum += (l.Last - l.First + 1) * Scale;
      ++WidthN;
      const double tc = t + 0.5, Pos = pFirst + static_cast<double>(l.Moment) / l.Sum;
      Bxs[Used] = (Rows ? Pos : tc) - Side.xm;
      Bys[Used] = (Rows ? tc : Pos) - Side.ym;
      ws[Used] = l.Best;
      ++Used;
      return true;
    };
    // Profiles along rows start a cache line each, and columns share one per 64: the hardware foresees neither.
    const int Across = static_cast<int>(2 * Reach) + 1;
    auto PrefetchAt = [&](int t) {
      const ptrdiff_t u = static_cast<ptrdiff_t>(ua + (t + 0.5 - ta) * Slope - Reach);
      if (Rows) {
        geom::Prefetch(pImage->pData, t * dt + u);
        geom::Prefetch(pImage->pData, t * dt + u + Across);
      } else {
        for (int k = 0; k <= Across; ++k) geom::Prefetch(pImage->pData, (u + k) * du + t);
      }
    };
    const int Lead = Rows ? kPrefetchProfiles * Step : 64;
    if (Rows) {
      for (int t = t0; t <= std::min(t1, t0 + Lead - Step); t += Step) PrefetchAt(t);
    } else if (t0 <= t1) {
      PrefetchAt(t0);
    }
    for (int t = t0; t <= t1;) {
      if (Rows) {
        if (t + Lead <= t1) PrefetchAt(t + Lead);
      } else if (((t - t0) & 63) == 0) {
        PrefetchAt(std::min(t + Lead, t1));
      }
#if defined(VKAPRILTAG_LOBE_SIMD)
      if (!Rows && Step == 1 && t + 7 <= t1) {
        int Firsts[8], ns[8], lo_u = INT32_MAX, hi_u = 0, n_max = 0;
        for (int k = 0; k < 8; ++k) {
          if (!Window(t + k, &Firsts[k], &ns[k])) {
            ns[k] = 0;
            continue;
          }
          lo_u = std::min(lo_u, Firsts[k] - 1);
          hi_u = std::max(hi_u, Firsts[k] - 1 + ns[k]);
          n_max = std::max(n_max, ns[k]);
        }
        if (n_max == 0) {
          t += 8;
          continue;
        }
        if (n_max <= lobe::kMaxSimdDifferences && hi_u - lo_u < lobe::kMaxColumnRows) {
          lobe::ColumnValues(pImage->pData + lo_u * du + t, pImage->Stride, hi_u - lo_u + 1, Smooth != 0, Columns);
          for (int k = 0; k < 8; ++k) {
            if (ns[k] == 0) continue;
            const int16_t *v = Columns[k] + (Firsts[k] - 1 - lo_u);
            lobe::Lobe Found;
            if (lobe::Find(lobe::Load(v), lobe::Load(v + 8), ns[k], Sign, Minimum, &Found) &&
                !AddLobe(t + k, Firsts[k], ns[k], Found)) {
              return false;
            }
          }
          t += 8;
          continue;
        }
      }
#endif
      const int at = t;
      t += Step;
      int First, n;
      if (!Window(at, &First, &n)) continue;
      const uint8_t *p = pImage->pData + at * dt + (First - 1) * du;
      lobe::Lobe Found;
      bool ok;
#if defined(VKAPRILTAG_LOBE_SIMD)
      if (Rows && n <= lobe::kMaxSimdDifferences && First + 15 <= u_end) {
        lobe::V16 a16, b16;
        lobe::RowValues(p, pImage->Stride, Smooth != 0, &a16, &b16);
        ok = lobe::Find(a16, b16, n, Sign, Minimum, &Found);
      } else
#endif
      if (Smooth != 0) {
        ok = lobe::FindScalar([&](int j) { const uint8_t *q = p + j * du; return 2 * q[0] + q[-dt] + q[dt]; }, n, Sign, Minimum, &Found);
      } else {
        ok = lobe::FindScalar([&](int j) { return static_cast<int>(p[j * du]); }, n, Sign, Minimum, &Found);
      }
      if (ok && !AddLobe(at, First, n, Found)) return false;
    }
    if (Used < 3) {
      Side.KeepLine(Lines[Edge]);
      continue;
    }
    double mx = 0, my = 0, NormalTheta = 0;
    FitSide(Bxs, Bys, ws, Used, Range, &mx, &my, &NormalTheta);
    Side.FittedLine(mx, my, NormalTheta, Lines[Edge]);
  }
  if (WidthN == 0 || Touching > kPixelTruncated * WidthN || WidthSum > kCrossingCells * Cell * WidthN) return false;
  IntersectLines(Lines, pQuad);
  return true;
}

// Moves the sides out where the clipped exposure of the tag shrank it.
// WidthAtBorder: border width of the tag in cells.
// pImage: the image.
// pQuad: the quad, changed in place.
void CorrectClipBias(int WidthAtBorder, const Image *pImage, Quad *pQuad) {
  const double Delta = ClipBias(pQuad, WidthAtBorder, pImage);
  if (Delta != 0) GrowQuad(pQuad, Delta);
}

// Refines a quad: the whole-pixel pass (or the GPU's result), else dense profiles with narrower or halfway-crossing
// refits, then the clipping correction.
// Decimation: the detector's decimation; it sets the search radius.
// WidthAtBorder: border width of the tag in cells, 0 if unknown.
// pImage: the full-resolution image.
// pQuad: the quad, refined in place.
// pGpu: if given, stands in for the whole-pixel pass.
void RefineEdgesProfile(int Decimation, int WidthAtBorder, const Image *pImage, Quad *pQuad, const GpuRefined *pGpu) {
  float Reach = static_cast<float>(Decimation + 1);
  double EdgeWidth = 0;
  // The cell size in pixels, from the first family's border width; 0 when there is none.
  double Cell = 0;
  if (WidthAtBorder > 0) Cell = geom::MeanSide(pQuad->p) / WidthAtBorder;
  double Truncated = 0;
  if (pGpu != nullptr) {
    if (pGpu->ok != 0) {
      std::copy(&pGpu->p[0][0], &pGpu->p[0][0] + 8, &pQuad->p[0][0]);
      if (pGpu->Delta != 0) GrowQuad(pQuad, pGpu->Delta);
      return;
    }
  } else if (Cell > 0) {
    const float Window = std::max(Reach, static_cast<float>(std::min(kPixelReach, 0.45 * Cell)));
    if (PixelPass(Window, Cell, pImage, pQuad)) {
      CorrectClipBias(WidthAtBorder, pImage, pQuad);
      return;
    }
  }
  if (!ProfilePass(Reach, Cell, pImage, pQuad, &EdgeWidth, &Truncated)) {
    RefineEdgesT<double>(Decimation, pImage, pQuad);
    return;
  }
  if (Cell <= 0) return;

  // Lobes running into the window ends mean a blurred quad: place its edges by the halfway crossing.
  bool Widened = false;
  if (Truncated > kTruncatedFraction) {
    Quad Before = *pQuad;
    double Ramp = 0;
    if (LevelPass(Cell, pImage, pQuad, &Ramp) && Ramp >= kMinBlurRamp) {
      Widened = true;
    } else {
      *pQuad = Before;
    }
  }

  // Narrow the window to the measured edge width (never above half a cell, so the next payload edge
  // stays out) and refit around the refined sides, while that still shrinks it.
  for (int Pass = 0; Pass < 3 && !Widened; ++Pass) {
    double NextPosition = std::max(1.5, 1.25 * EdgeWidth);
    if (Cell >= 3.0) NextPosition = std::min(NextPosition, 0.45 * Cell);
    if (NextPosition >= 0.9 * Reach) break;
    Reach = static_cast<float>(NextPosition);
    Quad Before = *pQuad;
    if (!ProfilePass(Reach, Cell, pImage, pQuad, &EdgeWidth)) {
      *pQuad = Before;
      break;
    }
  }
  CorrectClipBias(WidthAtBorder, pImage, pQuad);
}

}  // namespace

namespace testing {

void RefineEdgesExact(int Decimation, const Image *pImage, Quad *pQuad) { RefineEdgesT<double>(Decimation, pImage, pQuad); }

void IntersectLines(const double Lines[4][4], Quad *pQuad) { vkat::IntersectLines(Lines, pQuad); }

void FitSide(double *pBxs, double *pBys, double *ws, int Used, double Range, double *mx, double *my,
             double *pNormalTheta) {
  vkat::FitSide(pBxs, pBys, ws, Used, Range, mx, my, pNormalTheta);
}

}  // namespace testing

void RefineEdges(int Decimation, int WidthAtBorder, const Image *pImage, Quad *pQuad, const GpuRefined *pGpu) {
  RefineEdgesProfile(Decimation, WidthAtBorder, pImage, pQuad, pGpu);
}

}  // namespace vkat
