#include "vkapriltag/RefineEdges.h"

#include "vkapriltag/common/Options.h"

#include "Geometry.h"
#include "LobeKernels.h"
#include "TapKernels.h"
#include "TestHooks.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace apriltag_vulkan {
namespace {

// Set by the first profile pass when it gives the quad up unrefined.
thread_local bool g_stop = false;

// From APRILTAG_VK_REFINE_ABORT (read once): the usable fraction of a side's profiles below which the first
// pass gives the quad up; negative switches it off.
double RefineAbortFraction() {
  static const double fraction = Options::FromEnvironment().Float("APRILTAG_VK_REFINE_ABORT", -1.0);
  return fraction;
}

using geom::BilinearAt;

constexpr int kMaxProfilePoints = 96;

// Moves each corner to the intersection of its two adjacent fitted lines.
void IntersectLines(const double lines[4][4], Quad *quad) {
  for (int i = 0; i < 4; i++) {
    double x, y, det;
    geom::LineCorner(lines[i], lines[(i + 1) & 3], &x, &y, &det);
    // A degenerate intersection keeps the existing corner (as upstream).
    if (std::fabs(det) > 0.001) {
      quad->p[(i + 1) & 3][0] = x;
      quad->p[(i + 1) & 3][1] = y;
    }
  }
}

// The frame of one side of a quad: its unit normal (flipped for a reversed border) and midpoint, the
// points along the side where profiles are taken, and the line stored for the side.
struct SideSampler {
  const Quad *quad;
  int a, b;
  double nx, ny, mag, xm, ym;
  float fnx, fny;

  SideSampler(const Quad *q, int edge) : quad(q), a(edge), b((edge + 1) & 3) {
    nx = q->p[b][1] - q->p[a][1];
    ny = -q->p[b][0] + q->p[a][0];
    mag = std::sqrt(nx * nx + ny * ny);
    nx /= mag;
    ny /= mag;
    if (q->reversed_border) {
      nx = -nx;
      ny = -ny;
    }
    fnx = static_cast<float>(nx);
    fny = static_cast<float>(ny);
    xm = 0.5 * (q->p[a][0] + q->p[b][0]);
    ym = 0.5 * (q->p[a][1] + q->p[b][1]);
  }

  // The point a fraction alpha of the way from corner b to corner a.
  void PointAt(double alpha, double *x, double *y) const {
    *x = alpha * quad->p[a][0] + (1 - alpha) * quad->p[b][0];
    *y = alpha * quad->p[a][1] + (1 - alpha) * quad->p[b][1];
  }

  // The number of profiles, one per `spacing` pixels, at least 8 and at most kMaxProfilePoints.
  int Profiles(double spacing) const {
    return std::min(kMaxProfilePoints, std::max(8, static_cast<int>(mag / spacing)));
  }

  // The side's line, [Ex Ey nx ny], left where it was.
  void KeepLine(double line[4]) const {
    line[0] = xm;
    line[1] = ym;
    line[2] = nx;
    line[3] = ny;
  }

  // The side's line from a fit relative to the midpoint: its centre offset and normal angle.
  void FittedLine(double mx, double my, double normal_theta, double line[4]) const {
    line[0] = xm + mx;
    line[1] = ym + my;
    line[2] = std::cos(normal_theta);
    line[3] = std::sin(normal_theta);
  }
};

template <typename Sample>
void RefineEdgesT(int quad_decimate, const Image *im, Quad *quad) {
  double lines[4][4];  // for each line, [Ex Ey nx ny]

  for (int edge = 0; edge < 4; edge++) {
    const SideSampler side(quad, edge);
    const double nx = side.nx, ny = side.ny;

    const int nsamples = std::max(16, static_cast<int>(side.mag / 8));

    double Mx = 0, My = 0, Mxx = 0, Mxy = 0, Myy = 0, N = 0;

    const int range = quad_decimate + 1;
    const int steps_per_unit = 4;
    const int max_steps = 2 * steps_per_unit * range + 1;
    const Sample step_length = Sample(1) / steps_per_unit;
    const Sample grange = 1;
    const Sample snx = static_cast<Sample>(nx);
    const Sample sny = static_cast<Sample>(ny);

    for (int s = 0; s < nsamples; s++) {
      const double alpha = (1.0 + s) / (nsamples + 1);
      double x0, y0;
      side.PointAt(alpha, &x0, &y0);

      const Sample sx0 = static_cast<Sample>(x0);
      const Sample sy0 = static_cast<Sample>(y0);

      Sample Mn = 0;
      Sample Mcount = 0;

      // Bilinear tap at n + grange for virtual step v; false when it falls outside the image.
      auto tap = [&](int v, Sample *g) {
        const Sample n = -range + step_length * v;
        int xi, yi;
        Sample fx, fy;
        geom::TapAlong<Sample, true>(sx0, sy0, n + grange, snx, sny, &xi, &yi, &fx, &fy);
        if (!geom::BlockInside(im, xi, yi)) return false;
        *g = BilinearAt<Sample>(im, xi, yi, fx, fy);
        return true;
      };

      // The tap at n - grange is the n + grange tap of kLag = 2 * grange * steps_per_unit steps
      // earlier, kept in a ring.
      constexpr int kLag = 8;
      Sample ring_g[kLag];
      bool ring_in[kLag];
      for (int v = -kLag; v < 0; ++v) ring_in[v + kLag] = tap(v, &ring_g[v + kLag]);

      for (int step = 0; step < max_steps; ++step) {
        Sample g1 = 0;
        const bool in1 = tap(step, &g1);
        const int slot = step & (kLag - 1);
        const bool in2 = ring_in[slot];
        const Sample g2 = ring_g[slot];
        ring_in[slot] = in1;
        ring_g[slot] = g1;
        if (!in1 || !in2) continue;
        if (g1 < g2) continue;  // gradient points the wrong way

        const Sample n = -range + step_length * step;
        const Sample weight = (g2 - g1) * (g2 - g1);
        Mn += weight * n;
        Mcount += weight;
      }

      if (Mcount == 0) continue;

      const double n0 = static_cast<double>(Mn) / static_cast<double>(Mcount);
      const double bestx = x0 + n0 * nx;
      const double besty = y0 + n0 * ny;

      Mx += bestx;
      My += besty;
      Mxx += bestx * bestx;
      Mxy += bestx * besty;
      Myy += besty * besty;
      N++;
    }

    const double Ex = Mx / N, Ey = My / N;
    const double Cxx = Mxx / N - Ex * Ex;
    const double Cxy = Mxy / N - Ex * Ey;
    const double Cyy = Myy / N - Ey * Ey;

    // Float atan2f/cosf/sinf, as upstream.
    const double normal_theta = .5 * atan2f(-2 * Cxy, (Cyy - Cxx));
    lines[edge][0] = Ex;
    lines[edge][1] = Ey;
    lines[edge][2] = cosf(normal_theta);
    lines[edge][3] = sinf(normal_theta);
  }

  IntersectLines(lines, quad);
}

// Dense-profile refinement. Along each side a profile of bilinear taps across the edge is taken
// every ~1.5 px; the edge sits at the centre of mass of the positive gradient lobe around the
// profile's strongest step (unsquared weights are exact for an area-sampled edge at any blur
// width), and a strength-weighted total-least-squares line is fitted through the points.
constexpr float kProfileStep = 0.25f;   // pixels between taps
constexpr double kProfileSpacing = 1.5;  // pixels between profiles along a side
constexpr float kLobeCut = 0.05f;        // the lobe ends where the gradient falls below this fraction
constexpr float kMinStep = 3.0f;         // weakest accepted step, in grey levels over two taps

// Refinements of the profile fit, from APRILTAG_VK_PROFILE_FEATURES (a bit mask, read once; all six by default).
enum ProfileFeature : unsigned {
  kDropOutliers = 1u, kCoarseToFine = 2u, kHalfwayCrossing = 4u, kClipBias = 8u, kWidenBlur = 16u,
  kWholePixels = 32u
};
unsigned ProfileFeatures() {
  static const unsigned features = static_cast<unsigned>(
      Options::FromEnvironment().ULong("APRILTAG_VK_PROFILE_FEATURES").value_or(63ul));
  return features;
}

constexpr double kTruncatedFraction = 0.25;  // profiles touching a window end that mark a blurred quad
constexpr double kMinBlurRamp = 2.0;  // narrowest 20% to 80% rise, in pixels, of a blurred edge
constexpr double kLevelTaps = 20;      // taps across the window of the level pass (finest step 0.25 px)
constexpr double kMinLevelContrast = 50.0;  // smallest white minus black, in grey levels, the level pass accepts
constexpr double kLevelSpacing = 1.5;  // pixels between its profiles along a side
constexpr int kMaxProfileTaps = 96;
constexpr double kMinShrinkRatio = 1.0 / 3.0;  // least payload shrink, relative to the border's, taken as clipping
constexpr double kPixelReach = 4.0;       // widest window of the whole-pixel pass, in pixels either side
constexpr double kPixelTruncated = 0.1;   // its profiles touching a window end that mark a blurred quad
constexpr double kSmoothCell = 6.0;       // cells at least this wide, in pixels, are smoothed along the side
constexpr int kMaxPixelProfiles = 512;    // its profiles per side
constexpr int kMaxDifferences = 32;       // its pixel differences per profile
constexpr int kPrefetchProfiles = 8;      // how far ahead it asks for the pixels of its profiles
constexpr double kCrossingCells = 0.6;  // ramps wider than this many cells use the halfway crossing

// Weighted total-least-squares line through the points (relative to the side's midpoint): its centre
// and normal angle. With kDropOutliers, points far from the line are dropped and the line refitted.
void FitSide(double *bxs, double *bys, double *ws, int used, double range, double *mx, double *my,
             double *normal_theta) {
  auto fit = [&](int n) {
    double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0;
    for (int i = 0; i < n; ++i) {
      sw += ws[i];
      sx += ws[i] * bxs[i];
      sy += ws[i] * bys[i];
      sxx += ws[i] * bxs[i] * bxs[i];
      sxy += ws[i] * bxs[i] * bys[i];
      syy += ws[i] * bys[i] * bys[i];
    }
    *mx = sx / sw;
    *my = sy / sw;
    const double Cxx = sxx / sw - *mx * *mx;
    const double Cxy = sxy / sw - *mx * *my;
    const double Cyy = syy / sw - *my * *my;
    *normal_theta = 0.5 * std::atan2(-2 * Cxy, Cyy - Cxx);
  };
  fit(used);
  if ((ProfileFeatures() & kDropOutliers) != 0) {
    // Drop points further than about a pixel from the line and refit, if most of them agree.
    const double tol = 1.0 + 0.1 * range;
    const double lx = -std::sin(*normal_theta), ly = std::cos(*normal_theta);  // the line's direction
    int kept = 0;
    for (int i = 0; i < used; ++i) {
      if (std::fabs((bxs[i] - *mx) * -ly + (bys[i] - *my) * lx) > tol) continue;
      bxs[kept] = bxs[i];
      bys[kept] = bys[i];
      ws[kept] = ws[i];
      ++kept;
    }
    if (kept < used && kept >= 3 && 2 * kept >= used) fit(kept);
  }
}

// One pass: profiles within `range` pixels either side of each current side, the sides refitted and
// intersected into new corners. Reports the mean width of the gradient lobes in *edge_width.
// With `cell` > 0 and kHalfwayCrossing, an edge whose ramp is wider than 0.6 of a cell is placed where
// the image crosses halfway between the white and black a half cell either side of it, which stays
// exact for any symmetric blur under about two cells (the gradient's centre of mass does not).
// Returns false, leaving the quad as it was, if a side's fit is degenerate.
bool ProfilePass(float range, double cell, const Image *im, Quad *quad,
                 double *edge_width, double *truncated = nullptr) {
  const int taps = 2 * static_cast<int>(range / kProfileStep) + 3;
  constexpr int kMaxTaps = 96;
  if (taps > kMaxTaps) return false;
  const bool halfway = (ProfileFeatures() & kHalfwayCrossing) != 0;
  double width_sum = 0;
  int width_n = 0, touching = 0;
  double lines[4][4];
  const double abort_below = truncated != nullptr ? RefineAbortFraction() : -1.0;

  for (int edge = 0; edge < 4; edge++) {
    const SideSampler side(quad, edge);
    const double nx = side.nx, ny = side.ny, xm = side.xm, ym = side.ym;
    const float fnx = side.fnx, fny = side.fny;
    const int np = side.Profiles(kProfileSpacing);
    // The refined points of this side, relative to its midpoint, and their weights.
    double bxs[kMaxProfilePoints], bys[kMaxProfilePoints], ws[kMaxProfilePoints];
    int used = 0;

    for (int s = 0; s < np; s++) {
      // First pass only: half way along a side with too few usable profiles, give the quad up unrefined.
      if (abort_below >= 0 && s == np / 2 && s >= 8 && used < abort_below * s) {
        g_stop = true;
        *edge_width = 0;
        *truncated = 0;
        return true;
      }
      const double alpha = (1.0 + s) / (np + 1);
      double x0, y0;
      side.PointAt(alpha, &x0, &y0);
      float prof[kMaxTaps];
      if (!geom::SampleLine(im, static_cast<float>(x0), static_cast<float>(y0), -range - kProfileStep, kProfileStep, fnx,
                            fny, taps, prof)) {
        continue;
      }

      // Gradient along the normal (outside brighter than inside for a normal border).
      float g[kMaxTaps];
      float best;
      int bj;
      geom::GradientPeak(prof, taps, g, &best, &bj);
      if (bj < 0 || best < kMinStep) continue;
      int jl = bj, jr = bj;
      while (jl > 1 && g[jl - 1] > kLobeCut * best) jl--;
      while (jr < taps - 2 && g[jr + 1] > kLobeCut * best) jr++;
      double gs = 0, gj = 0;
      for (int j = jl; j <= jr; ++j) {
        gs += g[j];
        gj += static_cast<double>(g[j]) * j;
      }
      if (jl == 1 || jr == taps - 2) ++touching;
      width_sum += (jr - jl + 1) * kProfileStep;
      ++width_n;
      double cj = gj / gs;  // the edge's position, in taps
      if (cell > 0 && halfway &&
          (jr - jl + 1) * kProfileStep > kCrossingCells * cell) {
        const double half = 0.5 * cell;
        for (int iter = 0; iter < 3; ++iter) {
          const double pos = -range - kProfileStep + kProfileStep * cj;
          double white, black;
          if (!geom::SampleEdge<float>(im, x0 + (pos - half) * nx, y0 + (pos - half) * ny, &white) ||
              !geom::SampleEdge<float>(im, x0 + (pos + half) * nx, y0 + (pos + half) * ny, &black)) {
            break;
          }
          const double mid = 0.5 * (white + black);  // along +n the image goes from black to white
          // the profile's rising crossing of `mid` nearest the current estimate
          double best_c = -1, best_d = 1e9;
          for (int j = std::max(0, jl - 2); j + 1 <= std::min(taps - 1, jr + 2); ++j) {
            if (!(prof[j] <= mid && prof[j + 1] > mid)) continue;
            const double c = j + (mid - prof[j]) / (prof[j + 1] - prof[j]);
            if (std::fabs(c - cj) < best_d) {
              best_d = std::fabs(c - cj);
              best_c = c;
            }
          }
          if (best_c < 0) break;
          const bool settled = std::fabs(best_c - cj) < 1e-3;
          cj = best_c;
          if (settled) break;
        }
      }
      const double n0 = -range - kProfileStep + kProfileStep * cj;
      bxs[used] = x0 + n0 * nx - xm;
      bys[used] = y0 + n0 * ny - ym;
      ws[used] = best;
      used++;
    }
    {
      if (abort_below >= 0 && (used < 3 || used < abort_below * np)) {
        g_stop = true;
        *edge_width = 0;
        *truncated = 0;
        return true;
      }
    }
    if (used < 3) {
      // Too few usable profiles: keep this side where it was.
      side.KeepLine(lines[edge]);
      continue;
    }
    double mx = 0, my = 0, normal_theta = 0;
    FitSide(bxs, bys, ws, used, range, &mx, &my, &normal_theta);
    side.FittedLine(mx, my, normal_theta, lines[edge]);
  }
  IntersectLines(lines, quad);
  *edge_width = width_n > 0 ? width_sum / width_n : 0.0;
  if (truncated != nullptr) *truncated = width_n > 0 ? static_cast<double>(touching) / width_n : 0.0;
  return true;
}

// For quads whose edges are motion-blurred. Each profile spans the outer quiet zone to the middle of
// the border; the edge is placed where it crosses halfway between the side's white and black levels
// (the white from the outer end, the black from the inner end), which is exact for a symmetric blur.
// *ramp receives the median 20% to 80% rise. Returns false, leaving the quad as it was, if no side
// could be refitted.
bool LevelPass(double cell, const Image *im, Quad *quad, double *ramp = nullptr) {
  const double r_out = std::min(0.5 * cell, 20.0), r_in = std::min(0.5 * cell, 20.0);
  const float step = static_cast<float>(std::max<double>(kProfileStep, std::min(1.0, (r_in + r_out) / kLevelTaps)));
  const int taps = static_cast<int>((r_in + r_out) / step) + 1;
  if (taps < 8 || taps > kMaxProfileTaps) return false;
  const int ends = std::max(2, static_cast<int>(1.0f / step));
  double lines[4][4];
  bool any = false;
  double widths[4 * kMaxProfilePoints];
  int nwidths = 0;
  float profiles[kMaxProfilePoints][kMaxProfileTaps];

  for (int edge = 0; edge < 4; edge++) {
    const SideSampler side(quad, edge);
    const double nx = side.nx, ny = side.ny, xm = side.xm, ym = side.ym;
    const float fnx = side.fnx, fny = side.fny;
    const int np = side.Profiles(kLevelSpacing);

    // Tap m of the profile through (x0, y0); false outside the image.
    auto at = [&](float fx0, float fy0, int m, float *v) {
      const float u = static_cast<float>(-r_in) + step * m;
      int xi, yi;
      float fx, fy;
      geom::TapAlong<float, false>(fx0, fy0, u, fnx, fny, &xi, &yi, &fx, &fy);
      if (!geom::BlockInside(im, xi, yi)) return false;
      *v = BilinearAt<float>(im, xi, yi, fx, fy);
      return true;
    };
    double px[kMaxProfilePoints], py[kMaxProfilePoints], outer[kMaxProfilePoints], inner[kMaxProfilePoints];
    int count = 0;
    // Three profiles whose ends differ by too little rule the side out before the rest are sampled.
    bool contrast = false;
    for (int k = 1; k <= 3 && !contrast; ++k) {
      double x0, y0;
      side.PointAt(k / 4.0, &x0, &y0);
      const float fx0 = static_cast<float>(x0), fy0 = static_cast<float>(y0);
      float lo = 0, hi = 0;
      contrast = at(fx0, fy0, 0, &lo) && at(fx0, fy0, taps - 1, &hi) && hi - lo >= kMinLevelContrast;
    }
    for (int s = 0; s < np && contrast; s++) {
      const double alpha = (1.0 + s) / (np + 1);
      double x0, y0;
      side.PointAt(alpha, &x0, &y0);
      const float *pr = profiles[count];
      if (!geom::SampleLine(im, static_cast<float>(x0), static_cast<float>(y0), static_cast<float>(-r_in), step, fnx, fny,
                            taps, profiles[count])) {
        continue;
      }
      double lo = 0, hi = 0;
      for (int m = 0; m < ends; ++m) {
        lo += pr[m];
        hi += pr[taps - 1 - m];
      }
      inner[count] = lo / ends;
      outer[count] = hi / ends;
      px[count] = x0;
      py[count] = y0;
      ++count;
    }
    double bxs[kMaxProfilePoints], bys[kMaxProfilePoints], ws[kMaxProfilePoints];
    int used = 0;
    if (count >= 3) {
      double tmp[kMaxProfilePoints];
      std::copy(outer, outer + count, tmp);
      const double white = geom::MedianInPlace(tmp, count);
      std::copy(inner, inner + count, tmp);
      const double black = geom::MedianInPlace(tmp, count);
      if (white - black >= kMinLevelContrast) {
        const double mid = 0.5 * (white + black), margin = 0.25 * (white - black);
        for (int i = 0; i < count; ++i) {
          if (outer[i] < mid + margin || inner[i] > mid - margin) continue;
          const float *pr = profiles[i];
          int below = 0, below20 = 0, below80 = 0;
          for (int m = 0; m < taps; ++m) {
            below += pr[m] < mid;
            below20 += pr[m] < mid - 0.3 * (white - black);
            below80 += pr[m] < mid + 0.3 * (white - black);
          }
          widths[nwidths++] = step * (below80 - below20);
          if (below < 1 || below >= taps) continue;
          double frac = 0.5;
          if (pr[below] > pr[below - 1]) {
            frac = std::min(1.0, std::max(0.0, (mid - pr[below - 1]) / (pr[below] - pr[below - 1])));
          }
          const double n0 = -r_in + step * (below - 1 + frac);
          bxs[used] = px[i] + n0 * nx - xm;
          bys[used] = py[i] + n0 * ny - ym;
          ws[used] = 1.0;
          ++used;
        }
      }
    }
    if (used < 3) {
      side.KeepLine(lines[edge]);
      continue;
    }
    any = true;
    double mx = 0, my = 0, normal_theta = 0;
    FitSide(bxs, bys, ws, used, 0.5 * (r_in + r_out), &mx, &my, &normal_theta);
    side.FittedLine(mx, my, normal_theta, lines[edge]);
  }
  if (!any) return false;
  if (ramp != nullptr && nwidths > 0) {
    *ramp = geom::MedianInPlace(widths, nwidths);
  }
  IntersectLines(lines, quad);
  return true;
}

// Heckbert's projective map of the unit square onto a quad, whose corners 0..3 are the square's (0,0), (1,0), (1,1)
// and (0,1).
struct SquareMap {
  double a, b, c, d, e, f, g, h;

  explicit SquareMap(const Quad *q) {
    const double dx1 = q->p[1][0] - q->p[2][0], dx2 = q->p[3][0] - q->p[2][0];
    const double dy1 = q->p[1][1] - q->p[2][1], dy2 = q->p[3][1] - q->p[2][1];
    const double sx = q->p[0][0] - q->p[1][0] + q->p[2][0] - q->p[3][0];
    const double sy = q->p[0][1] - q->p[1][1] + q->p[2][1] - q->p[3][1];
    const double den = dx1 * dy2 - dx2 * dy1;
    g = den != 0 ? (sx * dy2 - dx2 * sy) / den : 0;
    h = den != 0 ? (dx1 * sy - sx * dy1) / den : 0;
    a = q->p[1][0] - q->p[0][0] + g * q->p[1][0];
    b = q->p[3][0] - q->p[0][0] + h * q->p[3][0];
    c = q->p[0][0];
    d = q->p[1][1] - q->p[0][1] + g * q->p[1][1];
    e = q->p[3][1] - q->p[0][1] + h * q->p[3][1];
    f = q->p[0][1];
  }

  void Apply(double u, double v, double *x, double *y) const {
    const double w = 1.0 / (g * u + h * v + 1);
    *x = (a * u + b * v + c) * w;
    *y = (d * u + e * v + f) * w;
  }
};

// Centre of mass of the strongest positive gradient lobe of prof[from..to] (falling: the strongest
// negative one); -1 if there is none.
double LobeCentroid(const float *prof, int from, int to, bool falling) {
  float p[64], g[64], best = 0;
  int bj = -1;
  const int taps = to - from + 3;
  const float sign = falling ? -1.0f : 1.0f;
  for (int j = 0; j < taps; ++j) p[j] = sign * prof[from - 1 + j];
  geom::GradientPeak(p, taps, g, &best, &bj);
  if (bj < 0) return -1;
  int jl = bj, jr = bj;
  while (jl > 1 && g[jl - 1] > kLobeCut * best) jl--;
  while (jr < taps - 2 && g[jr + 1] > kLobeCut * best) jr++;
  double sg = 0, sj = 0;
  for (int j = jl; j <= jr; ++j) {
    sg += g[j];
    sj += static_cast<double>(g[j]) * j;
  }
  return from - 1 + sj / sg;
}

// n evenly spaced samples from (x0, y0) to (x1, y1), and their spacing in pixels; false outside the image.
bool SampleSegment(const Image *im, double x0, double y0, double x1, double y1, int n, float *prof, double *step) {
  const double length = std::hypot(x1 - x0, y1 - y0);
  *step = length / (n - 1);
  return length > 0 && geom::SampleLine(im, static_cast<float>(x0), static_cast<float>(y0), 0.0f, static_cast<float>(*step),
                                        static_cast<float>((x1 - x0) / length), static_cast<float>((y1 - y0) / length), n, prof);
}

// The distance in pixels by which the edges between the payload's black and white cells have moved into the
// black: positive when black regions are smaller than their cells, about 0 when only the border is irregular.
// Fits shift = delta * polarity + scale * (line - middle), as the fitted outline may be smaller than the tag.
// Returns false with too few edges of either polarity.
bool PayloadShrink(const Quad *q, int width_cells, const Image *im, double mid, double *shrink) {
  constexpr int kN = 17;
  const SquareMap map(q);
  const double cells = width_cells;
  // The payload's cell centres, their positions and their samples, shared by both directions.
  constexpr int kMaxCells = 16;
  if (width_cells > kMaxCells) return false;
  double xs[kMaxCells][kMaxCells], ys[kMaxCells][kMaxCells];
  bool inside[kMaxCells][kMaxCells], light[kMaxCells][kMaxCells];
  for (int r = 1; r < width_cells - 1; ++r) {
    for (int c = 1; c < width_cells - 1; ++c) map.Apply((c + 0.5) / cells, (r + 0.5) / cells, &xs[r][c], &ys[r][c]);
    for (int c = 1; c < width_cells - 1; ++c) {
      double sample = 0;
      inside[r][c] = geom::SampleEdge<float>(im, xs[r][c], ys[r][c], &sample);
      light[r][c] = inside[r][c] && sample >= mid;
    }
  }
  double spp = 0, spk = 0, skk = 0, sps = 0, sks = 0;
  int rising = 0, falling = 0;
  for (int axis = 0; axis < 2; ++axis) {
    for (int row = 1; row < width_cells - 1; ++row) {
      for (int col = 2; col < width_cells - 1; ++col) {
        // The cells before and after the line `col` across this axis.
        const int r0 = axis == 0 ? row : col - 1, c0 = axis == 0 ? col - 1 : row;
        const int r1 = axis == 0 ? row : col, c1 = axis == 0 ? col : row;
        const bool white = light[r0][c0];
        if (inside[r0][c0] && inside[r1][c1] && light[r1][c1] != white) {
          const double x0 = xs[r0][c0], y0 = ys[r0][c0];
          float prof[kN];
          double step;
          const bool sampled = SampleSegment(im, x0, y0, xs[r1][c1], ys[r1][c1], kN, prof, &step);
          const double j = sampled ? LobeCentroid(prof, 1, kN - 2, white) : -1;
          if (j >= 0) {
            const double along = col / cells, across = (row + 0.5) / cells;
            double line_x, line_y;
            map.Apply(axis == 0 ? along : across, axis == 0 ? across : along, &line_x, &line_y);
            const double shift = j * step - std::hypot(line_x - x0, line_y - y0);
            const double polarity = white ? 1 : -1, line = col - 0.5 * cells;
            spp += 1;
            spk += polarity * line;
            skk += line * line;
            sps += polarity * shift;
            sks += line * shift;
            ++(white ? falling : rising);
          }
        }
      }
    }
  }
  const double det = spp * skk - spk * spk;
  if (rising < 3 || falling < 3 || det <= 1e-9) return false;
  *shrink = (sps * skk - sks * spk) / det;
  return true;
}

// Clipped exposure shrinks every black region by about the same distance delta, so a border that
// should be one cell wide measures cell - 2 delta while the fitted outline is itself 2 delta small.
// Measures the border's width across white payload cells and returns delta in pixels (0 when the
// levels are not clipped, too few cells can be measured, or the sides disagree).
double ClipBias(const Quad *q, int width_cells, const Image *im) {
  const double cells = width_cells;
  const SquareMap map(q);
  double black_v[64], white_v[64];
  int nb = 0, nw = 0;
  auto at = [&](double u, double v, double *out) {
    double x, y;
    map.Apply(u, v, &x, &y);
    return geom::SampleEdge<float>(im, x, y, out);
  };
  for (int i = 0; i < width_cells && nb < 62; ++i) {  // border cells along the top and bottom
    double v;
    if (at((i + 0.5) / cells, 0.5 / cells, &v)) black_v[nb++] = v;
    if (at((i + 0.5) / cells, (cells - 0.5) / cells, &v)) black_v[nb++] = v;
  }
  for (int i = 0; i < width_cells && nw < 62; ++i) {  // the quiet ring half a cell outside
    double v;
    if (at((i + 0.5) / cells, -0.5 / cells, &v)) white_v[nw++] = v;
    if (at((i + 0.5) / cells, (cells + 0.5) / cells, &v)) white_v[nw++] = v;
  }
  if (nb < 4 || nw < 4) return 0;
  const double black = geom::MedianInPlace(black_v, nb), white = geom::MedianInPlace(white_v, nw);
  if (white < 250 && black > 4) return 0;
  const double mid = 0.5 * (black + white);

  constexpr int kN = 33;
  double sum = 0, side_sum[4] = {0, 0, 0, 0};
  int n = 0, side_n[4] = {0, 0, 0, 0};
  for (int side = 0; side < 4; ++side) {
    for (int c = 1; c < width_cells - 1; ++c) {
      const double a = (c + 0.5) / cells;
      // (u, v) at depth t (in cells) inward from side `side`, at position a along it
      auto uv = [&](double t, double *u, double *v) {
        const double tt = t / cells;
        *u = side == 0 ? a : side == 1 ? 1 - tt : side == 2 ? a : tt;
        *v = side == 0 ? tt : side == 1 ? a : side == 2 ? 1 - tt : a;
      };
      auto place = [&](double t, double *x, double *y) {
        double u, v;
        uv(t, &u, &v);
        map.Apply(u, v, x, y);
      };
      double x1, y1, sample;
      place(1.5, &x1, &y1);
      if (!geom::SampleEdge<float>(im, x1, y1, &sample) || sample < mid) continue;  // a dark payload cell
      double x0, y0, step;
      place(-0.5, &x0, &y0);
      float prof[kN];
      if (!SampleSegment(im, x0, y0, x1, y1, kN, prof, &step)) continue;
      const double jo = LobeCentroid(prof, 1, kN / 2 - 1, true);
      const double ji = LobeCentroid(prof, kN / 2 + 1, kN - 2, false);
      if (jo < 0 || ji < 0) continue;
      const double border_px = (ji - jo) * step;
      double ax, ay, bx, by;
      place(0.0, &ax, &ay);
      place(1.0, &bx, &by);
      const double cell_px = std::hypot(bx - ax, by - ay);
      const double d = (cell_px - border_px) / (2.0 * (1.0 - 1.0 / cells));
      sum += d;
      side_sum[side] += d;
      ++n;
      ++side_n[side];
    }
  }
  if (n < 4) return 0;
  const double delta = sum / n;
  for (int side = 0; side < 4; ++side) {
    if (side_n[side] > 0 && std::fabs(side_sum[side] / side_n[side] - delta) > 0.05 + 0.25 * std::fabs(delta)) {
      return 0;  // the sides disagree: the border is not one cell wide
    }
  }
  if (std::fabs(delta) <= 0.02 || std::fabs(delta) >= 1.5) return 0;
  // Clipping moves the payload's edges as well; a border that is not one cell wide leaves them in place.
  double shrink = 0;
  if (!PayloadShrink(q, width_cells, im, mid, &shrink) || shrink / delta < kMinShrinkRatio) return 0;
  return delta;
}

// Moves every side of the quad outward by d pixels and re-intersects them.
void GrowQuad(Quad *q, double d) {
  double cx = 0, cy = 0, px[4], py[4], dx[4], dy[4];
  for (int k = 0; k < 4; ++k) {
    cx += 0.25 * q->p[k][0];
    cy += 0.25 * q->p[k][1];
  }
  for (int k = 0; k < 4; ++k) {
    const double ax = q->p[k][0], ay = q->p[k][1];
    const double ex = q->p[(k + 1) & 3][0] - ax, ey = q->p[(k + 1) & 3][1] - ay;
    const double len = std::hypot(ex, ey);
    double nx = ey / len, ny = -ex / len;
    if ((ax - cx) * nx + (ay - cy) * ny < 0) {
      nx = -nx;
      ny = -ny;
    }
    px[k] = ax + nx * d;
    py[k] = ay + ny * d;
    dx[k] = ex / len;
    dy[k] = ey / len;
  }
  for (int k = 0; k < 4; ++k) {
    const int p = (k + 3) & 3;
    double x, y;
    if (!geom::IntersectDirected(px[p], py[p], dx[p], dy[p], px[k], py[k], dx[k], dy[k], &x, &y)) return;
    q->p[k][0] = static_cast<float>(x);
    q->p[k][1] = static_cast<float>(y);
  }
}

// The first pass on whole pixels: each profile runs along the pixel row or column nearest the side's normal, one per
// row or column; the edge is the centre of mass of the differences between neighbouring pixels.
// Returns false, leaving the quad as it was, for wide ramps or ones that run into the window ends (a blurred quad).
bool PixelPass(float range, double cell, const Image *im, Quad *quad) {
  double lines[4][4], width_sum = 0, rows_total = 0;
  int width_n = 0, touching = 0;
  for (int k = 0; k < 4; ++k) {
    const auto &a = quad->p[k], &b = quad->p[(k + 1) & 3];
    rows_total += std::max(std::fabs(a[0] - b[0]), std::fabs(a[1] - b[1]));
  }
  const int smooth = cell >= kSmoothCell ? 1 : 0;
  const int minimum = static_cast<int>(kMinStep) * (smooth != 0 ? 4 : 1);
#if defined(VKAPRILTAG_LOBE_SIMD)
  int16_t columns[8][40] = {};
#endif

  for (int edge = 0; edge < 4; ++edge) {
    const SideSampler side(quad, edge);
    const bool rows = std::fabs(side.nx) >= std::fabs(side.ny);
    const double n_axis = rows ? side.nx : side.ny, scale = std::fabs(n_axis);
    const int sign = n_axis > 0 ? 1 : -1;
    const double reach = range / scale;
    // t counts the rows (or columns) along the side, u the pixels across it.
    const auto &a = quad->p[side.a], &b = quad->p[side.b];
    const double ta = a[rows], tb = b[rows], ua = a[!rows], slope = (b[!rows] - ua) / (tb - ta);
    const double lo = std::min(ta, tb), hi = std::max(ta, tb), margin = std::min(1.5, 0.1 * (hi - lo));
    const int t_end = rows ? im->height : im->width, u_end = rows ? im->width : im->height;
    const ptrdiff_t dt = rows ? im->stride : 1, du = rows ? 1 : im->stride;
    const int t0 = static_cast<int>(std::ceil(std::min<double>(t_end, std::max<double>(smooth, lo + margin - 0.5))));
    const int t1 = static_cast<int>(std::floor(std::max(-1.0, std::min<double>(t_end - 1 - smooth, hi - margin - 0.5))));
    const int step = 1 + std::max(0, t1 - t0) / kMaxPixelProfiles;
    double bxs[kMaxPixelProfiles], bys[kMaxPixelProfiles], ws[kMaxPixelProfiles];
    int used = 0;
    // The profile at t: difference j of its n lies on the pixel boundary first + j. False if it leaves the image.
    auto window = [&](int t, int *first, int *n) {
      const double ue = ua + (t + 0.5 - ta) * slope;
      if (!(ue - reach > 0 && ue + reach < u_end)) return false;
      *first = static_cast<int>(std::ceil(ue - reach));
      *n = static_cast<int>(std::floor(ue + reach)) - *first + 1;
      return *n >= 2 && *n <= kMaxDifferences;
    };
    // Adds the edge found at t; false once too many run into the window ends.
    auto add = [&](int t, int first, int n, const lobe::Lobe &l) {
      if (l.first == 0 || l.last == n - 1) ++touching;
      if (touching > kPixelTruncated * rows_total) return false;
      width_sum += (l.last - l.first + 1) * scale;
      ++width_n;
      const double tc = t + 0.5, pos = first + static_cast<double>(l.moment) / l.sum;
      bxs[used] = (rows ? pos : tc) - side.xm;
      bys[used] = (rows ? tc : pos) - side.ym;
      ws[used] = l.best;
      ++used;
      return true;
    };
    // Profiles along rows start a cache line each, and columns share one per 64: the hardware foresees neither.
    const int across = static_cast<int>(2 * reach) + 1;
    auto prefetch = [&](int t) {
      const ptrdiff_t u = static_cast<ptrdiff_t>(ua + (t + 0.5 - ta) * slope - reach);
      if (rows) {
        geom::Prefetch(im->data, t * dt + u);
        geom::Prefetch(im->data, t * dt + u + across);
      } else {
        for (int k = 0; k <= across; ++k) geom::Prefetch(im->data, (u + k) * du + t);
      }
    };
    const int lead = rows ? kPrefetchProfiles * step : 64;
    if (rows) {
      for (int t = t0; t <= std::min(t1, t0 + lead - step); t += step) prefetch(t);
    } else if (t0 <= t1) {
      prefetch(t0);
    }
    for (int t = t0; t <= t1;) {
      if (rows) {
        if (t + lead <= t1) prefetch(t + lead);
      } else if (((t - t0) & 63) == 0) {
        prefetch(std::min(t + lead, t1));
      }
#if defined(VKAPRILTAG_LOBE_SIMD)
      if (!rows && step == 1 && t + 7 <= t1) {
        int firsts[8], ns[8], lo_u = INT32_MAX, hi_u = 0, n_max = 0;
        for (int k = 0; k < 8; ++k) {
          if (!window(t + k, &firsts[k], &ns[k])) {
            ns[k] = 0;
            continue;
          }
          lo_u = std::min(lo_u, firsts[k] - 1);
          hi_u = std::max(hi_u, firsts[k] - 1 + ns[k]);
          n_max = std::max(n_max, ns[k]);
        }
        if (n_max == 0) {
          t += 8;
          continue;
        }
        if (n_max <= lobe::kMaxSimdDifferences && hi_u - lo_u < lobe::kMaxColumnRows) {
          lobe::ColumnValues(im->data + lo_u * du + t, im->stride, hi_u - lo_u + 1, smooth != 0, columns);
          for (int k = 0; k < 8; ++k) {
            if (ns[k] == 0) continue;
            const int16_t *v = columns[k] + (firsts[k] - 1 - lo_u);
            lobe::Lobe found;
            if (lobe::Find(lobe::Load(v), lobe::Load(v + 8), ns[k], sign, minimum, &found) &&
                !add(t + k, firsts[k], ns[k], found)) {
              return false;
            }
          }
          t += 8;
          continue;
        }
      }
#endif
      const int at = t;
      t += step;
      int first, n;
      if (!window(at, &first, &n)) continue;
      const uint8_t *p = im->data + at * dt + (first - 1) * du;
      lobe::Lobe found;
      bool ok;
#if defined(VKAPRILTAG_LOBE_SIMD)
      if (rows && n <= lobe::kMaxSimdDifferences && first + 15 <= u_end) {
        lobe::V16 a16, b16;
        lobe::RowValues(p, im->stride, smooth != 0, &a16, &b16);
        ok = lobe::Find(a16, b16, n, sign, minimum, &found);
      } else
#endif
      if (smooth != 0) {
        ok = lobe::FindScalar([&](int j) { const uint8_t *q = p + j * du; return 2 * q[0] + q[-dt] + q[dt]; }, n, sign, minimum, &found);
      } else {
        ok = lobe::FindScalar([&](int j) { return static_cast<int>(p[j * du]); }, n, sign, minimum, &found);
      }
      if (ok && !add(at, first, n, found)) return false;
    }
    if (used < 3) {
      side.KeepLine(lines[edge]);
      continue;
    }
    double mx = 0, my = 0, normal_theta = 0;
    FitSide(bxs, bys, ws, used, range, &mx, &my, &normal_theta);
    side.FittedLine(mx, my, normal_theta, lines[edge]);
  }
  if (width_n == 0 || touching > kPixelTruncated * width_n || width_sum > kCrossingCells * cell * width_n) return false;
  IntersectLines(lines, quad);
  return true;
}

// Moves the sides out where the clipped exposure of the tag shrank it.
void CorrectClipBias(int width_at_border, const Image *im, Quad *quad) {
  if ((ProfileFeatures() & kClipBias) == 0) return;
  const double delta = ClipBias(quad, width_at_border, im);
  if (delta != 0) GrowQuad(quad, delta);
}

void RefineEdgesProfile(int quad_decimate, int width_at_border, const Image *im, Quad *quad, const GpuRefined *gpu) {
  float reach = static_cast<float>(quad_decimate + 1);
  double edge_width = 0;
  // The cell size in pixels, from the first family's border width; 0 when there is none.
  double cell = 0;
  if (width_at_border > 0) cell = geom::MeanSide(quad->p) / width_at_border;
  double truncated = 0;
  if (gpu != nullptr) {
    if (gpu->ok != 0) {
      std::copy(&gpu->p[0][0], &gpu->p[0][0] + 8, &quad->p[0][0]);
      if (gpu->delta != 0) GrowQuad(quad, gpu->delta);
      return;
    }
  } else if ((ProfileFeatures() & kWholePixels) != 0 && cell > 0) {
    const float window = std::max(reach, static_cast<float>(std::min(kPixelReach, 0.45 * cell)));
    if (PixelPass(window, cell, im, quad)) {
      CorrectClipBias(width_at_border, im, quad);
      return;
    }
  }
  if (!ProfilePass(reach, cell, im, quad, &edge_width, &truncated)) {
    RefineEdgesT<double>(quad_decimate, im, quad);
    return;
  }
  if (g_stop) {
    g_stop = false;
    return;
  }
  if (cell <= 0) return;

  // Lobes running into the window ends mean a blurred quad: place its edges by the halfway crossing.
  bool widened = false;
  if ((ProfileFeatures() & kWidenBlur) != 0 && truncated > kTruncatedFraction) {
    Quad before = *quad;
    double ramp = 0;
    if (LevelPass(cell, im, quad, &ramp) && ramp >= kMinBlurRamp) {
      widened = true;
    } else {
      *quad = before;
    }
  }

  // Narrow the window to the measured edge width (never above half a cell, so the next payload edge
  // stays out) and refit around the refined sides, while that still shrinks it.
  for (int pass = 0; pass < 3 && !widened && (ProfileFeatures() & kCoarseToFine) != 0; ++pass) {
    double next = std::max(1.5, 1.25 * edge_width);
    if (cell >= 3.0) next = std::min(next, 0.45 * cell);
    if (next >= 0.9 * reach) break;
    reach = static_cast<float>(next);
    Quad before = *quad;
    if (!ProfilePass(reach, cell, im, quad, &edge_width)) {
      *quad = before;
      break;
    }
  }
  CorrectClipBias(width_at_border, im, quad);
}

}  // namespace

namespace testing {

void IntersectLines(const double lines[4][4], Quad *quad) { apriltag_vulkan::IntersectLines(lines, quad); }
void FitSide(double *bxs, double *bys, double *ws, int used, double range, double *mx, double *my,
             double *normal_theta) {
  apriltag_vulkan::FitSide(bxs, bys, ws, used, range, mx, my, normal_theta);
}

}  // namespace testing

RefineEdgesMethod ResolveRefineEdgesMethod(RefineEdgesMethod configured) {
  switch (Options::FromEnvironment().Choice("APRILTAG_VK_REFINE", {"exact", "profile"})) {
    case 0: return RefineEdgesMethod::kExact;
    case 1: return RefineEdgesMethod::kProfile;
    default: return configured;
  }
}

bool GpuRefinementMatches() {
  return (ProfileFeatures() & (kDropOutliers | kClipBias | kWholePixels)) == (kDropOutliers | kClipBias | kWholePixels);
}

void RefineEdges(RefineEdgesMethod method, int decimation, int width_at_border, const Image *im, Quad *quad,
                 const GpuRefined *gpu) {
  switch (method) {
    case RefineEdgesMethod::kExact:
      RefineEdgesT<double>(decimation, im, quad);
      return;
    case RefineEdgesMethod::kProfile:
      RefineEdgesProfile(decimation, width_at_border, im, quad, gpu);
      return;
  }
}

}  // namespace apriltag_vulkan
