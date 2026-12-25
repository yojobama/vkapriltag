#include "vkapriltag/gpu/QuadDecode.h"

#include "vkapriltag/common/Options.h"

#include "vkapriltag/common/Profiler.h"

#include "Geometry.h"
#include "vkapriltag/gpu/QuadFitF32.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <span>

namespace vkat {
namespace {

// Largest bounding-box side, in full-resolution pixels, of a blob handed on for the small-tag rescue.
constexpr double kMaxRescueBox = 40.0;
// Rescue boxes at most this far apart, in full-resolution pixels, are merged.
constexpr double kRescueMergeGap = 8.0;
// Mean edge gradient a small blob needs to be refitted.
constexpr double kMinRescueGradient = 60.0;
// With the rescue on, blobs of fewer points than this and a mean gradient below the second value are dropped.
constexpr size_t kRescueFlatPoints = 64;
constexpr double kRescueFlatGradient = 25.0;
constexpr size_t kMaxRescueBoxes = 64;
// Most full-resolution refits per frame, taken from the candidates whose side is nearest the second value.
constexpr size_t kMaxRescueRefits = 8;
constexpr double kRescueIdealSide = 14.0;

// Per-blob quad fit result (combinatorial search or DP seeding).
struct FitQuadResult {
  bool Valid = false;
  // Set whenever DP was tried (FitMethod == kDp and >= 4 points); DpUsed only if it
  // produced the accepted result. For QuadDecode::GetLastDpStats().
  bool DpAttempted = false;
  bool DpUsed = false;
  uint32_t Indices[4] = {};
  // The sides' origin is the blob's first point.
  int32_t x0 = 0, y0 = 0;
  quadf32::Sides F32Sides;
};

// Finds the index of the largest value over [Begin, End), the lowest on ties, and folds it into (Best, BestIdx), ties
// again going to the lower index: a vectorisable maximum pass, then a search for its first position.
// Begin: first index.
// End: index after the last; an empty range changes nothing.
// Value: gives the value of an index; not below -1.
// Best: largest value so far, updated.
// BestIdx: its index, updated.
template <typename T, typename F>
inline void ArgMax(size_t Begin, size_t End, F Value, T &Best, size_t &BestIdx) {
  if (Begin >= End) return;
  T Top = T(-1);
  for (size_t i = Begin; i < End; ++i) {
    const T v = Value(i);
    Top = v > Top ? v : Top;
  }
  if (Top < Best || (Top == Best && Begin > BestIdx)) return;
  size_t i = Begin;
  while (Value(i) != Top) ++i;
  Best = Top;
  BestIdx = i;
}

// Unpacks a blob's points into the slot's arrays unless they hold it.
// BlobPoints: all the frame's points.
// Begin: the blob's first point.
// End: the point after its last.
// FitScratch: the slot's buffers.
void LoadBlob(std::span<const RawLineFitPoint> BlobPoints, size_t Begin, size_t End, QuadFitScratch &FitScratch) {
  const size_t n = End - Begin;
  if (FitScratch.UnpackedBegin == Begin && FitScratch.UnpackedN == n) return;
  FitScratch.px.resize(n + 8);
  FitScratch.py.resize(n + 8);
  FitScratch.pw.resize(n + 8);
  quadf32::Unpack(BlobPoints.data() + Begin, n, FitScratch.px.data(), FitScratch.py.data(), FitScratch.pw.data());
  FitScratch.UnpackedBegin = Begin;
  FitScratch.UnpackedN = n;
}

// A blob's points unpacked into separate arrays.
struct UnpackedPoints {
  const int32_t *x, *y, *w;
};

// Seeds 4 corner indices: two mutually far points (2-pass approximation), then the point of largest perpendicular
// deviation on each arc. Returns false if the blob does not look like a clean quad. Coordinates are below 2^14, so
// squared distances and cross products fit in int32.
// Pts: the blob's points.
// n: their number.
// OutIndices: receives the corners in circular order.
bool FindDpCornerIndices(const UnpackedPoints &Pts, size_t n, uint32_t OutIndices[4]) {
  if (n < 8) return false;

  auto SqDist = [&Pts](size_t a, size_t b) {
    const int32_t dx = Pts.x[a] - Pts.x[b], dy = Pts.y[a] - Pts.y[b];
    return dx * dx + dy * dy;
  };

  int32_t BestD = -1;
  size_t a_idx = 0;
  ArgMax(1, n, [&](size_t i) { return SqDist(0, i); }, BestD, a_idx);
  BestD = -1;
  size_t b_idx = 0;
  ArgMax(0, n, [&](size_t i) { return SqDist(a_idx, i); }, BestD, b_idx);
  if (a_idx == b_idx) return false;
  const double DiameterSq = static_cast<double>(SqDist(a_idx, b_idx));
  if (DiameterSq < 1e-6) return false;

  const size_t lo = std::min(a_idx, b_idx), hi = std::max(a_idx, b_idx);

  const int32_t ax = Pts.x[a_idx], ay = Pts.y[a_idx];
  const int32_t Abx = Pts.x[b_idx] - ax, Aby = Pts.y[b_idx] - ay;
  auto Perp = [&](size_t i) {
    const int32_t Cross = Abx * (Pts.y[i] - ay) - Aby * (Pts.x[i] - ax);
    return Cross < 0 ? -Cross : Cross;
  };

  size_t c1_idx = n, c2_idx = n;  // n is not a valid index; doubles as "not found"
  int32_t BestPerp1 = -1, BestPerp2 = -1;
  ArgMax(lo + 1, hi, Perp, BestPerp1, c1_idx);
  ArgMax(0, lo, Perp, BestPerp2, c2_idx);
  ArgMax(hi + 1, n, Perp, BestPerp2, c2_idx);
  if (c1_idx == n || c2_idx == n) return false;

  // Reject degenerate shapes: both corners must deviate from the diameter line (threshold is
  // scaled by DiameterSq^2).
  const double MinPerp = 0.0001 * DiameterSq * DiameterSq;
  const double p1 = static_cast<double>(BestPerp1), p2 = static_cast<double>(BestPerp2);
  if (p1 * p1 < MinPerp || p2 * p2 < MinPerp) return false;

  // Circular order: lo -> c1 -> hi -> c2. c1 lies between lo and hi, c2 outside [lo, hi].
  OutIndices[0] = static_cast<uint32_t>(lo);
  OutIndices[1] = static_cast<uint32_t>(c1_idx);
  OutIndices[2] = static_cast<uint32_t>(hi);
  OutIndices[3] = static_cast<uint32_t>(c2_idx);
  return true;
}

// Fits one blob: DP seeding on the four arcs when configured, falling back to the peaks search.
// Config: FitMethod, MaxLineFitMse and CosCriticalRad.
// BlobPoints: all the frame's points.
// Begin: the blob's first point.
// End: the point after its last.
// FitScratch: the slot's buffers.
FitQuadResult FitQuadForBlob(const DetectorConfig &Config, std::span<const RawLineFitPoint> BlobPoints, size_t Begin,
                             size_t End, QuadFitScratch &FitScratch) {
  FitQuadResult Result;
  const size_t n = End - Begin;
  // A point's W is at most 1023 and the sums are 32-bit, which limits the points; a tag border has far fewer.
  if (n < 4 || n > INT32_MAX / 1023) return Result;
  LoadBlob(BlobPoints, Begin, End, FitScratch);
  const quadf32::Points Pts{FitScratch.px.data(), FitScratch.py.data(), FitScratch.pw.data()};
  Result.x0 = Pts.x[0];
  Result.y0 = Pts.y[0];
  if (Config.FitMethod == DetectorConfig::QuadFitMethod::kDp) {
    Result.DpAttempted = true;
    uint32_t Idx[4];
    const UnpackedPoints Unpacked{Pts.x, Pts.y, Pts.w};
    if (FindDpCornerIndices(Unpacked, n, Idx) && quadf32::FitArcs(Pts, n, Idx, Config.MaxLineFitMse, &Result.F32Sides)) {
      Result.Valid = Result.DpUsed = true;
      for (int k = 0; k < 4; ++k) Result.Indices[k] = Idx[k];
      return Result;
    }
  }
  Result.Valid = quadf32::FitPeaks(Config, Pts, n, FitScratch.f32, Result.Indices, &Result.F32Sides);
  return Result;
}

// Smallest long side of the bounding box, in half-pixel units, of a blob worth a hull fit.
constexpr int32_t kMinHullExtent = 40;

// Returns whether a blob has enough points and a large and square enough bounding box for a hull fit.
// Config: the decimation.
// n: the blob's point count.
// FitScratch: the slot's buffers, which hold the blob's points.
bool WorthHullFit(const DetectorConfig &Config, size_t n, const QuadFitScratch &FitScratch) {
  if (n < 600 / Config.Decimation || n > INT32_MAX / 1023) return false;
  int32_t b[4];
  quadf32::BoundsAndKeys({FitScratch.px.data(), FitScratch.py.data(), FitScratch.pw.data()}, n, b, nullptr);
  const int32_t LongSide = std::max(b[1] - b[0], b[3] - b[2]), ShortSide = std::min(b[1] - b[0], b[3] - b[2]);
  return LongSide >= kMinHullExtent && ShortSide * 5 >= LongSide * 3;
}

// The hull fit of one blob: the four edges found first, then each side fitted on its own.
struct HullJob {
  size_t Span = 0;
  bool HasEdges = false;
  quadf32::HullEdge Edge[4];
  bool SideOk[4] = {};
  FitQuadResult Fit;
};

// Finds the four long edges of the convex hull of a blob that passes WorthHullFit, which skip a corner that an occluder
// has covered. Returns false when the hull has no four edges like a tag's.
// Config: tag width and decimation.
// BlobPoints: all the frame's points.
// Begin: the blob's first point.
// End: the point after its last.
// FitScratch: the slot's buffers.
// Edges: receives the four edges.
bool FindHullEdges(const DetectorConfig &Config, std::span<const RawLineFitPoint> BlobPoints, size_t Begin, size_t End,
                   QuadFitScratch &FitScratch, quadf32::HullEdge Edges[4]) {
  const size_t n = End - Begin;
  auto &Pts = FitScratch.HullPoints;
  auto &Hull = FitScratch.Hull;
  auto &g = FitScratch.Geom;
  LoadBlob(BlobPoints, Begin, End, FitScratch);
  const quadf32::Points up{FitScratch.px.data(), FitScratch.py.data(), FitScratch.pw.data()};
  int32_t PointBounds[4];
  quadf32::BoundsAndKeys(up, n, PointBounds, nullptr);
  // Only the lowest and highest point of each column can be a hull vertex.
  quadf32::ColumnCandidates(up, n, PointBounds[0], PointBounds[1], g, Pts);
  if (Pts.size() < 8) {
    // Too few candidates to tell: the sorted unique points.
    auto &Keys = FitScratch.HullKeys;
    Keys.resize(n);
    for (size_t i = 0; i < n; ++i) Keys[i] = static_cast<uint32_t>(up.x[i]) << 14 | static_cast<uint32_t>(up.y[i]);
    std::sort(Keys.begin(), Keys.end());
    Keys.erase(std::unique(Keys.begin(), Keys.end()), Keys.end());
    Pts.clear();
    for (const uint32_t Key : Keys) Pts.emplace_back(static_cast<int32_t>(Key >> 14), static_cast<int32_t>(Key & 0x3FFF));
    if (Pts.size() < 8) return false;
  }

  // Andrew's monotone chain.
  auto Cross = [](const std::pair<int32_t, int32_t> &o, const std::pair<int32_t, int32_t> &a,
                  const std::pair<int32_t, int32_t> &b) {
    return static_cast<int64_t>(a.first - o.first) * (b.second - o.second) -
           static_cast<int64_t>(a.second - o.second) * (b.first - o.first);
  };
  if (Hull.size() < 2 * Pts.size()) Hull.resize(2 * Pts.size());
  const size_t m = geom::MonotoneChain(Pts.data(), Pts.size(), Hull.data(), Cross);
  if (m < 4) return false;

  // Simplify to a few vertices, anchored at the vertex farthest from the first.
  g.hx.resize(m + 1);
  g.hy.resize(m + 1);
  for (size_t i = 0; i < m; ++i) g.hx[i] = Hull[i].first, g.hy[i] = Hull[i].second;
  g.hx[m] = g.hx[0];
  g.hy[m] = g.hy[0];
  const size_t Far = quadf32::FarVertex(g.hx.data(), g.hy.data(), m);
  const double FarD = std::hypot(static_cast<double>(g.hx[Far] - g.hx[0]), static_cast<double>(g.hy[Far] - g.hy[0]));
  const double MinSideX2 = std::max(3.0, Config.TagWidth / static_cast<double>(Config.Decimation));
  if (FarD < MinSideX2) return false;
  g.Keep.assign(m, 0);
  g.Keep[0] = 1;
  g.Keep[Far] = 1;
  constexpr double kEps = 2.4;  // 1.2 pixels, in the points' half-pixel units
  quadf32::SimplifyHull(g.hx.data(), g.hy.data(), 0, Far, kEps, g.Keep.data());
  quadf32::SimplifyHull(g.hx.data(), g.hy.data(), Far, m, kEps, g.Keep.data());
  std::array<std::pair<double, double>, 16> v;
  size_t k = 0;
  for (size_t i = 0; i < m; ++i) {
    if (!g.Keep[i]) continue;
    if (k == 10) return false;
    v[k++] = {static_cast<double>(g.hx[i]), static_cast<double>(g.hy[i])};
  }
  if (k < 4) return false;

  std::array<double, 16> Len, ux, uy;
  double Perimeter = 0;
  for (size_t i = 0; i < k; ++i) {
    const auto &a = v[i], &b = v[(i + 1) % k];
    Len[i] = std::hypot(b.first - a.first, b.second - a.second);
    ux[i] = Len[i] > 0 ? (b.first - a.first) / Len[i] : 0;
    uy[i] = Len[i] > 0 ? (b.second - a.second) / Len[i] : 0;
    Perimeter += Len[i];
  }

  // The four edges, in order, of greatest total length whose neighbours are near-perpendicular and
  // whose intersections lie close to the edges' ends.
  size_t Best[4] = {};
  const double BestLen = quadf32::ChooseEdges(v.data(), k, Len.data(), ux.data(), uy.data(), Best);
  if (BestLen < 0.6 * Perimeter) return false;

  for (int s = 0; s < 4; ++s) {
    const size_t e = Best[s];
    Edges[s] = {static_cast<int32_t>(v[e].first), static_cast<int32_t>(v[e].second), ux[e], uy[e], Len[e], std::max(10.0, 0.25 * Len[e])};
  }
  return true;
}

// Fits one side of a hull job on the blob's points near its edge. Returns false when too few points are near it or the
// line's error is above MaxLineFitMse.
// Config: MaxLineFitMse.
// BlobPoints: all the frame's points.
// Begin: the blob's first point.
// End: the point after its last.
// FitScratch: the slot's buffers.
// Job: the job, whose side moments are written.
// s: the side, 0 to 3.
bool FitJobSide(const DetectorConfig &Config, std::span<const RawLineFitPoint> BlobPoints, size_t Begin, size_t End,
                QuadFitScratch &FitScratch, HullJob &Job, int s) {
  constexpr double kBand = 3.0;  // 1.5 pixels
  LoadBlob(BlobPoints, Begin, End, FitScratch);
  const quadf32::Points up{FitScratch.px.data(), FitScratch.py.data(), FitScratch.pw.data()};
  quadf32::Centred &Side = Job.Fit.F32Sides.Side[s];
  return quadf32::FitHullSide(up, End - Begin, Job.Fit.x0, Job.Fit.y0, Job.Edge[s], kBand, FitScratch.f32.Hull, &Side) &&
         quadf32::FitLine(Side).Mse <= Config.MaxLineFitMse;
}

// Returns the fit method: the quadfit setting (dp or peaks) overrides the configured one.
// Env: the settings.
// Configured: the configuration's FitMethod.
DetectorConfig::QuadFitMethod ResolveQuadFitMethod(const Options &Env,
                                                   DetectorConfig::QuadFitMethod Configured) {
  switch (Env.Choice("quadfit", {"dp", "peaks"})) {
    case 0: return DetectorConfig::QuadFitMethod::kDp;
    case 1: return DetectorConfig::QuadFitMethod::kPeaks;
    default: return Configured;
  }
}

// Refits a blob's lines from the side moments, intersects adjacent lines to get corners and applies the geometric
// checks. Returns false if the quad is rejected.
// Config: tag width, decimation and CosCriticalRad.
// Quad: the sides of the blob's fit.
// pOut: receives the corners in full-resolution pixels; unchanged on false.
bool UpdateFitQuad(const DetectorConfig &Config, const FitQuadResult &Quad, DetectedQuad *pOut) {
  const double MinTagWidth =
      std::max(3.0, Config.TagWidth / static_cast<double>(Config.Decimation));
  double Lines[4][4];
  for (int i = 0; i < 4; ++i) {
    quadf32::LineParams(Quad.F32Sides.Side[i], Quad.x0, Quad.y0, Lines[i]);
  }

  double Corners[4][2];
  bool BadDeterminant = false;
  for (int i = 0; i < 4; ++i) {
    double Determinant;
    geom::LineCorner(Lines[i], Lines[(i + 1) & 3], &Corners[i][0], &Corners[i][1], &Determinant);
    if (std::fabs(Determinant) < 0.001) {
      BadDeterminant = true;
      break;
    }
  }
  if (BadDeterminant) return false;

  // Area check: sum of the two triangles (0,1,2) and (2,3,0).
  {
    auto TriangleArea = [&](int a, int b, int c) {
      double la = std::hypot(Corners[b][0] - Corners[a][0], Corners[b][1] - Corners[a][1]);
      double lb = std::hypot(Corners[c][0] - Corners[b][0], Corners[c][1] - Corners[b][1]);
      double lc = std::hypot(Corners[a][0] - Corners[c][0], Corners[a][1] - Corners[c][1]);
      double p = (la + lb + lc) / 2;
      double v = p * (p - la) * (p - lb) * (p - lc);
      return v > 0 ? std::sqrt(v) : 0.0;
    };
    double Area = TriangleArea(0, 1, 2) + TriangleArea(2, 3, 0);
    if (Area < 0.95 * MinTagWidth * MinTagWidth) return false;
  }

  // Reject quads that are not convex and consistently wound.
  bool Reject = false;
  for (int i = 0; i < 4 && !Reject; ++i) {
    int i0 = i, i1 = (i + 1) & 3, i2 = (i + 2) & 3;
    double dx1 = Corners[i1][0] - Corners[i0][0];
    double dy1 = Corners[i1][1] - Corners[i0][1];
    double dx2 = Corners[i2][0] - Corners[i1][0];
    double dy2 = Corners[i2][1] - Corners[i1][1];
    double CosDtheta = (dx1 * dx2 + dy1 * dy2) /
                       std::sqrt((dx1 * dx1 + dy1 * dy1) * (dx2 * dx2 + dy2 * dy2));
    if (std::fabs(CosDtheta) > Config.CosCriticalRad || dx1 * dy2 < dy1 * dx2) {
      Reject = true;
    }
  }

  if (Reject) return false;

  // From the decimated grid to full-resolution pixels: a plain scale, without a pixel-centre adjustment.
  const double Decimation = static_cast<double>(Config.Decimation);
  for (int i = 0; i < 4; ++i) {
    pOut->p[i][0] = Corners[i][0] * Decimation;
    pOut->p[i][1] = Corners[i][1] * Decimation;
  }
  return true;
}

constexpr double kSuspectFraction = 0.02;

// Most hull fits attempted in one frame.
constexpr size_t kMaxHullAttempts = 6;

// Returns whether every corner of one quad is near a corner of another.
// a: the quad whose corners are tested.
// b: the other quad.
// Tolerance: the largest distance, in pixels.
bool SameCorners(const DetectedQuad &a, const DetectedQuad &b, double Tolerance) {
  for (int i = 0; i < 4; ++i) {
    double Nearest = 1e30;
    for (int j = 0; j < 4; ++j) Nearest = std::min(Nearest, std::hypot(a.p[i][0] - b.p[j][0], a.p[i][1] - b.p[j][1]));
    if (Nearest > Tolerance) return false;
  }
  return true;
}

// Returns whether more than a fraction of the blob's points are far from every side of a quad; unpacks the blob when
// the slot does not hold it.
// BlobPoints: all the frame's points.
// Begin: the blob's first point.
// End: the point after its last.
// Quad: the quad in full-resolution pixels.
// Decimation: the downsampling factor.
// Tolerance: distance in half-pixel units of the decimated image.
// Fraction: share of the points, 0 to 1.
// FitScratch: the slot's buffers.
bool HasOutliers(std::span<const RawLineFitPoint> BlobPoints, size_t Begin, size_t End, const DetectedQuad &Quad,
                 double Decimation, double Tolerance, double Fraction, QuadFitScratch &FitScratch) {
  const size_t n = End - Begin;
  LoadBlob(BlobPoints, Begin, End, FitScratch);
  double c[4][2];
  for (int i = 0; i < 4; ++i) {
    c[i][0] = Quad.p[i][0] * 2.0 / Decimation;
    c[i][1] = Quad.p[i][1] * 2.0 / Decimation;
  }
  return quadf32::HasOutliers({FitScratch.px.data(), FitScratch.py.data(), FitScratch.pw.data()}, n, c, Tolerance, Fraction);
}

}  // namespace

std::shared_ptr<WorkerPool> MakeWorkerPool(const DetectorConfig &Config) {
  return std::make_shared<WorkerPool>(Config.CpuThreads, "cpu-worker", Config.PoolOptions());
}

QuadDecode::QuadDecode(const DetectorConfig &Config, std::shared_ptr<WorkerPool> pPool)
    : m_Config(Config),
      m_pPool(pPool ? std::move(pPool) : MakeWorkerPool(Config)),
      m_Scratch(m_pPool->GetThreads()) {
  m_Config.FitMethod = ResolveQuadFitMethod(Options::Current(), m_Config.FitMethod);
}

std::vector<DetectedQuad> QuadDecode::Decode(
    std::span<const RawLineFitPoint> LineFitPoints) const {
  VKA_PROF_SCOPE("quad.decode_all");
  for (QuadFitScratch &s : m_Scratch) s.UnpackedN = SIZE_MAX;
  std::vector<DetectedQuad> Output;

  // Group the points into contiguous per-blob spans (sorted by BlobIndex, then theta).
  struct Span {
    size_t Begin;
    size_t End;
  };
  std::vector<Span> Spans;
  {
    const size_t n = LineFitPoints.size();
    for (size_t i = 0; i < n;) {
      const uint32_t BlobIndex = LineFitPoints[i].BlobIndex();
      // The indices ascend: doubling steps to past the blob, then a binary search for its end.
      size_t Step = 16;
      while (i + Step < n && LineFitPoints[i + Step].BlobIndex() == BlobIndex) Step *= 2;
      size_t lo = i + Step / 2, hi = std::min(i + Step, n);
      if (Step == 16) lo = i;
      while (hi - lo > 1) {
        const size_t Mid = lo + (hi - lo) / 2;
        (LineFitPoints[Mid].BlobIndex() == BlobIndex ? lo : hi) = Mid;
      }
      Spans.push_back({i, hi});
      i = hi;
    }
  }

  // Fit and refit every blob independently; each entry is written by exactly one task.
  struct SpanResult {
    bool DpAttempted = false, DpUsed = false, HasQuad = false, HasHull = false, HullCandidate = false;
    DetectedQuad Quad, HullQuad;
    bool HasBox = false;
    DetectedQuad Box;
  };
  std::vector<SpanResult> PerSpan(Spans.size());
  m_pPool->ParallelFor(Spans.size(), [&](size_t s, unsigned Slot) {
    prof::Scope FitScope("quad.fit_blob");
    FitScope.SetArg(static_cast<int64_t>(Spans[s].End - Spans[s].Begin));
    SpanResult &r = PerSpan[s];
    const bool Rescue = m_Config.SmallTagRescue && m_Config.Decimation > 1;
    const size_t NPoints = Spans[s].End - Spans[s].Begin;
    int32_t Xlo = INT32_MAX, Ylo = INT32_MAX, Xhi = 0, Yhi = 0;
    double MeanW = 0.0;
    if (Rescue) {
      int64_t w_sum = 0;
      for (size_t k = Spans[s].Begin; k < Spans[s].End; ++k) {
        Xlo = std::min(Xlo, LineFitPoints[k].X2());
        Xhi = std::max(Xhi, LineFitPoints[k].X2());
        Ylo = std::min(Ylo, LineFitPoints[k].Y2());
        Yhi = std::max(Yhi, LineFitPoints[k].Y2());
        w_sum += LineFitPoints[k].W();
      }
      MeanW = static_cast<double>(w_sum) / static_cast<double>(NPoints);
      if (NPoints < kRescueFlatPoints && MeanW < kRescueFlatGradient) return;
    }
    FitQuadResult fq;
    if (!(Rescue && NPoints < m_Config.MinClusterPixels)) {
      fq = FitQuadForBlob(m_Config, LineFitPoints, Spans[s].Begin, Spans[s].End, m_Scratch[Slot]);
    }
    r.DpAttempted = fq.DpAttempted;
    r.DpUsed = fq.DpUsed;
    r.HasQuad = fq.Valid && UpdateFitQuad(m_Config, fq, &r.Quad);
    r.Quad.Gradient = static_cast<float>(MeanW);
    const double d = 0.5 * m_Config.Decimation;
    if (Rescue && !r.HasQuad && MeanW >= kMinRescueGradient && (Xhi - Xlo) * d <= kMaxRescueBox &&
        (Yhi - Ylo) * d <= kMaxRescueBox) {
      r.HasBox = true;
      r.Box.Coarse = true;
      const double xs[4] = {Xlo * d, Xhi * d, Xhi * d, Xlo * d}, ys[4] = {Ylo * d, Ylo * d, Yhi * d, Yhi * d};
      for (int k = 0; k < 4; ++k) r.Box.p[k][0] = xs[k], r.Box.p[k][1] = ys[k];
    }
    if (m_Config.HullQuad) {
      const bool Large = !r.HasQuad || std::hypot(r.Quad.p[0][0] - r.Quad.p[2][0], r.Quad.p[0][1] - r.Quad.p[2][1]) >=
                                            kMinHullExtent * m_Config.Decimation * 0.5;
      r.HullCandidate = Large && (!r.HasQuad || HasOutliers(LineFitPoints, Spans[s].Begin, Spans[s].End, r.Quad, m_Config.Decimation, 4.0,
                                                  kSuspectFraction, m_Scratch[Slot]));
      if (r.HullCandidate) {
        LoadBlob(LineFitPoints, Spans[s].Begin, Spans[s].End, m_Scratch[Slot]);
        r.HullCandidate = WorthHullFit(m_Config, NPoints, m_Scratch[Slot]);
      }
    }
  });

  // The hull fit runs on the largest candidates only, so a frame full of failing blobs stays cheap.
  if (m_Config.HullQuad) {
    std::vector<size_t> Candidates;
    for (size_t s = 0; s < Spans.size(); ++s) {
      if (PerSpan[s].HullCandidate) Candidates.push_back(s);
    }
    if (Candidates.size() > kMaxHullAttempts) {
      std::nth_element(Candidates.begin(), Candidates.begin() + static_cast<std::ptrdiff_t>(kMaxHullAttempts),
                       Candidates.end(),
                       [&](size_t a, size_t b) {
                         const size_t na = Spans[a].End - Spans[a].Begin, nb = Spans[b].End - Spans[b].Begin;
                         return na != nb ? na > nb : a < b;
                       });
      Candidates.resize(kMaxHullAttempts);
    }
    std::vector<HullJob> Jobs(Candidates.size());
    m_pPool->ParallelFor(Jobs.size(), [&](size_t c, unsigned Slot) {
      HullJob &Job = Jobs[c];
      Job.Span = Candidates[c];
      const Span &OneSpan = Spans[Job.Span];
      Job.HasEdges = FindHullEdges(m_Config, LineFitPoints, OneSpan.Begin, OneSpan.End, m_Scratch[Slot], Job.Edge);
      Job.Fit.x0 = Job.Fit.F32Sides.x0 = LineFitPoints[OneSpan.Begin].X2();
      Job.Fit.y0 = Job.Fit.F32Sides.y0 = LineFitPoints[OneSpan.Begin].Y2();
    });
    std::erase_if(Jobs, [](const HullJob &Job) { return !Job.HasEdges; });
    // Few frames have more than one or two of these, so the sides are shared out rather than the blobs.
    m_pPool->ParallelFor(4 * Jobs.size(), [&](size_t t, unsigned Slot) {
      HullJob &Job = Jobs[t / 4];
      const Span &OneSpan = Spans[Job.Span];
      Job.SideOk[t % 4] = FitJobSide(m_Config, LineFitPoints, OneSpan.Begin, OneSpan.End, m_Scratch[Slot], Job, static_cast<int>(t % 4));
    });
    for (HullJob &Job : Jobs) {
      SpanResult &r = PerSpan[Job.Span];
      Job.Fit.Valid = Job.SideOk[0] && Job.SideOk[1] && Job.SideOk[2] && Job.SideOk[3];
      r.HasHull = Job.Fit.Valid && UpdateFitQuad(m_Config, Job.Fit, &r.HullQuad);
      if (r.HasHull && r.HasQuad && SameCorners(r.Quad, r.HullQuad, 2.0)) r.HasHull = false;
    }
  }

  m_LastDpStats = DpStats{};
  for (const SpanResult &r : PerSpan) {
    if (r.DpAttempted) {
      ++m_LastDpStats.Attempts;
      if (!r.DpUsed) ++m_LastDpStats.Fallbacks;
    }
  }

  // Collect survivors in span order so the output is independent of thread scheduling.
  for (const SpanResult &r : PerSpan) {
    if (r.HasQuad) Output.push_back(r.Quad);
    if (r.HasHull) Output.push_back(r.HullQuad);
  }

  auto Score = [](double Side) { return -std::abs(Side - kRescueIdealSide); };
  // Boxes of fragments of one small tag are merged, so each tag is refitted once.
  std::vector<std::array<double, 4>> Boxes;
  for (const SpanResult &r : PerSpan) {
    if (r.HasBox && !r.HasQuad) Boxes.push_back({r.Box.p[0][0], r.Box.p[0][1], r.Box.p[2][0], r.Box.p[2][1]});
  }
  // The most tag-like first, then by position: the order of the blobs can differ from run to run.
  std::sort(Boxes.begin(), Boxes.end(), [&](const std::array<double, 4> &a, const std::array<double, 4> &b) {
    const double ScoreA = Score(std::max(a[2] - a[0], a[3] - a[1])), ScoreB = Score(std::max(b[2] - b[0], b[3] - b[1]));
    return ScoreA != ScoreB ? ScoreA > ScoreB : a < b;
  });
  for (bool Merged = !Boxes.empty() && Boxes.size() <= kMaxRescueBoxes; Merged;) {
    Merged = false;
    for (size_t a = 0; a < Boxes.size() && !Merged; ++a) {
      for (size_t b = a + 1; b < Boxes.size() && !Merged; ++b) {
        const std::array<double, 4> &u = Boxes[a], &v = Boxes[b];
        const double x0 = std::min(u[0], v[0]), y0 = std::min(u[1], v[1]);
        const double x1 = std::max(u[2], v[2]), y1 = std::max(u[3], v[3]);
        const bool Near = v[0] <= u[2] + kRescueMergeGap && u[0] <= v[2] + kRescueMergeGap &&
                          v[1] <= u[3] + kRescueMergeGap && u[1] <= v[3] + kRescueMergeGap;
        if (Near && x1 - x0 <= kMaxRescueBox && y1 - y0 <= kMaxRescueBox) {
          Boxes[a] = {x0, y0, x1, y1};
          Boxes.erase(Boxes.begin() + static_cast<std::ptrdiff_t>(b));
          Merged = true;
        }
      }
    }
  }
  if (Boxes.size() > kMaxRescueBoxes) Boxes.resize(kMaxRescueBoxes);
  // A box whose centre lies inside a fitted quad is a data cell of a larger tag, not a small tag.
  const size_t NQuads = Output.size();
  const bool RescueEnabled = m_Config.SmallTagRescue && m_Config.Decimation > 1;
  auto InsideQuad = [&](double x, double y) {
    for (size_t i = 0; i < NQuads; ++i) {
      const DetectedQuad &q = Output[i];
      bool Pos = false, Neg = false;
      for (int k = 0; k < 4; ++k) {
        const double *a = q.p[k], *b = q.p[(k + 1) & 3];
        const double c = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
        (c >= 0 ? Pos : Neg) = true;
      }
      if (!(Pos && Neg)) return true;
    }
    return false;
  };
  struct Candidate {
    double Score;
    double Top, Left;
    size_t Index;
    bool IsBox;
  };
  std::vector<Candidate> Candidates;
  std::vector<DetectedQuad> BoxQuads;
  if (RescueEnabled) {
    for (size_t i = 0; i < NQuads; ++i) {
      const DetectedQuad &q = Output[i];
      if (q.Coarse || q.Gradient < kMinRescueGradient) continue;
      double lo_x = 1e30, hi_x = -1e30, lo_y = 1e30, hi_y = -1e30;
      for (int k = 0; k < 4; ++k) {
        lo_x = std::min(lo_x, q.p[k][0]), hi_x = std::max(hi_x, q.p[k][0]);
        lo_y = std::min(lo_y, q.p[k][1]), hi_y = std::max(hi_y, q.p[k][1]);
      }
      if (hi_x - lo_x <= kMaxRescueBox && hi_y - lo_y <= kMaxRescueBox) {
        Candidates.push_back({Score(std::max(hi_x - lo_x, hi_y - lo_y)), lo_y, lo_x, i, false});
      }
    }
  }
  for (const std::array<double, 4> &bx : Boxes) {
    if (InsideQuad(0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3]))) continue;
    DetectedQuad Box;
    Box.Coarse = true;
    const double xs[4] = {bx[0], bx[2], bx[2], bx[0]}, ys[4] = {bx[1], bx[1], bx[3], bx[3]};
    for (int k = 0; k < 4; ++k) Box.p[k][0] = xs[k], Box.p[k][1] = ys[k];
    Candidates.push_back({Score(std::max(bx[2] - bx[0], bx[3] - bx[1])), bx[1], bx[0], BoxQuads.size(), true});
    BoxQuads.push_back(Box);
  }
  // Only the most tag-like candidates are refitted from the full-resolution image; position decides between equals.
  if (Candidates.size() > kMaxRescueRefits) {
    std::sort(Candidates.begin(), Candidates.end(), [](const Candidate &a, const Candidate &b) {
      if (a.Score != b.Score) return a.Score > b.Score;
      if (a.Top != b.Top) return a.Top < b.Top;
      if (a.Left != b.Left) return a.Left < b.Left;
      return a.IsBox != b.IsBox ? !a.IsBox : a.Index < b.Index;
    });
    for (size_t c = kMaxRescueRefits; c < Candidates.size(); ++c) {
      if (!Candidates[c].IsBox) Output[Candidates[c].Index].Gradient = 0.0f;
    }
    Candidates.resize(kMaxRescueRefits);
  }
  for (const Candidate &c : Candidates) {
    if (c.IsBox) Output.push_back(BoxQuads[c.Index]);
  }

  return Output;
}

}  // namespace vkat
