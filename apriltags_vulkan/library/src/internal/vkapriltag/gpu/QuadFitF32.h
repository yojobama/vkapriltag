#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "vkapriltag/gpu/DetectorConfig.h"
#include "vkapriltag/gpu/Types.h"

namespace vkat::quadf32 {

// A blob's points as separate arrays, in half-pixel units. Each array needs 7 readable elements past its end.
struct Points {
  const int32_t *x, *y, *w;
};

// Central moments of a weighted point set: total weight W, count N, the mean as an offset from the
// blob origin, and the unnormalised second moments about the mean.
struct Centred {
  float W = 0, N = 0, mx = 0, my = 0, sxx = 0, sxy = 0, syy = 0;
};

// A line fitted to a Centred set: sum and mean of the squared error, and the unit normal.
struct LineFit {
  float Err, Mse, nx, ny;
};

// Returns the moments of the circular, inclusive range [i0, i1] of p[0, n); i0 >= i1 wraps.
// p: the blob's points.
// n: their number.
// i0: first index.
// i1: last index.
// BlobX0: x of the blob's origin, in half-pixel units.
// BlobY0: y of the blob's origin, in half-pixel units.
Centred RangeMoments(const Points &p, size_t n, size_t i0, size_t i1, int32_t BlobX0, int32_t BlobY0);

// Returns the moments of the points [a0, a1) and [b0, b1) taken together.
// p: the blob's points.
// a0: start of the first range.
// a1: end of the first range.
// b0: start of the second range.
// b1: end of the second range; b0 == b1 leaves it empty.
// BlobX0: x of the blob's origin, in half-pixel units.
// BlobY0: y of the blob's origin, in half-pixel units.
Centred SegmentMoments(const Points &p, size_t a0, size_t a1, size_t b0, size_t b1, int32_t BlobX0,
                       int32_t BlobY0);

// The same without SSE2 or NEON, for comparison: results are identical.
// p: the blob's points.
// a0: start of the first range.
// a1: end of the first range.
// b0: start of the second range.
// b1: end of the second range.
// BlobX0: x of the blob's origin, in half-pixel units.
// BlobY0: y of the blob's origin, in half-pixel units.
Centred SegmentMomentsScalar(const Points &p, size_t a0, size_t a1, size_t b0, size_t b1, int32_t BlobX0,
                             int32_t BlobY0);

// Splits raw points into the three arrays.
// pPts: the raw points.
// n: their number.
// x: receives x2.
// y: receives y2.
// w: receives the weights.
void Unpack(const RawLineFitPoint *pPts, size_t n, int32_t *x, int32_t *y, int32_t *w);

// As SegmentMoments about a given origin, which need not be a point of the range; points of zero weight add nothing
// but still count in N.
// p: the blob's points.
// a0: start of the first range.
// a1: end of the first range.
// b0: start of the second range.
// b1: end of the second range.
// ox: x the sums are taken about, in half-pixel units.
// oy: y the sums are taken about, in half-pixel units.
// BlobX0: x of the blob's origin, in half-pixel units.
// BlobY0: y of the blob's origin, in half-pixel units.
Centred SegmentMomentsAbout(const Points &p, size_t a0, size_t a1, size_t b0, size_t b1, int32_t ox, int32_t oy,
                            int32_t BlobX0, int32_t BlobY0);

// The same without SSE2 or NEON.
// p: the blob's points.
// a0: start of the first range.
// a1: end of the first range.
// b0: start of the second range.
// b1: end of the second range.
// ox: x the sums are taken about.
// oy: y the sums are taken about.
// BlobX0: x of the blob's origin, in half-pixel units.
// BlobY0: y of the blob's origin, in half-pixel units.
Centred SegmentMomentsAboutScalar(const Points &p, size_t a0, size_t a1, size_t b0, size_t b1, int32_t ox, int32_t oy,
                                  int32_t BlobX0, int32_t BlobY0);

// Finds the bounding box of the points and, when asked, their packed keys x << 14 | y.
// p: the points.
// n: their number.
// PointBounds: receives {lo x, hi x, lo y, hi y}.
// pKeys: receives n keys; may be null.
void BoundsAndKeys(const Points &p, size_t n, int32_t PointBounds[4], uint32_t *pKeys);

// A hull edge: its start (a point of the blob's grid), unit direction, length and the half width of the
// strip searched for support, all in half-pixel units.
struct HullEdge {
  int32_t p0x, p0y;
  double ux, uy, Len, Window;
};

// Buffers of the hull side fit.
struct HullScratch {
  std::vector<int32_t> px, py, pw, wm, Idx, Hist;
  std::vector<float> nx, ny;
};

// Fits one hull side: the line of greatest support near the edge, then the moments of the points within the band of it.
// Returns false when fewer than 6 points are inside the band.
// p: the points.
// n: their number.
// BlobX0: x of the blob's origin, in half-pixel units.
// BlobY0: y of the blob's origin, in half-pixel units.
// e: the hull edge.
// Band: half width of the band about the line, in half-pixel units.
// HullWork: buffers.
// pOut: receives the moments; unchanged on false.
// Simd: false runs the portable loops.
bool FitHullSide(const Points &p, size_t n, int32_t BlobX0, int32_t BlobY0, const HullEdge &e, double Band,
                 HullScratch &HullWork, Centred *pOut, bool Simd = true);

// Buffers of the hull geometry.
struct HullGeom {
  std::vector<int32_t> Colmin, Colmax, hx, hy;
  std::vector<char> Keep;
};

// Finds the points that can be vertices of the convex hull: the lowest and the highest point of every column, in (x, y)
// order, without duplicates.
// p: the points.
// n: their number.
// lo_x: smallest x of the points.
// hi_x: largest x of the points.
// g: buffers for the columns.
// Out: receives the (x, y) candidates.
void ColumnCandidates(const Points &p, size_t n, int32_t lo_x, int32_t hi_x, HullGeom &g,
                      std::vector<std::pair<int32_t, int32_t>> &Out);

// Returns the first vertex from 1 to m - 1 of the largest squared distance from vertex 0.
// hx: the vertices' x.
// hy: the vertices' y.
// m: the number of vertices, at least 2.
size_t FarVertex(const int32_t *hx, const int32_t *hy, size_t m);

// Runs Douglas-Peucker between two vertices of a closed polygon and marks the vertices of the simplification.
// hx: the vertices' x; vertex 0 is repeated at the end.
// hy: the vertices' y, likewise.
// i: first vertex of the stretch.
// j: last vertex of the stretch.
// Eps: largest distance a dropped vertex may have from the simplification, in the vertices' units.
// pKeep: set to 1 for each vertex kept between i and j.
void SimplifyHull(const int32_t *hx, const int32_t *hy, size_t i, size_t j, double Eps, char *pKeep);

// Chooses, of the polygon's edges, the four in order of greatest total length whose neighbours are near-perpendicular
// and whose intersections lie close to the edges' ends. Returns the total length, or 0 when there are none.
// v: the start vertex of each edge.
// k: the number of edges, at most 16.
// pLen: the edges' lengths.
// ux: x of the edges' unit directions.
// uy: y of the edges' unit directions.
// Best: receives the four edge indices; unchanged when 0 is returned.
double ChooseEdges(const std::pair<double, double> *v, size_t k, const double *pLen, const double *ux, const double *uy,
                   size_t Best[4]);

// Returns whether more than a fraction of the points are farther than the tolerance from every side of a quad.
// p: the points.
// n: their number.
// Corners: the quad's corners in half-pixel units.
// Tolerance: distance in half-pixel units.
// Fraction: share of the points, 0 to 1.
// Simd: false runs the portable loop.
bool HasOutliers(const Points &p, size_t n, const double Corners[4][2], double Tolerance, double Fraction,
                 bool Simd = true);

// Returns the set of one point.
// x: offset from the blob origin, in half-pixel units.
// y: offset from the blob origin, in half-pixel units.
// w: the point's weight.
Centred SinglePoint(float x, float y, float w);

// Returns the union of two disjoint sets, by the parallel-axis theorem.
// a: one set.
// b: the other set.
Centred Merge(const Centred &a, const Centred &b);

// Returns the line fit of one set.
// c: the set's moments.
LineFit FitLine(const Centred &c);

// Fits lines to several sets given as separate arrays.
// W: total weights.
// N: point counts.
// sxx: second moments in x.
// sxy: mixed second moments.
// syy: second moments in y.
// Count: the number of sets.
// pErr: receives the summed squared errors.
// pMse: receives the mean squared errors, infinite for a set without weight.
// nx: receives x of the unit normals.
// ny: receives y of the unit normals.
void FitLines(const float *W, const float *N, const float *sxx, const float *sxy, const float *syy, size_t Count,
              float *pErr, float *pMse, float *nx, float *ny);

// Finds the window error of every point of a closed contour: the line fit error of the 2k + 1 points centred on it,
// wrapping round.
// p: the blob's points.
// n: their number, more than 2k + 1.
// k: half the window, 1 to 23.
// pError: receives n errors.
void WindowErrors(const Points &p, size_t n, size_t k, float *pError);

// Gives the line of a side's fit.
// c: the side's moments.
// BlobX0: x of the blob's origin, in half-pixel units.
// BlobY0: y of the blob's origin, in half-pixel units.
// Out: receives the point on the line (x, y, in decimated pixels) and the unit normal (x, y).
void LineParams(const Centred &c, int32_t BlobX0, int32_t BlobY0, double Out[4]);

// The four sides of an accepted fit.
struct Sides {
  int32_t x0 = 0, y0 = 0;
  Centred Side[4];
};

// Reusable buffers of the peaks path.
struct Scratch {
  HullScratch Hull;
  std::vector<float> Error, Padded, Filtered;
  std::vector<int32_t> Mask;
  std::vector<std::pair<float, uint32_t>> Peaks;
};

// Fits the four sides between the corner indices. Returns false when a side's mean squared error exceeds the limit.
// p: the blob's points.
// n: their number.
// Idx: the corner indices in circular order.
// MaxMse: the largest mean squared error of a side.
// pOut: receives the sides; partly written on false.
bool FitArcs(const Points &p, size_t n, const uint32_t Idx[4], float MaxMse, Sides *pOut);

// Finds the corners by windowed error, filter, peaks and a search over the strongest ten. Returns false when no four
// sides pass the gates.
// Config: MaxLineFitMse and CosCriticalRad.
// p: the blob's points.
// n: their number.
// PeakWork: buffers.
// Indices: receives the four corner indices.
// pOut: receives the sides; their origin is set even on false.
bool FitPeaks(const DetectorConfig &Config, const Points &p, size_t n, Scratch &PeakWork, uint32_t Indices[4],
              Sides *pOut);

}  // namespace vkat::quadf32
