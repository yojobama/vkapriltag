// CPU-only unit tests of the pure helpers and the CPU stages; no Vulkan device is used.
// usage: unit_tests [decode|geometry|geom|edges|quadfit|quadfit32|options|steps|pool]   (no argument runs all)
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "Geometry.h"
#include "LobeKernels.h"
#include "TapKernels.h"
#include "TestHooks.h"
#include "test_check.h"
#include "vkapriltag/PolishFit.h"
#include "vkapriltag/RefineEdges.h"
#include "vkapriltag/Family.h"
#include "vkapriltag/common/Options.h"
#include "vkapriltag/common/WorkerPool.h"
#include "vkapriltag/gpu/CpuDecimate.h"
#include "vkapriltag/gpu/CpuThreshold.h"
#include "vkapriltag/gpu/PipelinePlan.h"
#include "vkapriltag/gpu/QuadDecode.h"
#include "vkapriltag/gpu/StageTable.h"
#include "vkapriltag/vk/Context.h"

namespace av = apriltag_vulkan;
namespace tst = apriltag_vulkan::testing;

constexpr double kPi = 3.14159265358979323846;

namespace {

// ---------------------------------------------------------------- tag decoding helpers

struct Family {
  const av::Family *f = nullptr;
  explicit Family(const char *n) : f(av::Family::ByName(n)) { CHECK(f != nullptr); }
};

// The cells of a family's tag image (total_width squared, 0 or 255), as libapriltag's apriltag_to_image draws them.
std::vector<uint8_t> RenderTag(const av::Family *fam, int idx) {
  const int tw = fam->total_width;
  std::vector<uint8_t> im(size_t(tw) * tw, 0);
  const int white_border_width = fam->width_at_border + (fam->reversed_border ? 0 : 2);
  const int white_border_start = (tw - white_border_width) / 2;
  for (int i = 0; i < white_border_width - 1; i += 1) {
    im[size_t(white_border_start) * tw + white_border_start + i] = 255;
    im[size_t(white_border_start + i) * tw + tw - 1 - white_border_start] = 255;
    im[size_t(tw - 1 - white_border_start) * tw + white_border_start + i + 1] = 255;
    im[size_t(white_border_start + 1 + i) * tw + white_border_start] = 255;
  }
  const int border_start = (tw - fam->width_at_border) / 2;
  const uint64_t code = fam->codes[idx];
  for (uint32_t i = 0; i < fam->nbits; i++) {
    if (code & (uint64_t{1} << (fam->nbits - i - 1))) im[size_t(fam->bit_y[i] + border_start) * tw + fam->bit_x[i] + border_start] = 255;
  }
  return im;
}

bool Adjacent(const av::Family *f, int a, int b) {
  return a != b && std::abs(int(f->bit_x[a]) - int(f->bit_x[b])) <= 1 &&
         std::abs(int(f->bit_y[a]) - int(f->bit_y[b])) <= 1;
}

uint64_t Cell(const av::Family *f, int k) { return uint64_t{1} << (f->nbits - 1 - k); }

uint64_t RotateTimes(uint64_t w, int nbits, int times) {
  for (int i = 0; i < times; ++i) w = tst::Rotate90(w, nbits);
  return w;
}

void TestRotate90() {
  // Each bit moves a quarter turn: by nbits / 4 places, with bit 0 fixed when nbits % 4 == 1.
  const struct {
    int nbits, fixed, shift;
  } cases[] = {{36, 0, 9}, {16, 0, 4}, {25, 1, 6}, {21, 1, 5}};
  for (const auto &c : cases) {
    const int moving = c.nbits - c.fixed;
    for (int k = 0; k < c.nbits; ++k) {
      const int to = k < c.fixed ? k : c.fixed + (k - c.fixed + c.shift) % moving;
      CHECK(tst::Rotate90(uint64_t{1} << k, c.nbits) == uint64_t{1} << to);
    }
    std::mt19937_64 rng(7 + c.nbits);
    for (int i = 0; i < 50; ++i) {
      const uint64_t w = rng() & ((uint64_t{1} << c.nbits) - 1);
      CHECK(RotateTimes(w, c.nbits, 4) == w);
      CHECK(tst::Rotate90(w, c.nbits) < (uint64_t{1} << c.nbits));
    }
  }
  CHECK(tst::Rotate90(0x1234, 16) == 0x2341);
}

void TestErrorsConnected() {
  Family fam("tag36h11");
  const av::Family *f = fam.f;
  CHECK(tst::ErrorsConnected(f, 0));
  CHECK(tst::ErrorsConnected(f, Cell(f, 10)));
  int adjacent_cell = -1, distant_cell = -1;
  for (int k = 1; k < int(f->nbits); ++k) {
    if (adjacent_cell < 0 && Adjacent(f, 0, k)) adjacent_cell = k;
    if (distant_cell < 0 && std::abs(int(f->bit_x[0]) - int(f->bit_x[k])) >= 3) distant_cell = k;
  }
  CHECK(adjacent_cell > 0 && distant_cell > 0);
  CHECK(tst::ErrorsConnected(f, Cell(f, 0) | Cell(f, adjacent_cell)));
  CHECK(!tst::ErrorsConnected(f, Cell(f, 0) | Cell(f, distant_cell)));
  // A chain a - b - c is connected through b even though a and c are not adjacent.
  int chain_c = -1;
  for (int k = 0; k < int(f->nbits) && chain_c < 0; ++k) {
    if (k != 0 && k != adjacent_cell && Adjacent(f, adjacent_cell, k) && !Adjacent(f, 0, k)) chain_c = k;
  }
  CHECK(chain_c > 0);
  CHECK(tst::ErrorsConnected(f, Cell(f, 0) | Cell(f, adjacent_cell) | Cell(f, chain_c)));
  CHECK(!tst::ErrorsConnected(f, Cell(f, 0) | Cell(f, chain_c) | Cell(f, distant_cell)));
}

void TestMatchThreeTouchingBits() {
  for (const char *name : {"tag36h11", "tag25h9"}) {
    Family fam(name);
    const av::Family *f = fam.f;
    av::ThirdBitIndex index;
    tst::BuildThirdBitIndex(f, &index);
    // Three cells that touch in a chain, and three that are pairwise apart.
    int a = 12, b = -1, c = -1;
    for (int k = 0; k < int(f->nbits); ++k) {
      if (b < 0 && Adjacent(f, a, k)) b = k;
    }
    for (int k = 0; k < int(f->nbits); ++k) {
      if (k != a && k != b && Adjacent(f, b, k)) c = k;
    }
    CHECK(b >= 0 && c >= 0);
    const uint64_t touching = Cell(f, a) | Cell(f, b) | Cell(f, c);
    uint64_t apart = Cell(f, 0);
    int picked[3] = {0, -1, -1}, n = 1;
    for (int k = 1; k < int(f->nbits) && n < 3; ++k) {
      bool ok = true;
      for (int i = 0; i < n; ++i) {
        ok = ok && (std::abs(int(f->bit_x[k]) - int(f->bit_x[picked[i]])) >= 3 ||
                    std::abs(int(f->bit_y[k]) - int(f->bit_y[picked[i]])) >= 3);
      }
      if (ok) {
        picked[n++] = k;
        apart |= Cell(f, k);
      }
    }
    CHECK(n == 3);
    CHECK(!tst::ErrorsConnected(f, apart));
    for (int id : {0, 5, int(f->ncodes) / 2, int(f->ncodes) - 1}) {
      for (int rot = 0; rot < 4; ++rot) {
        // The word, rotated `rot` times, is the code with the three touching cells wrong.
        const uint64_t word = RotateTimes(f->codes[id] ^ touching, int(f->nbits), (4 - rot) % 4);
        int got_id = -1, got_rot = -1;
        if (!tst::MatchThreeTouchingBits(index, word, &got_id, &got_rot)) std::printf("  %s id %d rot %d a %d b %d c %d\n", name, id, rot, a, b, c);
        CHECK(tst::MatchThreeTouchingBits(index, word, &got_id, &got_rot));
        CHECK(got_id == id);
        CHECK(got_rot == rot);
        CHECK(!tst::MatchThreeTouchingBits(index, RotateTimes(f->codes[id] ^ apart, int(f->nbits), (4 - rot) % 4), &got_id, &got_rot));
        // Two wrong cells decode normally, so the third-bit match declines them.
        CHECK(!tst::MatchThreeTouchingBits(index, RotateTimes(f->codes[id] ^ (Cell(f, a) | Cell(f, b)), int(f->nbits), (4 - rot) % 4), &got_id, &got_rot));
      }
      int got_id, got_rot;
      CHECK(!tst::MatchThreeTouchingBits(index, f->codes[id], &got_id, &got_rot));
    }
  }
}

void TestMaxCorrectedBits() {
  const struct {
    const char *name;
    int bits;
  } cases[] = {{"tag36h11", 2}, {"tag25h9", 2}, {"tag16h5", 0}};
  for (const auto &c : cases) {
    Family fam(c.name);
    CHECK(tst::MaxCorrectedBits(fam.f) == c.bits);
  }
}

void TestDecode() {
  TestRotate90();
  TestErrorsConnected();
  TestMatchThreeTouchingBits();
  TestMaxCorrectedBits();
}

// ---------------------------------------------------------------- line geometry

void TestIntersectLines() {
  // A line is [Ex Ey nx ny]: a point on it and a normal, with the direction (ny, -nx).
  const double square[4][4] = {{10, 10, 0, 1}, {20, 10, -1, 0}, {20, 20, 0, -1}, {10, 20, 1, 0}};
  av::Quad q = {};
  av::testing::IntersectLines(square, &q);
  const double want[4][2] = {{10, 10}, {20, 10}, {20, 20}, {10, 20}};
  for (int i = 0; i < 4; ++i) {
    CHECK_NEAR(q.p[i][0], want[i][0], 1e-5);
    CHECK_NEAR(q.p[i][1], want[i][1], 1e-5);
  }

  // Lines through the sides of an irregular quad, each given by an arbitrary point on the side.
  const double corner[4][2] = {{13.5, 7.25}, {61.0, 12.5}, {55.5, 49.75}, {9.25, 41.0}};
  double lines[4][4];
  for (int i = 0; i < 4; ++i) {
    const double dx = corner[(i + 1) & 3][0] - corner[i][0], dy = corner[(i + 1) & 3][1] - corner[i][1];
    const double len = std::hypot(dx, dy), t = 0.3 + 0.1 * i;
    lines[i][0] = corner[i][0] + t * dx;
    lines[i][1] = corner[i][1] + t * dy;
    lines[i][2] = -dy / len;
    lines[i][3] = dx / len;
  }
  av::Quad r = {};
  av::testing::IntersectLines(lines, &r);
  for (int i = 0; i < 4; ++i) {
    CHECK_NEAR(r.p[i][0], corner[i][0], 1e-4);
    CHECK_NEAR(r.p[i][1], corner[i][1], 1e-4);
  }

  // Parallel neighbours keep the corner they had.
  double par[4][4];
  std::memcpy(par, square, sizeof par);
  par[1][2] = 0;
  par[1][3] = 1;
  av::Quad k = {};
  for (int i = 0; i < 4; ++i) k.p[i][0] = k.p[i][1] = -7.0f;
  av::testing::IntersectLines(par, &k);
  CHECK(k.p[1][0] == -7.0f && k.p[1][1] == -7.0f);
}

void TestFitSide() {
  const double angle = 0.4, dx = std::cos(angle), dy = std::sin(angle);
  double xs[20], ys[20], ws[20];
  double cx = 0, cy = 0, sw = 0;
  for (int i = 0; i < 20; ++i) {
    const double t = -9.5 + i, off = 3.0;  // the line sits 3 units along its normal
    xs[i] = t * dx - off * dy;
    ys[i] = t * dy + off * dx;
    ws[i] = 1.0 + 0.25 * (i % 5);
    cx += ws[i] * xs[i];
    cy += ws[i] * ys[i];
    sw += ws[i];
  }
  double mx, my, theta;
  av::testing::FitSide(xs, ys, ws, 20, 4.0, &mx, &my, &theta);
  CHECK_NEAR(mx, cx / sw, 1e-9);
  CHECK_NEAR(my, cy / sw, 1e-9);
  // The normal is perpendicular to the line's direction, up to sign.
  CHECK_NEAR(std::fabs(std::cos(theta) * dx + std::sin(theta) * dy), 0.0, 1e-9);

  // A point with negligible weight leaves the fit where it was.
  double xo[21], yo[21], wo[21];
  std::copy(xs, xs + 20, xo);
  std::copy(ys, ys + 20, yo);
  std::copy(ws, ws + 20, wo);
  xo[20] = 40.0;
  yo[20] = -30.0;
  wo[20] = 1e-12;
  double mx2, my2, theta2;
  av::testing::FitSide(xo, yo, wo, 21, 4.0, &mx2, &my2, &theta2);
  CHECK_NEAR(mx2, mx, 1e-6);
  CHECK_NEAR(my2, my, 1e-6);
  CHECK_NEAR(std::fabs(std::cos(theta2) * dx + std::sin(theta2) * dy), 0.0, 1e-6);

  // A horizontal line has a vertical normal.
  double hx[5] = {-2, -1, 0, 1, 2}, hy[5] = {1, 1, 1, 1, 1}, hw[5] = {1, 1, 1, 1, 1};
  av::testing::FitSide(hx, hy, hw, 5, 4.0, &mx, &my, &theta);
  CHECK_NEAR(my, 1.0, 1e-12);
  CHECK_NEAR(std::fabs(std::sin(theta)), 1.0, 1e-9);
}

void TestGeometry() {
  TestIntersectLines();
  TestFitSide();
}

// ---------------------------------------------------------------- shared geometry helpers (Geometry.h)

namespace geo = apriltag_vulkan::geom;

void TestBilinearAndMedian() {
  // A 4 x 3 image with two bytes of row padding.
  uint8_t buf[6 * 3] = {0, 100, 8, 8, 0, 0, 200, 40, 8, 8, 0, 0, 16, 32, 64, 128, 0, 0};
  av::Image im = {buf, 4, 3, 6};
  CHECK_NEAR(geo::BilinearAt<double>(&im, 0, 0, 0.25, 0.5), 92.5, 0.0);
  CHECK_NEAR(geo::BilinearAt<float>(&im, 0, 0, 0.25f, 0.5f), 92.5, 0.0);
  CHECK_NEAR(geo::BilinearAt<double>(&im, 2, 1, 1.0, 1.0), 128.0, 0.0);

  double v = -1;
  // Pixel centres are at i + 0.5 in pixel-edge coordinates.
  CHECK(geo::SampleEdge<double>(&im, 0.5, 0.5, &v) && v == 0.0);
  CHECK(geo::SampleEdge<float>(&im, 1.5, 0.5, &v) && v == 100.0);
  CHECK(geo::SampleEdge<double>(&im, 0.75, 1.0, &v) && v == 92.5);
  CHECK(!geo::SampleEdge<double>(&im, 0.25, 0.5, &v));   // left of the first pixel centre
  CHECK(!geo::SampleEdge<double>(&im, 0.5, 2.75, &v));   // below the last row's centre
  CHECK(!geo::SampleEdge<float>(&im, 3.5, 0.5, &v));     // right of the last pixel centre
  CHECK(geo::SampleEdge<float>(&im, 3.25, 1.5, &v));

  double five[5] = {5, 1, 9, 3, 7};
  CHECK(geo::MedianInPlace(five, 5) == 5.0);
  float four[4] = {4, 1, 3, 2};
  CHECK(geo::MedianInPlace(four, 4) == 3.0f);
}

void TestLineCorners() {
  // x = 10 (point (10, 5), normal (1, 0)) meets y = 20 (point (3, 20), normal (0, 1)) at (10, 20).
  const double vertical[4] = {10, 5, 1, 0}, horizontal[4] = {3, 20, 0, 1};
  double x = 0, y = 0, det = 0;
  geo::LineCorner(vertical, horizontal, &x, &y, &det);
  CHECK_NEAR(x, 10.0, 1e-12);
  CHECK_NEAR(y, 20.0, 1e-12);
  CHECK_NEAR(std::fabs(det), 1.0, 1e-12);
  const double parallel[4] = {7, 1, 1, 0};
  geo::LineCorner(vertical, parallel, &x, &y, &det);
  CHECK(std::fabs(det) < 1e-12);

  // Point-and-direction form.
  CHECK(geo::IntersectDirected(0, 0, 1, 0, 3, -2, 0, 1, &x, &y));
  CHECK_NEAR(x, 3.0, 1e-12);
  CHECK_NEAR(y, 0.0, 1e-12);
  CHECK(geo::IntersectDirected(1, 1, 1, 1, 4, 0, -1, 1, &x, &y));  // y = x and y = 4 - x
  CHECK_NEAR(x, 2.0, 1e-12);
  CHECK_NEAR(y, 2.0, 1e-12);
  CHECK(!geo::IntersectDirected(0, 0, 1, 0, 0, 5, 2, 0, &x, &y));
}

void TestProjectHomography() {
  const double affine[9] = {2, 0, 1, 0, 2, 3, 0, 0, 1};
  double u = 0, v = 0, w = 0;
  geo::ProjectHomography(affine, 1.0, 1.0, &u, &v);
  CHECK(u == 3.0 && v == 5.0);
  const double persp[9] = {1, 0, 0, 0, 1, 0, 0.5, 0, 1};  // w = 0.5 x + 1
  geo::ProjectHomography(persp, 2.0, 3.0, &u, &v);
  CHECK(u == 1.0 && v == 1.5);
  // The eight-entry form takes the last entry separately and reports the denominator.
  geo::ProjectHomography(persp, 1.0, 2.0, 3.0, &u, &v, &w);
  CHECK(u == 1.0 && v == 1.5 && w == 2.0);
  // The unit square's corners under a scale and shift.
  const double shift[9] = {10, 0, 5, 0, 10, 7, 0, 0, 1};
  const double cu[4] = {0, 1, 1, 0}, cv[4] = {0, 0, 1, 1};
  const double want[4][2] = {{5, 7}, {15, 7}, {15, 17}, {5, 17}};
  for (int k = 0; k < 4; ++k) {
    geo::ProjectHomography(shift, cu[k], cv[k], &u, &v);
    CHECK(u == want[k][0] && v == want[k][1]);
  }
}

void TestSmallSolvers() {
  const double diag[9] = {2, 0, 0, 0, 4, 0, 0, 0, 5};
  CHECK(geo::Det3(diag) == 40.0);
  double inv[9];
  geo::Adjugate3(diag, 1.0 / 40.0, inv);
  const double want_diag[9] = {0.5, 0, 0, 0, 0.25, 0, 0, 0, 0.2};
  for (int i = 0; i < 9; ++i) CHECK_NEAR(inv[i], want_diag[i], 1e-15);

  // det = 1; the inverse is integral.
  const double m[9] = {1, 2, 3, 0, 1, 4, 5, 6, 0};
  CHECK(geo::Det3(m) == 1.0);
  geo::Adjugate3(m, 1.0, inv);
  const double want[9] = {-24, 18, 5, 20, -15, -4, -5, 4, 1};
  for (int i = 0; i < 9; ++i) CHECK(inv[i] == want[i]);

  // A system that needs a row swap: x = (2, 3, -1).
  double a[4][4] = {{2, 1, -1, 0}, {-3, -1, 2, 0}, {-2, 1, 2, 0}, {0, 0, 0, 1}};
  double b[4] = {8, -11, -3, 7}, x[4] = {};
  CHECK(geo::SolveGauss(3, a, b, x));
  CHECK_NEAR(x[0], 2.0, 1e-12);
  CHECK_NEAR(x[1], 3.0, 1e-12);
  CHECK_NEAR(x[2], -1.0, 1e-12);
  // A zero leading entry is pivoted away; a singular matrix is refused.
  double p[4][4] = {{0, 1, 0, 0}, {1, 0, 0, 0}, {0, 0, 2, 0}, {0, 0, 0, 1}};
  double pb[4] = {3, 4, 6, 0};
  CHECK(geo::SolveGauss(3, p, pb, x));
  CHECK(x[0] == 4.0 && x[1] == 3.0 && x[2] == 3.0);
  double sing[4][4] = {{1, 2, 0, 0}, {2, 4, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
  double sb[4] = {1, 2, 3, 0};
  CHECK(!geo::SolveGauss(3, sing, sb, x));
}

void TestHull() {
  // Sorted unique points of a 4 x 4 grid plus interior points: the hull is the four corners.
  using P = std::pair<int, int>;
  std::vector<P> pts;
  for (int x = 0; x <= 4; ++x)
    for (int y = 0; y <= 4; ++y) pts.push_back({x, y});
  auto cross = [](const P &o, const P &a, const P &b) {
    return static_cast<int64_t>(a.first - o.first) * (b.second - o.second) -
           static_cast<int64_t>(a.second - o.second) * (b.first - o.first);
  };
  std::vector<P> hull(2 * pts.size());
  hull.resize(geo::MonotoneChain(pts.data(), pts.size(), hull.data(), cross));
  const P want[4] = {{0, 0}, {4, 0}, {4, 4}, {0, 4}};  // counter-clockwise from the lowest-x, lowest-y point
  CHECK(hull.size() == 4);
  for (size_t i = 0; i < hull.size() && i < 4; ++i) CHECK(hull[i] == want[i]);

  // Doubles, with a collinear point on an edge that is dropped.
  struct Pt {
    double x, y;
  };
  const Pt sq[6] = {{0, 0}, {0, 2}, {1, 1}, {2, 0}, {2, 2}, {1, 0}};
  std::vector<Pt> sorted(sq, sq + 6);
  std::sort(sorted.begin(), sorted.end(), [](const Pt &a, const Pt &b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
  auto dcross = [](const Pt &o, const Pt &a, const Pt &b) { return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x); };
  std::vector<Pt> dh(2 * sorted.size());
  dh.resize(geo::MonotoneChain(sorted.data(), sorted.size(), dh.data(), dcross));
  CHECK(dh.size() == 4);
  double area2 = 0;  // twice the signed area: positive for counter-clockwise
  for (size_t i = 0; i < dh.size(); ++i) {
    const Pt &a = dh[i], &b = dh[(i + 1) % dh.size()];
    area2 += a.x * b.y - a.y * b.x;
  }
  CHECK_NEAR(area2, 8.0, 1e-12);
}

void TestQuadShape() {
  const double rect[4][2] = {{1, 2}, {7, 2}, {7, 10}, {1, 10}};  // 6 x 8
  CHECK_NEAR(geo::MeanSide(rect), 7.0, 1e-15);
  CHECK_NEAR(geo::MinSide(rect), 6.0, 1e-15);
  double cx, cy;
  geo::QuadCentre(rect, &cx, &cy);
  CHECK(cx == 4.0 && cy == 6.0);
  const geo::Bounds b = geo::QuadBounds(rect);
  CHECK(b.xlo == 1.0 && b.xhi == 7.0 && b.ylo == 2.0 && b.yhi == 10.0);

  // Float corners (upstream's quad) take the float path and a rotated corner order changes nothing.
  const float fq[4][2] = {{3, 4}, {3, 0}, {0, 0}, {0, 4}};
  CHECK_NEAR(geo::MeanSide(fq), 3.5, 1e-6);
  CHECK_NEAR(geo::MinSide(fq), 3.0, 1e-6);
  geo::QuadCentre(fq, &cx, &cy);
  CHECK(cx == 1.5 && cy == 2.0);
  const geo::Bounds fb = geo::QuadBounds(fq);
  CHECK(fb.xlo == 0.0 && fb.xhi == 3.0 && fb.ylo == 0.0 && fb.yhi == 4.0);
}

void TestGeom() {
  TestBilinearAndMedian();
  TestLineCorners();
  TestProjectHomography();
  TestSmallSolvers();
  TestHull();
  TestQuadShape();
}

// ---------------------------------------------------------------- edge locators on rendered edges

// A black square (corners given in pixel-edge coordinates, pixel i covering [i, i + 1)) on white,
// supersampled 8x8 and blurred with a Gaussian of the given sigma.
std::vector<uint8_t> RenderQuad(int w, int h, const double c[4][2], double sigma, double black = 0, double white = 255) {
  constexpr int kSs = 8;
  std::vector<float> img(size_t(w) * h);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      int inside = 0;
      for (int sy = 0; sy < kSs; ++sy) {
        for (int sx = 0; sx < kSs; ++sx) {
          const double px = x + (sx + 0.5) / kSs, py = y + (sy + 0.5) / kSs;
          bool pos = false, neg = false;
          for (int k = 0; k < 4; ++k) {
            const double *a = c[k], *b = c[(k + 1) & 3];
            ((b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]) >= 0 ? pos : neg) = true;
          }
          inside += !(pos && neg);
        }
      }
      img[size_t(y) * w + x] = float(white + (black - white) * inside / (kSs * kSs));
    }
  }
  if (sigma > 0) {
    const int r = int(std::ceil(3 * sigma));
    std::vector<float> k(2 * r + 1);
    float sum = 0;
    for (int i = -r; i <= r; ++i) sum += k[i + r] = float(std::exp(-0.5 * i * i / (sigma * sigma)));
    for (float &v : k) v /= sum;
    std::vector<float> tmp(img.size());
    for (int pass = 0; pass < 2; ++pass) {
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          float acc = 0;
          for (int i = -r; i <= r; ++i) {
            const int xx = pass == 0 ? std::clamp(x + i, 0, w - 1) : x, yy = pass == 1 ? std::clamp(y + i, 0, h - 1) : y;
            acc += k[i + r] * img[size_t(yy) * w + xx];
          }
          tmp[size_t(y) * w + x] = acc;
        }
      }
      img.swap(tmp);
    }
  }
  std::vector<uint8_t> out(img.size());
  for (size_t i = 0; i < img.size(); ++i) out[i] = uint8_t(std::lround(std::clamp(img[i], 0.0f, 255.0f)));
  return out;
}

struct EdgeCase {
  double side, angle_deg, sigma;
};

// Worst corner error after refining a quad that starts about a pixel off its true corners.
double RefineError(av::RefineEdgesMethod method, const EdgeCase &c, double *signed_dx = nullptr, double *signed_dy = nullptr) {
  constexpr int W = 160, H = 160;
  const double cx = 79.6, cy = 80.3, a = c.angle_deg * kPi / 180.0;
  double truth[4][2];
  const double base[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
  for (int k = 0; k < 4; ++k) {
    const double x = base[k][0] * c.side / 2, y = base[k][1] * c.side / 2;
    truth[k][0] = cx + x * std::cos(a) - y * std::sin(a);
    truth[k][1] = cy + x * std::sin(a) + y * std::cos(a);
  }
  std::vector<uint8_t> pix = RenderQuad(W, H, truth, c.sigma);
  av::Image im = {pix.data(), W, H, W};

  Family fam("tag36h11");
  const double nudge[4][2] = {{0.8, -0.6}, {-0.7, 0.9}, {0.6, 0.7}, {-0.9, -0.5}};
  av::Quad q = {};
  for (int k = 0; k < 4; ++k) {
    q.p[k][0] = float(truth[k][0] + nudge[k][0]);
    q.p[k][1] = float(truth[k][1] + nudge[k][1]);
  }
  q.reversed_border = false;
  av::RefineEdges(method, 1, int(fam.f->width_at_border), &im, &q);
  double worst = 0, sx = 0, sy = 0;
  for (int k = 0; k < 4; ++k) {
    worst = std::max(worst, std::hypot(q.p[k][0] - truth[k][0], q.p[k][1] - truth[k][1]));
    sx += q.p[k][0] - truth[k][0];
    sy += q.p[k][1] - truth[k][1];
  }
  if (signed_dx) *signed_dx = sx / 4;
  if (signed_dy) *signed_dy = sy / 4;
  return worst;
}

// The worst corner error of the profile refinement on a tag whose border is `border` cells wide, blurred and then
// exposed `gain` times (values above 255 clip).
double TagRefineError(double border, double gain) {
  constexpr int W = 160, H = 160, kSs = 8, kCells = 8;
  constexpr double kSide = 80, kSigma = 0.7;
  const double cx = 79.6, cy = 80.3, a = 17 * kPi / 180.0;
  std::vector<double> img(size_t(W) * H);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      int white = 0;
      for (int s = 0; s < kSs * kSs; ++s) {
        const double dx = x + (s % kSs + 0.5) / kSs - cx, dy = y + (s / kSs + 0.5) / kSs - cy;
        const double u = ((dx * std::cos(a) + dy * std::sin(a)) / kSide + 0.5) * kCells;
        const double v = ((-dx * std::sin(a) + dy * std::cos(a)) / kSide + 0.5) * kCells;
        const double depth = std::min({u, v, kCells - u, kCells - v});
        const int i = std::clamp(int(std::floor(u)), 1, kCells - 2), j = std::clamp(int(std::floor(v)), 1, kCells - 2);
        white += depth < 0 || (depth >= border && (i * 5 + j * 3 + i * j) % 7 < 4);
      }
      img[size_t(y) * W + x] = double(white) / (kSs * kSs);
    }
  }
  const int r = 3;
  std::vector<uint8_t> pix(img.size(), 255);
  for (int y = r; y < H - r; ++y) {
    for (int x = r; x < W - r; ++x) {
      double sum = 0, weight = 0;
      for (int j = -r; j <= r; ++j) {
        for (int i = -r; i <= r; ++i) {
          const double w = std::exp(-0.5 * (i * i + j * j) / (kSigma * kSigma));
          sum += w * img[size_t(y + j) * W + x + i];
          weight += w;
        }
      }
      pix[size_t(y) * W + x] = uint8_t(std::lround(std::min(255.0, 20 + 235 * gain * sum / weight)));
    }
  }
  av::Image im = {pix.data(), W, H, W};
  const double base[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
  double truth[4][2];
  av::Quad q = {};
  for (int k = 0; k < 4; ++k) {
    const double x = base[k][0] * kSide / 2, y = base[k][1] * kSide / 2;
    truth[k][0] = cx + x * std::cos(a) - y * std::sin(a);
    truth[k][1] = cy + x * std::sin(a) + y * std::cos(a);
    q.p[k][0] = float(truth[k][0] + 0.4);
    q.p[k][1] = float(truth[k][1] - 0.3);
  }
  av::RefineEdges(av::RefineEdgesMethod::kProfile, 1, kCells, &im, &q);
  double worst = 0;
  for (int k = 0; k < 4; ++k) worst = std::max(worst, std::hypot(q.p[k][0] - truth[k][0], q.p[k][1] - truth[k][1]));
  return worst;
}

// The clipped-exposure correction acts on clipping, and not on a border that is not one cell wide.
void TestClipBias() {
  const double plain = TagRefineError(1.0, 1.0), thin = TagRefineError(0.93, 1.0), thick = TagRefineError(1.07, 1.0);
  const double clipped = TagRefineError(1.0, 1.8);
  std::printf("  border 1.00: %.3f px, 0.93: %.3f px, 1.07: %.3f px, clipped: %.3f px\n", plain, thin, thick, clipped);
  CHECK(plain < 0.08);
  CHECK(thin < 0.08);
  CHECK(thick < 0.08);
  CHECK(clipped < 0.15);
}

// Quads that are degenerate, outside the image or huge are refined without reading outside the image.
void TestHostileQuads() {
  for (const auto &size : {std::pair{64, 48}, std::pair{7, 5}, std::pair{1, 1}}) {
    const int w = size.first, h = size.second;
    std::vector<uint8_t> pix(size_t(w) * h);
    uint32_t seed = 12345;
    auto next = [&seed] { return seed = seed * 1664525u + 1013904223u, seed >> 8; };
    for (auto &v : pix) v = uint8_t(next());
    av::Image im = {pix.data(), w, h, w};
    for (int i = 0; i < 20000; ++i) {
      const float spread = i % 4 == 0 ? 1e10f : i % 4 == 1 ? 200.0f : 60.0f;
      av::Quad q = {};
      for (auto &corner : q.p) {
        for (float &v : corner) v = (float(next() % 2001) / 1000.0f - 0.5f) * spread;
      }
      if (i % 5 == 0) q.p[1][0] = q.p[0][0], q.p[1][1] = q.p[0][1];
      if (i % 7 == 0) q.p[2][0] = q.p[1][0];
      q.reversed_border = i % 2 != 0;
      av::RefineEdges(av::RefineEdgesMethod::kProfile, 1 + i % 2, 8, &im, &q);
    }
  }
}

void TestEdges() {
  // Bounds on the worst corner error (px) for each method, about 1.5x what the methods reach today;
  // the starting quad is about 1 px off. kExact drifts with blur, kProfile handles it by its level pass.
  const struct {
    EdgeCase c;
    double exact_bound, profile_bound;
  } cases[] = {{{60, 0, 0}, 0.2, 0.1},     {{60, 0, 1.0}, 0.3, 0.5},  {{60, 0, 2.0}, 0.85, 0.15},
               {{60, 23, 0}, 0.1, 0.1},    {{60, 23, 1.0}, 0.3, 0.5}, {{60, 41, 1.5}, 0.6, 0.1},
               {{90, 12, 1.0}, 0.3, 0.5}};
  for (const auto &t : cases) {
    double dx = 0, dy = 0;
    const double exact = RefineError(av::RefineEdgesMethod::kExact, t.c, &dx, &dy);
    CHECK(exact <= t.exact_bound);
    CHECK(std::hypot(dx, dy) < 0.15);  // no systematic shift: the pixel-edge convention holds
    const double prof = RefineError(av::RefineEdgesMethod::kProfile, t.c, &dx, &dy);
    CHECK(prof <= t.profile_bound);
    CHECK(std::hypot(dx, dy) < 0.15);
    std::printf("  side %.0f angle %2.0f sigma %.1f: exact %.3f px, profile %.3f px\n", t.c.side, t.c.angle_deg, t.c.sigma, exact, prof);
  }
  TestClipBias();
  TestHostileQuads();
}

// ---------------------------------------------------------------- polish on synthetic tags

// Draws a tag of `cell` pixels per cell turned by `degrees`, blurred by a Gaussian of `sigma` and along (mx, my), and
// polishes a detection of it whose corners are off. Returns the worst corner error, and the one before in *before.
double PolishError(double cell, double degrees, double sigma, double mx, double my, double *before) {
  const av::Family *family = av::Family::ByName("tag36h11");
  constexpr int kSize = 200, kFine = 4, kId = 17;
  const int cells = family->width_at_border;
  std::vector<uint8_t> white(size_t(cells) * cells, 0);
  for (uint32_t b = 0; b < family->nbits; ++b) {
    if ((family->codes[kId] >> (family->nbits - 1 - b)) & 1u) white[size_t(family->bit_y[b]) * cells + family->bit_x[b]] = 1;
  }
  const double a = degrees * 0.017453292519943295, ca = std::cos(a), sa = std::sin(a), centre = kSize / 2 + 0.3;
  const int moves = mx != 0 || my != 0 ? 15 : 1;
  std::vector<double> img(size_t(kSize) * kSize);
  for (int y = 0; y < kSize; ++y) {
    for (int x = 0; x < kSize; ++x) {
      double sum = 0;
      for (int k = 0; k < kFine * kFine * moves; ++k) {
        const double along = moves == 1 ? 0.0 : (k / (kFine * kFine) + 0.5) / moves - 0.5;
        const double dx = x + (k % kFine + 0.5) / kFine + along * mx - centre, dy = y + (k / kFine % kFine + 0.5) / kFine + along * my - centre;
        const double u = (dx * ca + dy * sa) / cell + cells / 2.0, v = (dy * ca - dx * sa) / cell + cells / 2.0;
        const bool inside = u >= 0 && v >= 0 && u < cells && v < cells;
        sum += !inside || white[size_t(v) * cells + size_t(u)] ? 200 : 40;
      }
      img[size_t(y) * kSize + x] = sum / (kFine * kFine * moves);
    }
  }
  if (sigma > 0) {
    const int r = int(std::ceil(4 * sigma));
    for (int pass = 0; pass < 2; ++pass) {
      std::vector<double> out(img.size());
      for (int y = 0; y < kSize; ++y) {
        for (int x = 0; x < kSize; ++x) {
          double sum = 0, total = 0;
          for (int k = -r; k <= r; ++k) {
            const int xx = std::clamp(pass == 0 ? x + k : x, 0, kSize - 1), yy = std::clamp(pass == 1 ? y + k : y, 0, kSize - 1);
            const double w = std::exp(-0.5 * k * k / (sigma * sigma));
            sum += w * img[size_t(yy) * kSize + xx];
            total += w;
          }
          out[size_t(y) * kSize + x] = sum / total;
        }
      }
      img.swap(out);
    }
  }
  std::vector<uint8_t> grey(img.size());
  for (size_t i = 0; i < img.size(); ++i) grey[i] = uint8_t(img[i] + 0.5);
  // The tag's square [-1, 1] to pixels, for the truth and for a start that is moved, turned and too large.
  const auto map = [&](double half, double turn, double cx, double cy, double h[9]) {
    const double c1 = std::cos(a + turn) * half, s1 = std::sin(a + turn) * half;
    const double m[9] = {c1, -s1, cx, s1, c1, cy, 0, 0, 1};
    std::copy(m, m + 9, h);
  };
  double truth[9];
  map(cell * cells / 2, 0, centre, centre, truth);
  av::Detection det;
  det.family = family;
  det.id = kId;
  map(cell * cells / 2 + 0.2, 0.003, centre + 0.25, centre - 0.2, det.H);
  det.c[0] = det.H[2];
  det.c[1] = det.H[5];
  double error[2] = {0, 0};
  bool polished = false;
  for (int pass = 0; pass < 2; ++pass) {
    if (pass == 1) {
      const av::Image view{grey.data(), kSize, kSize, kSize};
      polished = av::PolishDetection(&view, &det);
    }
    for (int k = 0; k < 4; ++k) {
      const double x = k == 1 || k == 2 ? 1 : -1, y = k < 2 ? 1 : -1;
      if (pass == 0) {
        for (int i = 0; i < 2; ++i) det.p[k][i] = det.H[3 * i] * x + det.H[3 * i + 1] * y + det.H[3 * i + 2];
      }
      error[pass] = std::max(error[pass], std::hypot(det.p[k][0] - (truth[0] * x + truth[1] * y + truth[2]),
                                                     det.p[k][1] - (truth[3] * x + truth[4] * y + truth[5])));
    }
  }
  CHECK(polished);
  *before = error[0];
  return error[1];
}

void TestPolish() {
  const struct {
    double cell, degrees, sigma, mx, my, bound;
  } cases[] = {{12, 0, 0.5, 0, 0, 0.12},   {12, 17, 0.5, 0, 0, 0.02}, {6, 30, 0.8, 0, 0, 0.02}, {4, 11, 0.7, 0, 0, 0.04},
               {10, 8, 2.0, 0, 0, 0.02}, {10, 25, 0.7, 7, 3, 0.02}, {9, 0, 0.7, 0, 9, 0.1}};
  // Edges along the pixel rows say little about where between two pixels they lie, hence the wider bounds at angle 0.
  for (const auto &t : cases) {
    double before = 0;
    const double after = PolishError(t.cell, t.degrees, t.sigma, t.mx, t.my, &before);
    std::printf("  cell %.0f angle %.0f blur %.1f motion (%.0f, %.0f): %.3f px to %.4f px\n", t.cell, t.degrees, t.sigma, t.mx, t.my, before, after);
    CHECK(after < t.bound);
  }
}

// ---------------------------------------------------------------- quad fit on synthetic rings

// The boundary points of the pixels whose centres lie inside a quad (corners in pixel-index
// coordinates), at the sum of the indices of an inside pixel and its outside neighbour, ordered by
// angle about the centre as the GPU sorts them.
void AddRing(std::vector<av::RawLineFitPoint> *out, uint32_t blob, const double c[4][2], int weight = 100) {
  auto inside = [&](int x, int y) {
    bool pos = false, neg = false;
    for (int k = 0; k < 4; ++k) {
      const double *a = c[k], *b = c[(k + 1) & 3];
      ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) >= 0 ? pos : neg) = true;
    }
    return !(pos && neg);
  };
  double mx = 0, my = 0;
  for (int k = 0; k < 4; ++k) mx += c[k][0] / 4, my += c[k][1] / 4;
  struct P {
    double theta;
    int x2, y2;
  };
  std::vector<P> pts;
  for (int y = 1; y < 300; ++y) {
    for (int x = 1; x < 300; ++x) {
      if (!inside(x, y)) continue;
      const int d[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
      for (const auto &n : d) {
        if (inside(x + n[0], y + n[1])) continue;
        const int x2 = 2 * x + n[0], y2 = 2 * y + n[1];
        pts.push_back({std::atan2(y2 * 0.5 - my, x2 * 0.5 - mx), x2, y2});
      }
    }
  }
  std::sort(pts.begin(), pts.end(), [](const P &a, const P &b) { return a.theta < b.theta; });
  for (const P &p : pts) {
    av::RawLineFitPoint r;
    r.xy2 = uint32_t(p.x2) | (uint32_t(p.y2) << 14);
    r.w_blob = uint32_t(weight) | (blob << 10);
    out->push_back(r);
  }
}

av::DetectorConfig FitConfig(av::DetectorConfig::QuadFitMethod method) {
  av::DetectorConfig config;
  config.width = 320;
  config.height = 320;
  config.decimation = 1;
  config.cpu_threads = 1;
  config.quad_fit_method = method;
  return config;
}

// Worst corner distance between a fitted quad and the true corners, over the four cyclic orders.
double WorstCorner(const av::DetectedQuad &q, const double corner[4][2]) {
  double best = 1e30;
  for (int rot = 0; rot < 4; ++rot) {
    double worst = 0;
    for (int k = 0; k < 4; ++k) worst = std::max(worst, std::hypot(q.p[(k + rot) & 3][0] - corner[k][0], q.p[(k + rot) & 3][1] - corner[k][1]));
    best = std::min(best, worst);
  }
  return best;
}

void SquareCorners(double cx, double cy, double side, double angle_deg, double corner[4][2]) {
  const double a = angle_deg * kPi / 180.0, base[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
  for (int k = 0; k < 4; ++k) {
    const double x = base[k][0] * side / 2, y = base[k][1] * side / 2;
    corner[k][0] = cx + x * std::cos(a) - y * std::sin(a);
    corner[k][1] = cy + x * std::sin(a) + y * std::cos(a);
  }
}

void TestQuadFit() {
  for (auto method : {av::DetectorConfig::QuadFitMethod::kDp, av::DetectorConfig::QuadFitMethod::kPeaks}) {
    const char *mname = method == av::DetectorConfig::QuadFitMethod::kDp ? "dp" : "peaks";
    av::QuadDecode decode(FitConfig(method));
    // The error is the rasterisation of the ring (about 0.1 px at worst), so a few tenths bound it.
    const struct {
      double side, angle_deg, bound;
    } cases[] = {{40, 0, 0.1}, {40, 17, 0.2}, {64, 33, 0.2}, {90, 37, 0.3}, {120, 8, 0.2}};
    for (const auto &c : cases) {
      double corner[4][2];
      SquareCorners(150.5, 140.5, c.side, c.angle_deg, corner);
      std::vector<av::RawLineFitPoint> points;
      AddRing(&points, 3, corner);
      const std::vector<av::DetectedQuad> quads = decode.Decode(points);
      CHECK(quads.size() == 1);
      if (quads.size() != 1) continue;
      const double err = WorstCorner(quads[0], corner);
      std::printf("  %s side %.0f angle %2.0f: worst corner error %.4f px\n", mname, c.side, c.angle_deg, err);
      CHECK(err <= c.bound);
      CHECK(!quads[0].coarse);
    }

    // Two blobs give two quads, in blob order.
    double first[4][2], second[4][2];
    SquareCorners(80.5, 90.5, 50, 10, first);
    SquareCorners(200.5, 180.5, 60, 30, second);
    std::vector<av::RawLineFitPoint> two;
    AddRing(&two, 1, first);
    AddRing(&two, 7, second);
    const std::vector<av::DetectedQuad> pair = decode.Decode(two);
    CHECK(pair.size() == 2);
    if (pair.size() == 2) {
      CHECK(WorstCorner(pair[0], first) <= 0.3);
      CHECK(WorstCorner(pair[1], second) <= 0.3);
    }

    // Points along one straight line have no four sides.
    std::vector<av::RawLineFitPoint> line;
    for (int i = 0; i < 200; ++i) {
      av::RawLineFitPoint r;
      r.xy2 = uint32_t(100 + 2 * i) | (uint32_t(200 + i) << 14);
      r.w_blob = 100u | (5u << 10);
      line.push_back(r);
    }
    CHECK(decode.Decode(line).empty());
    CHECK(decode.Decode({}).empty());
  }
}

// ---------------------------------------------------------------- float32 quad fit kernels

namespace qf = apriltag_vulkan::quadf32;

struct RefSet {
  double W = 0, N = 0, mx = 0, my = 0, sxx = 0, sxy = 0, syy = 0;
};

// Central moments of the listed points, in double, with the mean as an offset from (x0, y0).
RefSet RefMoments(const std::vector<int32_t> &x, const std::vector<int32_t> &y, const std::vector<int32_t> &w,
                  const std::vector<size_t> &idx, int32_t x0, int32_t y0) {
  RefSet r;
  for (size_t i : idx) {
    r.W += w[i];
    r.mx += double(w[i]) * (x[i] - x0);
    r.my += double(w[i]) * (y[i] - y0);
  }
  r.N = double(idx.size());
  r.mx /= r.W;
  r.my /= r.W;
  for (size_t i : idx) {
    const double dx = (x[i] - x0) - r.mx, dy = (y[i] - y0) - r.my;
    r.sxx += w[i] * dx * dx;
    r.sxy += w[i] * dx * dy;
    r.syy += w[i] * dy * dy;
  }
  return r;
}

// The error of a reference set's line fit, as the integer code defines it: N * smaller eigenvalue / (8 W).
double RefLineError(const RefSet &r) {
  const double a = r.sxx / r.W, b = r.sxy / r.W, c = r.syy / r.W;
  return r.N * ((a + c) - std::hypot(a - c, 2 * b)) / 8.0;
}

// Whether a float set matches the reference to the accuracy the fit needs.
bool SameSet(const qf::Centred &c, const RefSet &r) {
  const double scale = r.sxx + r.syy + 1.0;
  return c.W == float(r.W) && c.N == float(r.N) && std::fabs(c.mx - r.mx) < 2e-3 && std::fabs(c.my - r.my) < 2e-3 &&
         std::fabs(c.sxx - r.sxx) < 2e-6 * scale && std::fabs(c.sxy - r.sxy) < 2e-6 * scale &&
         std::fabs(c.syy - r.syy) < 2e-6 * scale;
}

// The per-side hull fit in double, as the integer code defines it: the strip, the vote and the band.
bool RefHullSide(const std::vector<int32_t> &x, const std::vector<int32_t> &y, const std::vector<int32_t> &w, size_t n,
                 const qf::HullEdge &e, double band, int32_t bx, int32_t by, RefSet *out, size_t *inside) {
  std::vector<std::array<float, 2>> near;
  std::vector<size_t> near_index;
  for (size_t i = 0; i < n; ++i) {
    const double dx = x[i] - e.p0x, dy = y[i] - e.p0y;
    const double along = dx * e.ux + dy * e.uy, across = dx * e.uy - dy * e.ux;
    if (std::fabs(across) > e.window || along < -band || along > e.len + band) continue;
    near.push_back({static_cast<float>(dx), static_cast<float>(dy)});
    near_index.push_back(i);
  }
  const size_t bins = static_cast<size_t>(e.window) + 2;
  double best_support = -1, best_cos = 1, best_sin = 0, best_offset = 0;
  std::vector<int> hist;
  for (int step = 0; step < 21; ++step) {
    const int deg = (step + 1) / 2 * ((step & 1) ? 1 : -1);
    const double a = deg * 0.017453292519943295, ca = std::cos(a), sa = std::sin(a);
    const double nx = e.uy * ca + e.ux * sa, ny = -(e.ux * ca - e.uy * sa);
    hist.assign(bins, 0);
    const float fnx = static_cast<float>(nx * 0.5), fny = static_cast<float>(ny * 0.5);
    const float shift = static_cast<float>(e.window * 0.5);
    for (const auto &q : near) {
      const int b = static_cast<int>(q[0] * fnx + q[1] * fny + shift);
      if (static_cast<unsigned>(b) < bins) ++hist[b];
    }
    for (size_t b = 0; b + 1 < bins; ++b) {
      const double support = hist[b] + hist[b + 1];
      if (support > best_support) {
        best_support = support, best_cos = ca, best_sin = sa;
        best_offset = static_cast<double>(b) * 2.0 - e.window + 2.0;
      }
    }
  }
  const double nx = e.uy * best_cos + e.ux * best_sin, ny = -(e.ux * best_cos - e.uy * best_sin);
  std::vector<size_t> idx;
  for (const size_t i : near_index) {
    const double dx = x[i] - e.p0x, dy = y[i] - e.p0y;
    if (std::fabs(dx * nx + dy * ny - best_offset) > band) continue;
    idx.push_back(i);
  }
  *inside = idx.size();
  if (idx.size() < 6) return false;
  *out = RefMoments(x, y, w, idx, bx, by);
  return true;
}

// The outlier test in double, as the integer code defines it.
bool RefHasOutliers(const std::vector<int32_t> &x, const std::vector<int32_t> &y, size_t n, const double c[4][2],
                    double tolerance, double fraction) {
  double d[4][2], inv_l2[4];
  for (int i = 0; i < 4; ++i) {
    d[i][0] = c[(i + 1) & 3][0] - c[i][0];
    d[i][1] = c[(i + 1) & 3][1] - c[i][1];
    const double l2 = d[i][0] * d[i][0] + d[i][1] * d[i][1];
    inv_l2[i] = l2 > 0 ? 1.0 / l2 : 0.0;
  }
  const double limit = tolerance * tolerance;
  const size_t allowed = static_cast<size_t>(fraction * static_cast<double>(n));
  size_t out = 0;
  for (size_t k = 0; k < n; ++k) {
    bool near_side = false;
    for (int i = 0; i < 4 && !near_side; ++i) {
      const double ex = x[k] - c[i][0], ey = y[k] - c[i][1];
      const double t = std::min(1.0, std::max(0.0, (ex * d[i][0] + ey * d[i][1]) * inv_l2[i]));
      const double rx = ex - t * d[i][0], ry = ey - t * d[i][1];
      near_side = rx * rx + ry * ry <= limit;
    }
    if (!near_side && ++out > allowed) return true;
  }
  return false;
}

void TestHullF32() {
  std::mt19937 rng(11);
  // Bounding box and keys.
  for (const size_t n : {1u, 3u, 4u, 9u, 250u}) {
    std::vector<int32_t> x(n + 8), y(n + 8), w(n + 8);
    for (size_t i = 0; i < n; ++i) x[i] = int32_t(rng() % 16384), y[i] = int32_t(rng() % 16384);
    std::vector<uint32_t> keys(n);
    int32_t b[4];
    qf::BoundsAndKeys({x.data(), y.data(), w.data()}, n, b, keys.data());
    int32_t lx = 1 << 30, hx = 0, ly = 1 << 30, hy = 0;
    bool same = true;
    for (size_t i = 0; i < n; ++i) {
      lx = std::min(lx, x[i]), hx = std::max(hx, x[i]), ly = std::min(ly, y[i]), hy = std::max(hy, y[i]);
      same = same && keys[i] == (uint32_t(x[i]) << 14 | uint32_t(y[i]));
    }
    CHECK(same && b[0] == lx && b[1] == hx && b[2] == ly && b[3] == hy);
  }

  // The masked moments: bit-equal to the scalar form, and equal to the sums over the points with weight.
  {
    const size_t n = 301;
    std::vector<int32_t> x(n + 8), y(n + 8), w(n + 8);
    for (size_t i = 0; i < n; ++i) {
      x[i] = 15000 + int32_t(rng() % 300);
      y[i] = 14000 + int32_t(rng() % 300);
      w[i] = (rng() % 3 == 0) ? 0 : 1 + int32_t(rng() % 1023);
    }
    const qf::Points p{x.data(), y.data(), w.data()};
    const qf::Centred a = qf::SegmentMomentsAbout(p, 0, n, 0, 0, 15100, 14100, 15000, 14000);
    const qf::Centred b = qf::SegmentMomentsAboutScalar(p, 0, n, 0, 0, 15100, 14100, 15000, 14000);
    CHECK(std::memcmp(&a, &b, sizeof a) == 0);
    std::vector<size_t> idx;
    for (size_t i = 0; i < n; ++i) {
      if (w[i] > 0) idx.push_back(i);
    }
    RefSet r = RefMoments(x, y, w, idx, 15000, 14000);
    r.N = a.N;
    CHECK(SameSet(a, r));
  }

  // One hull side against the double version, on a rotated rectangle with a bump and clutter.
  for (const double angle : {0.0, 7.0, -23.0, 41.0}) {
    const double ca = std::cos(angle * kPi / 180), sa = std::sin(angle * kPi / 180);
    std::vector<int32_t> x, y, w;
    auto add = [&](double u, double v) {
      x.push_back(int32_t(std::lround(600 + u * ca - v * sa)));
      y.push_back(int32_t(std::lround(600 + u * sa + v * ca)));
      w.push_back(1 + int32_t(rng() % 1023));
    };
    for (int i = 0; i <= 300; i += 2) add(i, double(rng() % 3));
    for (int i = 0; i <= 200; i += 2) add(300 + double(rng() % 3), i);
    for (int i = 300; i >= 0; i -= 2) add(i, 200 + double(rng() % 3) + ((i > 100 && i < 140) ? 12 : 0));
    for (int i = 200; i >= 0; i -= 2) add(double(rng() % 3), i);
    for (int i = 0; i < 40; ++i) add(double(rng() % 300), double(rng() % 200));
    const size_t n = x.size();
    const int32_t bx = x[0], by = y[0];
    const qf::HullEdge e{x[0], y[0], ca, sa, 300.0, 75.0};
    std::vector<int32_t> px(x), py(y), pw(w);
    px.resize(n + 8), py.resize(n + 8), pw.resize(n + 8);
    qf::HullScratch scratch;
    qf::Centred got;
    const bool ok = qf::FitHullSide({px.data(), py.data(), pw.data()}, n, bx, by, e, 3.0, scratch, &got);
    RefSet ref;
    size_t inside = 0;
    const bool rok = RefHullSide(x, y, w, n, e, 3.0, bx, by, &ref, &inside);
    CHECK(ok && rok);
    qf::Centred plain;
    CHECK(qf::FitHullSide({px.data(), py.data(), pw.data()}, n, bx, by, e, 3.0, scratch, &plain, false) == ok);
    CHECK(std::memcmp(&got, &plain, sizeof got) == 0);
    if (ok && rok) {
      ref.N = double(inside);
      CHECK(got.N == float(inside));
      CHECK(SameSet(got, ref));
      if (!SameSet(got, ref)) std::printf("  hull side angle %g: W %g vs %g, N %g vs %zu\n", angle, double(got.W), ref.W, double(got.N), inside);
    }
  }

  // The outlier test against the double version: random quads, point sets with a known share far away.
  int disagreements = 0, decisions = 0;
  for (int trial = 0; trial < 60; ++trial) {
    const double cx = 400 + double(rng() % 400), cy = 400 + double(rng() % 400), side = 100 + double(rng() % 200);
    double c[4][2];
    SquareCorners(cx, cy, side, double(rng() % 90), c);
    const size_t n = 200 + rng() % 300;
    std::vector<int32_t> x(n + 8), y(n + 8), w(n + 8, 1);
    const double far_share = (rng() % 100) / 1000.0;
    for (size_t i = 0; i < n; ++i) {
      const int s = int(rng() % 4);
      const double t = double(rng() % 1000) / 1000.0;
      double px = c[s][0] + t * (c[(s + 1) & 3][0] - c[s][0]), py = c[s][1] + t * (c[(s + 1) & 3][1] - c[s][1]);
      if (double(rng() % 1000) / 1000.0 < far_share) px += 30, py -= 30;
      x[i] = int32_t(std::lround(px)), y[i] = int32_t(std::lround(py));
    }
    for (const double fraction : {0.005, 0.02, 0.05}) {
      const bool a = qf::HasOutliers({x.data(), y.data(), w.data()}, n, c, 4.0, fraction);
      const bool b = RefHasOutliers(x, y, n, c, 4.0, fraction);
      CHECK(a == qf::HasOutliers({x.data(), y.data(), w.data()}, n, c, 4.0, fraction, false));
      ++decisions;
      disagreements += a != b;
    }
  }
  CHECK(disagreements <= 1);
  if (disagreements > 0) std::printf("  outlier test: %d of %d decisions differ\n", disagreements, decisions);
}

// The hull geometry as it was before the column hull: copies of the earlier routines, as references.
double RefLineDistance(double ax, double ay, double bx, double by, double x, double y) {
  const double dx = bx - ax, dy = by - ay;
  const double len = std::sqrt(dx * dx + dy * dy);
  if (len < 1e-9) return std::hypot(x - ax, y - ay);
  return std::fabs(dx * (y - ay) - dy * (x - ax)) / len;
}

void RefSimplifyChain(const std::vector<std::pair<int32_t, int32_t>> &hull, size_t i, size_t j, double eps,
                      std::vector<char> &keep) {
  const size_t m = hull.size();
  if (j <= i + 1) return;
  double best = -1;
  size_t best_k = i;
  for (size_t k = i + 1; k < j; ++k) {
    const double d = RefLineDistance(hull[i % m].first, hull[i % m].second, hull[j % m].first, hull[j % m].second,
                                     hull[k % m].first, hull[k % m].second);
    if (d > best) {
      best = d;
      best_k = k;
    }
  }
  if (best <= eps) return;
  keep[best_k % m] = 1;
  RefSimplifyChain(hull, i, best_k, eps, keep);
  RefSimplifyChain(hull, best_k, j, eps, keep);
}

using IntPoint = std::pair<int32_t, int32_t>;

std::vector<IntPoint> RefHull(const std::vector<int32_t> &x, const std::vector<int32_t> &y, size_t n) {
  std::vector<uint32_t> keys;
  for (size_t i = 0; i < n; ++i) keys.push_back(uint32_t(x[i]) << 14 | uint32_t(y[i]));
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  std::vector<IntPoint> pts, hull;
  for (const uint32_t key : keys) pts.emplace_back(int32_t(key >> 14), int32_t(key & 0x3FFF));
  auto cross = [](const IntPoint &o, const IntPoint &a, const IntPoint &b) {
    return int64_t(a.first - o.first) * (b.second - o.second) - int64_t(a.second - o.second) * (b.first - o.first);
  };
  hull.assign(2 * pts.size(), {0, 0});
  hull.resize(av::geom::MonotoneChain(pts.data(), pts.size(), hull.data(), cross));
  return hull;
}

std::vector<IntPoint> NewHull(const std::vector<int32_t> &x, const std::vector<int32_t> &y, size_t n, bool *enough) {
  std::vector<int32_t> px(x), py(y), pw(n + 8, 1);
  px.resize(n + 8), py.resize(n + 8);
  const qf::Points p{px.data(), py.data(), pw.data()};
  int32_t b[4];
  qf::BoundsAndKeys(p, n, b, nullptr);
  qf::HullGeom g;
  std::vector<IntPoint> pts, hull;
  qf::ColumnCandidates(p, n, b[0], b[1], g, pts);
  *enough = pts.size() >= 8;
  auto cross = [](const IntPoint &o, const IntPoint &a, const IntPoint &c) {
    return int64_t(a.first - o.first) * (c.second - o.second) - int64_t(a.second - o.second) * (c.first - o.first);
  };
  hull.assign(2 * pts.size(), {0, 0});
  hull.resize(av::geom::MonotoneChain(pts.data(), pts.size(), hull.data(), cross));
  return hull;
}

void TestHullGeomF32() {
  std::mt19937 rng(23);
  int hulls = 0, kept_total = 0, compared_edges = 0;
  for (int trial = 0; trial < 600; ++trial) {
    std::vector<int32_t> x, y;
    const int kind = trial % 8;
    const int32_t base = (trial % 3 == 0) ? 0 : (trial % 3 == 1) ? 7000 : 16000;
    auto add = [&](double px, double py) {
      x.push_back(std::min<int32_t>(16383, std::max<int32_t>(0, int32_t(std::lround(px)))));
      y.push_back(std::min<int32_t>(16383, std::max<int32_t>(0, int32_t(std::lround(py)))));
    };
    const double w = 60 + double(rng() % 300), h = (kind == 3 ? 3 : 40) + double(rng() % 200);
    const double ang = (kind == 1 || kind == 5 || kind == 6) ? double(rng() % 90) * kPi / 180 : 0.0;
    const double ca = std::cos(ang), sa = std::sin(ang);
    auto place = [&](double u, double v) {
      add(base + 200 + u * ca - v * sa + double(rng() % 3) * (kind >= 4 ? 1 : 0), base + 200 + u * sa + v * ca + double(rng() % 3) * (kind >= 4 ? 1 : 0));
    };
    if (kind == 0 || kind == 1 || kind == 3 || kind == 4 || kind == 5) {
      // Rectangle outline, possibly rotated, with noise.
      for (double u = 0; u <= w; u += 2) place(u, 0), place(u, h);
      for (double v = 0; v <= h; v += 2) place(0, v), place(w, v);
    } else if (kind == 2) {
      // Random cloud.
      for (int i = 0; i < 400; ++i) add(base + 100 + double(rng() % 400), base + 100 + double(rng() % 300));
    } else if (kind == 6) {
      // Rectangle outline with every point twice and a covered corner.
      for (double u = 0; u <= w; u += 2) place(u, 0), place(u, 0), place(u, h);
      for (double v = 0; v <= h; v += 2) place(0, v), place(w, v), place(w, v);
    } else {
      // A disc outline: many columns with two points.
      for (int i = 0; i < 360; ++i) add(base + 300 + w * std::cos(i * kPi / 180), base + 300 + h * std::sin(i * kPi / 180));
    }
    const size_t n = x.size();
    bool enough = false;
    const std::vector<IntPoint> got = NewHull(x, y, n, &enough);
    if (!enough) continue;
    const std::vector<IntPoint> want = RefHull(x, y, n);
    CHECK(got == want);
    if (got != want) std::printf("  hull differs: trial %d kind %d n %zu got %zu want %zu\n", trial, kind, n, got.size(), want.size());
    ++hulls;
    if (want.size() < 4) continue;

    // The far vertex and the simplification against the double routines.
    const size_t m = want.size();
    std::vector<int32_t> hx(m + 1), hy(m + 1);
    for (size_t i = 0; i < m; ++i) hx[i] = want[i].first, hy[i] = want[i].second;
    hx[m] = hx[0], hy[m] = hy[0];
    size_t far = 0;
    double far_d = -1;
    for (size_t i = 1; i < m; ++i) {
      const double d = std::hypot(double(want[i].first - want[0].first), double(want[i].second - want[0].second));
      if (d > far_d) far_d = d, far = i;
    }
    CHECK(qf::FarVertex(hx.data(), hy.data(), m) == far);
    for (const double eps : {2.4, 0.5, 8.0}) {
      std::vector<char> ref(m, 0), cur(m, 0);
      ref[0] = ref[far] = 1;
      cur[0] = cur[far] = 1;
      RefSimplifyChain(want, 0, far, eps, ref);
      RefSimplifyChain(want, far, m, eps, ref);
      qf::SimplifyHull(hx.data(), hy.data(), 0, far, eps, cur.data());
      qf::SimplifyHull(hx.data(), hy.data(), far, m, eps, cur.data());
      CHECK(ref == cur);
      if (ref != cur) std::printf("  simplify differs: trial %d eps %g\n", trial, eps);
      if (eps != 2.4) continue;

      // The edge choice against the nested-loop form that evaluated every pair again.
      std::array<std::pair<double, double>, 16> v;
      size_t k = 0;
      for (size_t i = 0; i < m && k < 10; ++i) {
        if (cur[i]) v[k++] = {double(hx[i]), double(hy[i])};
      }
      kept_total += int(k);
      if (k < 4) continue;
      std::array<double, 16> len, ux, uy;
      for (size_t i = 0; i < k; ++i) {
        const auto &a = v[i], &c = v[(i + 1) % k];
        len[i] = std::hypot(c.first - a.first, c.second - a.second);
        ux[i] = len[i] > 0 ? (c.first - a.first) / len[i] : 0;
        uy[i] = len[i] > 0 ? (c.second - a.second) / len[i] : 0;
      }
      for (const double reach_unused : {0.0}) {
        (void)reach_unused;
        auto corner_ok = [&](size_t a, size_t b) {
          if (std::fabs(ux[a] * ux[b] + uy[a] * uy[b]) > 0.8) return false;
          const auto &pa = v[a], &pb = v[b];
          double cx, cy;
          if (!av::geom::IntersectDirected(pa.first, pa.second, ux[a], uy[a], pb.first, pb.second, ux[b], uy[b], &cx, &cy)) return false;
          const auto &ea = v[(a + 1) % k];
          return std::hypot(cx - ea.first, cy - ea.second) <= 0.4 * len[a] && std::hypot(cx - pb.first, cy - pb.second) <= 0.4 * len[b];
        };
        double best_len = 0;
        size_t best[4] = {};
        for (size_t a = 0; a < k; ++a)
          for (size_t b = a + 1; b < k; ++b) {
            if (!corner_ok(a, b)) continue;
            for (size_t c = b + 1; c < k; ++c) {
              if (!corner_ok(b, c)) continue;
              for (size_t d = c + 1; d < k; ++d) {
                if (!corner_ok(c, d) || !corner_ok(d, a)) continue;
                const double total = len[a] + len[b] + len[c] + len[d];
                if (total > best_len) best_len = total, best[0] = a, best[1] = b, best[2] = c, best[3] = d;
              }
            }
          }
        size_t got_best[4] = {};
        const double got_len = qf::ChooseEdges(v.data(), k, len.data(), ux.data(), uy.data(), got_best);
        CHECK(got_len == best_len && std::memcmp(best, got_best, sizeof best) == 0);
        compared_edges += best_len > 0;
      }
    }
  }
  std::printf("  hull geometry: %d hulls, %d kept vertices, %d edge choices with a result\n", hulls, kept_total, compared_edges);
  CHECK(hulls > 300 && compared_edges > 50);
}

void TestQuadFitF32() {
  TestHullF32();
  TestHullGeomF32();
  std::mt19937 rng(7);
  // Origins: near the corner of the image, and far out where the coordinates approach 16383.
  for (const int32_t base : {0, 2000, 16000}) {
    for (const size_t n : {5u, 8u, 9u, 37u, 200u, 1500u}) {
      std::vector<int32_t> x(n + 8), y(n + 8), w(n + 8);
      for (size_t i = 0; i < n; ++i) {
        const double t = 2 * kPi * double(i) / double(n);
        x[i] = base + 100 + int32_t(90 * std::cos(t)) + int32_t(rng() % 3);
        y[i] = base + 120 + int32_t(60 * std::sin(t)) + int32_t(rng() % 3);
        w[i] = 1 + int32_t(rng() % 1023);
      }
      const qf::Points p{x.data(), y.data(), w.data()};
      const int32_t x0 = x[0], y0 = y[0];
      const size_t ranges[][2] = {{0, n - 1}, {n / 4, n / 2}, {n / 2, n / 4}, {n - 1, 1}, {n / 3, n / 3 + 1}};
      for (const auto &rg : ranges) {
        if (rg[0] == rg[1]) continue;
        std::vector<size_t> idx;
        if (rg[0] < rg[1]) {
          for (size_t i = rg[0]; i <= rg[1]; ++i) idx.push_back(i);
        } else {
          for (size_t i = rg[0]; i < n; ++i) idx.push_back(i);
          for (size_t i = 0; i <= rg[1]; ++i) idx.push_back(i);
        }
        const qf::Centred c = qf::RangeMoments(p, n, rg[0], rg[1], x0, y0);
        CHECK(SameSet(c, RefMoments(x, y, w, idx, x0, y0)));
        const qf::Centred sc = rg[0] < rg[1] ? qf::SegmentMomentsScalar(p, rg[0], rg[1] + 1, 0, 0, x0, y0)
                                             : qf::SegmentMomentsScalar(p, rg[0], n, 0, rg[1] + 1, x0, y0);
        CHECK(std::memcmp(&c, &sc, sizeof c) == 0);
      }

      // A merge of two halves equals the whole.
      if (n >= 8) {
        const size_t cut = n / 2;
        std::vector<size_t> all(n);
        for (size_t i = 0; i < n; ++i) all[i] = i;
        const qf::Centred a = qf::SegmentMoments(p, 0, cut, 0, 0, x0, y0);
        const qf::Centred b = qf::SegmentMoments(p, cut, n, 0, 0, x0, y0);
        CHECK(SameSet(qf::Merge(a, b), RefMoments(x, y, w, all, x0, y0)));
        CHECK(SameSet(qf::SegmentMoments(p, 0, cut / 2, cut, n, x0, y0),
                      [&] {
                        std::vector<size_t> v;
                        for (size_t i = 0; i < cut / 2; ++i) v.push_back(i);
                        for (size_t i = cut; i < n; ++i) v.push_back(i);
                        return RefMoments(x, y, w, v, x0, y0);
                      }()));
        // Adding a single point to a set.
        const size_t last = n - 1;
        std::vector<size_t> v;
        for (size_t i = 0; i < last; ++i) v.push_back(i);
        v.push_back(last);
        const qf::Centred one = qf::SinglePoint(float(x[last] - x0), float(y[last] - y0), float(w[last]));
        CHECK(SameSet(qf::Merge(qf::SegmentMoments(p, 0, last, 0, 0, x0, y0), one), RefMoments(x, y, w, v, x0, y0)));
      }

      // The windowed error against a direct evaluation of every window.
      const size_t k = std::min<size_t>(20, n / 12);
      if (k >= 1 && n > 2 * k + 1) {
        std::vector<float> err(n);
        qf::WindowErrors(p, n, k, err.data());
        double worst = 0;
        for (size_t i = 0; i < n; ++i) {
          std::vector<size_t> idx;
          for (size_t j = 0; j <= 2 * k; ++j) idx.push_back((i + n - k + j) % n);
          const double ref = RefLineError(RefMoments(x, y, w, idx, x[idx[0]], y[idx[0]]));
          worst = std::max(worst, std::fabs(err[i] - ref) / (1.0 + ref));
        }
        CHECK(worst < 2e-3);
        if (worst >= 2e-3) std::printf("  window error: base %d n %zu worst relative difference %g\n", base, n, worst);
      }
    }
  }

  // Unpacking equals the accessors.
  for (const size_t n : {1u, 3u, 4u, 7u, 100u}) {
    std::vector<av::RawLineFitPoint> raw(n);
    for (auto &r : raw) r.xy2 = uint32_t(rng()) & 0x0FFFFFFFu, r.w_blob = uint32_t(rng());
    std::vector<int32_t> ux(n), uy(n), uw(n);
    qf::Unpack(raw.data(), n, ux.data(), uy.data(), uw.data());
    for (size_t i = 0; i < n; ++i) CHECK(ux[i] == raw[i].x2() && uy[i] == raw[i].y2() && uw[i] == raw[i].W());
  }

  // The batch line fit equals the single fit, and finds the line of a straight run of points.
  std::vector<float> W(37), N(37), sxx(37), sxy(37), syy(37), e(37), m(37), nx(37), ny(37);
  for (size_t i = 0; i < 37; ++i) {
    W[i] = 100.0f + float(i);
    N[i] = 10.0f + float(i);
    sxx[i] = 1e4f * float(1 + i % 5);
    sxy[i] = 300.0f * float(int(i % 7) - 3);
    syy[i] = 20.0f + float(i);
  }
  qf::FitLines(W.data(), N.data(), sxx.data(), sxy.data(), syy.data(), 37, e.data(), m.data(), nx.data(), ny.data());
  for (size_t i = 0; i < 37; ++i) {
    qf::Centred c;
    c.W = W[i], c.N = N[i], c.sxx = sxx[i], c.sxy = sxy[i], c.syy = syy[i];
    const qf::LineFit f = qf::FitLine(c);
    CHECK(f.err == e[i] && f.mse == m[i] && f.nx == nx[i] && f.ny == ny[i]);
    CHECK(std::fabs(std::hypot(f.nx, f.ny) - 1.0) < 1e-5);
  }
  {
    std::vector<int32_t> x, y, w;
    for (int i = 0; i < 60; ++i) x.push_back(16000 + 2 * i), y.push_back(16000 + i), w.push_back(500);
    const size_t run = x.size();
    x.resize(run + 8), y.resize(run + 8), w.resize(run + 8);
    const qf::Points p{x.data(), y.data(), w.data()};
    const qf::LineFit f = qf::FitLine(qf::RangeMoments(p, run, 0, run - 1, x[0], y[0]));
    CHECK(f.mse < 1e-3f);
    CHECK(std::fabs(f.nx * 2 + f.ny) < 1e-3);
  }
}

// ---------------------------------------------------------------- options registry

void SetEnv(const char *name, const char *value) {
#ifdef _WIN32
  _putenv_s(name, value != nullptr ? value : "");
#else
  if (value != nullptr) setenv(name, value, 1); else unsetenv(name);
#endif
}

void TestOptions() {
  std::set<std::string> names;
  for (const av::OptionDescriptor &d : av::OptionTable()) {
    CHECK(names.insert(d.name).second);
    CHECK(d.doc != nullptr && d.doc[0] != '\0');
    CHECK(d.default_text != nullptr && d.default_text[0] != '\0');
    CHECK(d.config != nullptr);
    if (d.precedence == av::OptionPrecedence::kEnvWins || d.precedence == av::OptionPrecedence::kConfigWins) {
      CHECK(d.config[0] != '\0');
    }
    if (d.category != av::OptionCategory::kPlatform) CHECK(std::strncmp(d.name, "APRILTAG_", 9) == 0);
  }
  CHECK(av::OptionTable().size() > 80);

  const char *kVar = "APRILTAG_VK_SMALL_RESCUE";
  SetEnv(kVar, nullptr);
  CHECK(!av::Options::FromEnvironment().Has(kVar));
  CHECK(av::ResolveSmallTagRescue(av::Options::FromEnvironment(), true));
  CHECK(!av::ResolveSmallTagRescue(av::Options::FromEnvironment(), false));
  SetEnv(kVar, "0");
  CHECK(!av::ResolveSmallTagRescue(av::Options::FromEnvironment(), true));
  SetEnv(kVar, "1");
  CHECK(av::ResolveSmallTagRescue(av::Options::FromEnvironment(), false));
  SetEnv(kVar, nullptr);

  // The accessors keep the parsing the library had before the registry.
  SetEnv("APRILTAG_VK_MERGE_BAND", "12abc");
  SetEnv("APRILTAG_VK_WG2D", "32x8");
  SetEnv("APRILTAG_VK_DEVICE", "x");
  SetEnv("APRILTAG_VK_QUADFIT", "peaks");
  SetEnv("APRILTAG_VK_SPIN_WAIT", "0");
  SetEnv("APRILTAG_VK_ADAPTIVE_FLOOR", "1.5");
  const av::Options env = av::Options::FromEnvironment();
  CHECK(env.ULong("APRILTAG_VK_MERGE_BAND").value_or(0) == 12);
  CHECK(env.WxH("APRILTAG_VK_WG2D").value() == std::make_pair(32u, 8u));
  CHECK(env.Choice("APRILTAG_VK_QUADFIT", {"dp", "peaks"}) == 1);
  CHECK(!env.Flag("APRILTAG_VK_SPIN_WAIT"));
  CHECK(env.Has("APRILTAG_VK_SPIN_WAIT"));
  CHECK_NEAR(env.Float("APRILTAG_VK_ADAPTIVE_FLOOR", 2.0), 1.5, 1e-12);
  CHECK_NEAR(env.Float("APRILTAG_VK_TRACKING_CONVERGE", 0.05), 0.05, 1e-12);
  bool threw = false;
  try {
    env.StrictInt("APRILTAG_VK_DEVICE");
  } catch (const std::runtime_error &) {
    threw = true;
  }
  CHECK(threw);
  threw = false;
  try {
    env.Has("APRILTAG_VK_NO_SUCH_SWITCH");
  } catch (const std::logic_error &) {
    threw = true;
  }
  CHECK(threw);
  for (const char *n : {"APRILTAG_VK_MERGE_BAND", "APRILTAG_VK_WG2D", "APRILTAG_VK_DEVICE", "APRILTAG_VK_QUADFIT",
                        "APRILTAG_VK_SPIN_WAIT", "APRILTAG_VK_ADAPTIVE_FLOOR"}) {
    SetEnv(n, nullptr);
  }

  // The one setting where the configuration beats the environment.
  SetEnv("APRILTAG_CPU_THREADS", "3");
  CHECK(av::ResolveThreadCount(5) == 5);
  CHECK(av::ResolveThreadCount(0) == 3);
  SetEnv("APRILTAG_CPU_THREADS", nullptr);
  CHECK(av::ResolveThreadCount(0) == 0);
}

// ---------------------------------------------------------------- decode steps on one quad

struct Detector {
  av::TagDecoderConfig cfg;
  explicit Detector(const av::Family *f) {
    cfg.families = {f};
    cfg.refine_edges = true;
  }
};

// A tag drawn on a white canvas, kCell pixels per cell. The family image has a one-cell quiet ring
// that is white by default; `ring_grey` replaces it, and `flips` inverts the listed payload cells.
class TagScene {
 public:
  static constexpr int kCell = 8, kSize = 160, kOrigin = 40;

  TagScene(const av::Family *f, int id, int ring_grey = 255, const std::vector<int> &flips = {})
      : f_(f), pix_(size_t(kSize) * kSize, 255) {
    const int tw = f->total_width, start = (tw - int(f->width_at_border)) / 2;
    std::vector<uint8_t> cells = RenderTag(f, id);
    for (int y = 0; y < tw; ++y) {
      for (int x = 0; x < tw; ++x) {
        if (x == 0 || y == 0 || x == tw - 1 || y == tw - 1) cells[size_t(y) * tw + x] = uint8_t(ring_grey);
      }
    }
    for (int k : flips) {
      uint8_t &c = cells[size_t(f->bit_y[k] + start) * tw + f->bit_x[k] + start];
      c = c ? 0 : 255;
    }
    for (int y = 0; y < tw * kCell; ++y) {
      for (int x = 0; x < tw * kCell; ++x) pix_[size_t(kOrigin + y) * kSize + kOrigin + x] = cells[size_t(y / kCell) * tw + x / kCell];
    }
    im_.reset(new av::Image{pix_.data(), kSize, kSize, kSize});
  }

  const av::Image *image() { return im_.get(); }
  void Fill(int x0, int y0, int x1, int y1, uint8_t v) {
    for (int y = y0; y < y1; ++y) std::fill_n(pix_.begin() + size_t(y) * kSize + x0, x1 - x0, v);
  }
  // The corners of the square spanning cells [first, last) on both axes.
  static void Square(int first, int last, double corners[4][2]) {
    const double lo = kOrigin + first * kCell, hi = kOrigin + last * kCell;
    const double c[4][2] = {{lo, lo}, {hi, lo}, {hi, hi}, {lo, hi}};
    std::memcpy(corners, c, sizeof(c));
  }
  // The black border square: all but the quiet ring.
  void Border(double corners[4][2]) const {
    const int start = (f_->total_width - int(f_->width_at_border)) / 2;
    Square(start, f_->total_width - start, corners);
  }

 private:
  const av::Family *f_;
  std::vector<uint8_t> pix_;
  std::unique_ptr<av::Image> im_;
};

// Payload cells that touch cell `a`, nearest first.
std::vector<int> Neighbours(const av::Family *f, int a) {
  std::vector<int> out;
  for (int b = 0; b < int(f->nbits); ++b) {
    if (Adjacent(f, a, b)) out.push_back(b);
  }
  return out;
}

void TestPreRefineChecks() {
  Family fam("tag36h11");
  Detector det(fam.f);
  const av::DecodeSwitches on;
  av::DecodeSwitches grey_off = on;
  grey_off.grey_margin = false;

  TagScene tag(fam.f, 7);
  double border[4][2];
  tag.Border(border);
  CHECK(!tst::PreRefineRejects(det.cfg, 1, tag.image(), border, false, on));
  CHECK(!tst::PreRefineRejects(det.cfg, 1, tag.image(), border, false, grey_off));

  // A solid black square has the border of a tag but fewer white payload cells than any code.
  std::vector<uint8_t> black(size_t(TagScene::kSize) * TagScene::kSize, 255);
  for (int y = 48; y < 112; ++y) std::fill_n(black.begin() + y * TagScene::kSize + 48, 64, uint8_t{0});
  av::Image black_im = {black.data(), TagScene::kSize, TagScene::kSize, TagScene::kSize};
  const double square[4][2] = {{48, 48}, {112, 48}, {112, 112}, {48, 112}};
  CHECK(tst::PreRefineRejects(det.cfg, 1, &black_im, square, false, on));
  CHECK(tst::PreRefineRejects(det.cfg, 1, &black_im, square, false, grey_off));
  av::DecodeSwitches dark_off = on;
  dark_off.dark_reject = false;
  CHECK(!tst::PreRefineRejects(det.cfg, 1, &black_im, square, false, dark_off));

  // Quads over uniform noise: almost all fail the border or the payload check.
  std::mt19937 rng(7);
  std::vector<uint8_t> noise(size_t(TagScene::kSize) * TagScene::kSize);
  for (uint8_t &v : noise) v = uint8_t(rng() & 255);
  av::Image noise_im = {noise.data(), TagScene::kSize, TagScene::kSize, TagScene::kSize};
  int rejected = 0;
  for (int i = 0; i < 40; ++i) {
    const double x = 20 + (i % 8) * 8.0, y = 20 + (i / 8) * 8.0;
    const double quad[4][2] = {{x, y}, {x + 70, y}, {x + 70, y + 70}, {x, y + 70}};
    rejected += tst::PreRefineRejects(det.cfg, 1, &noise_im, quad, false, on);
  }
  std::printf("  noise quads rejected before refining: %d of 40\n", rejected);
  CHECK(rejected >= 20);

  // A grey ring around the tag makes its outline one cell too big; the grey margin retry covers it.
  TagScene grey(fam.f, 7, 128);
  double outline[4][2];
  TagScene::Square(0, fam.f->total_width, outline);
  CHECK(!tst::PreRefineRejects(det.cfg, 1, grey.image(), outline, false, on));
}

void TestRecoverySteps() {
  Family fam("tag36h11");
  Detector det(fam.f);
  const av::DecodeSwitches on;
  const int id = 7;

  // A decodable tag runs to the end and finds itself.
  TagScene tag(fam.f, id);
  double border[4][2];
  tag.Border(border);
  tst::StepResult r = tst::RunCandidateSteps(det.cfg, 1, tag.image(), border, false, on);
  CHECK(r.outcome == 3 && r.count == 1 && r.id == id && r.hamming == 0);

  // Grey quiet ring: the quad is the ring's outline; only the inner retry decodes it.
  TagScene grey(fam.f, id, 128);
  double outline[4][2];
  TagScene::Square(0, fam.f->total_width, outline);
  r = tst::RunCandidateSteps(det.cfg, 1, grey.image(), outline, false, on);
  CHECK(r.count == 1 && r.id == id);
  av::DecodeSwitches grey_off = on;
  grey_off.grey_margin = false;
  r = tst::RunCandidateSteps(det.cfg, 1, grey.image(), outline, false, grey_off);
  CHECK(r.count == 0);

  // Three touching payload cells wrong: only the third-bit match recovers the tag.
  std::vector<int> flips;
  for (int a = 0; a < int(fam.f->nbits) && flips.empty(); ++a) {
    const std::vector<int> n = Neighbours(fam.f, a);
    if (n.size() >= 2) flips = {a, n[0], n[1]};
  }
  TagScene damaged(fam.f, id, 255, flips);
  damaged.Border(border);
  r = tst::RunCandidateSteps(det.cfg, 1, damaged.image(), border, false, on);
  std::printf("  three touching bits wrong: count %d id %d hamming %d\n", r.count, r.id, r.hamming);
  CHECK(r.count == 1 && r.id == id && r.hamming == 3);
  av::DecodeSwitches third_off = on;
  third_off.third_bit = false;
  r = tst::RunCandidateSteps(det.cfg, 1, damaged.image(), border, false, third_off);
  CHECK(r.count == 0);

  // A dark line one cell above the tag puts the top side out; the side-one-out step moves it back.
  TagScene lined(fam.f, id);
  lined.Fill(48, 41, 112, 43, 0);
  const double out[4][2] = {{48, 41}, {112, 41}, {112, 112}, {48, 112}};
  av::DecodeSwitches side_off = on;
  side_off.side_one_out = false;
  r = tst::RunCandidateSteps(det.cfg, 1, lined.image(), out, false, side_off);
  CHECK(r.count == 1 && r.id == id && r.hamming == 2);
  CHECK_NEAR(r.corners[2][1], 41.0, 0.5);
  r = tst::RunCandidateSteps(det.cfg, 1, lined.image(), out, false, on);
  CHECK(r.count == 1 && r.id == id && r.hamming == 0);
  CHECK_NEAR(r.corners[2][1], 48.0, 0.5);

  // Three scattered wrong cells are not recovered.
  TagScene scattered(fam.f, id, 255, {0, 17, 33});
  scattered.Border(border);
  r = tst::RunCandidateSteps(det.cfg, 1, scattered.image(), border, false, on);
  CHECK(r.count == 0);
}

void TestFamilyLimits() {
  Family fam("tag16h5");
  Detector det(fam.f);
  const av::DecodeSwitches on;
  av::DecodeSwitches limits_off = on;
  limits_off.family_limits = false;
  TagScene one_wrong(fam.f, 3, 255, {5});
  double border[4][2];
  one_wrong.Border(border);
  // One corrected bit is more than tag16h5's codes can bear.
  tst::StepResult r = tst::RunCandidateSteps(det.cfg, 1, one_wrong.image(), border, false, limits_off);
  CHECK(r.count == 1 && r.id == 3 && r.hamming == 1);
  r = tst::RunCandidateSteps(det.cfg, 1, one_wrong.image(), border, false, on);
  CHECK(r.count == 0);
  TagScene exact(fam.f, 3);
  exact.Border(border);
  r = tst::RunCandidateSteps(det.cfg, 1, exact.image(), border, false, on);
  CHECK(r.count == 1 && r.id == 3 && r.hamming == 0);
}

// An image with row padding gives the same steps and corners as the packed one.
void TestStridedImage() {
  Family fam("tag36h11");
  Detector det(fam.f);
  const av::DecodeSwitches on;
  TagScene tag(fam.f, 7);
  double border[4][2];
  tag.Border(border);
  const av::Image *packed = tag.image();
  const int stride = packed->width + 40;
  std::vector<uint8_t> padded(size_t(stride) * packed->height, 77);
  for (int y = 0; y < packed->height; ++y) {
    std::memcpy(padded.data() + size_t(y) * stride, packed->data + size_t(y) * packed->stride, size_t(packed->width));
  }
  const av::Image strided = {padded.data(), packed->width, packed->height, stride};
  const tst::StepResult a = tst::RunCandidateSteps(det.cfg, 1, packed, border, false, on);
  const tst::StepResult b = tst::RunCandidateSteps(det.cfg, 1, &strided, border, false, on);
  CHECK(a.count == 1 && a.id == 7);
  CHECK(a.count == b.count && a.id == b.id && a.hamming == b.hamming);
  CHECK(std::memcmp(a.corners, b.corners, sizeof(a.corners)) == 0);
}

void TestSteps() {
  TestPreRefineChecks();
  TestRecoverySteps();
  TestFamilyLimits();
  TestStridedImage();
}

void TestPool() {
  av::WorkerPool pool(4);
  std::atomic<int> sum{0};
  pool.ParallelFor(100, [&](size_t i, unsigned) { sum += static_cast<int>(i); });
  CHECK(sum == 4950);

  bool threw = false;
  try {
    pool.ParallelFor(8, [&](size_t, unsigned) { pool.ParallelFor(2, [](size_t, unsigned) {}); });
  } catch (const std::logic_error &) {
    threw = true;
  }
  CHECK(threw);
  pool.ParallelFor(8, [&](size_t, unsigned) {});

  // Batches smaller than the pool: every item runs once, whichever workers wake.
  bool complete = true;
  for (size_t r = 0; r < 20000; ++r) {
    const size_t items = 2 + r % 3;
    std::atomic<size_t> seen{0};
    pool.ParallelFor(items, [&](size_t i, unsigned) { seen += i + 1; });
    complete = complete && seen == items * (items + 1) / 2;
  }
  CHECK(complete);

  // Two threads on one pool take turns and both finish.
  std::atomic<int> total{0};
  const auto work = [&] {
    for (int r = 0; r < 200; ++r) pool.ParallelFor(16, [&](size_t, unsigned) { ++total; });
  };
  std::thread a(work), b(work);
  a.join();
  b.join();
  CHECK(total == 2 * 200 * 16);
}

av::vk::DeviceCaps DiscreteCaps() {
  av::vk::DeviceCaps c;
  c.name = "discrete";
  c.type = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
  c.max_workgroup_invocations = 1024;
  c.max_shared_memory_bytes = 32768;
  c.has_8bit_storage = c.has_int64_atomics = c.has_conditional_rendering = c.has_device_coherent_memory = true;
  c.has_integer_dot_product = c.has_subgroup_ballot = c.has_subgroup_arithmetic = c.has_subgroup_shuffle = true;
  c.has_host_cached = true;
  c.subgroup_size = 64;
  c.wg1d = 256;
  c.wg2d_x = c.wg2d_y = 16;
  c.scan_wg = 1024;
  return c;
}

av::vk::DeviceCaps IntegratedCaps() {
  av::vk::DeviceCaps c = DiscreteCaps();
  c.name = "integrated";
  c.type = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
  c.has_conditional_rendering = c.has_device_coherent_memory = false;
  c.unified_memory = true;
  c.subgroup_size = 16;
  c.wg1d = 128;
  c.wg2d_x = c.wg2d_y = 8;
  return c;
}

std::string ReadWholeFile(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

// The resolved plan of each device class and variation, compared with tests/plan/<class>.txt
// (GPU_TRACE_UPDATE=1 rewrites the files).
void TestPlan(const char *golden_dir) {
  struct Case {
    const char *name;
    int decimation;
    void (*tweak)(av::vk::DeviceCaps &);
    std::vector<std::pair<const char *, const char *>> env;
    bool readback_direct = true;
  };
  const std::vector<Case> cases = {
      {"default_d2", 2, nullptr, {}},
      {"default_d1", 1, nullptr, {}},
      {"default_d4", 4, nullptr, {}},
      {"no_subgroup", 2, [](av::vk::DeviceCaps &c) { c.has_subgroup_ballot = c.has_subgroup_arithmetic = c.has_subgroup_shuffle = false; }, {}},
      {"no_int64_atomic", 2, [](av::vk::DeviceCaps &c) { c.has_int64_atomics = false; }, {}},
      {"no_subgroup_no_int64", 2, [](av::vk::DeviceCaps &c) { c.has_subgroup_ballot = c.has_subgroup_arithmetic = c.has_subgroup_shuffle = c.has_int64_atomics = false; }, {}},
      {"no_8bit", 2, [](av::vk::DeviceCaps &c) { c.has_8bit_storage = false; }, {}},
      {"no_conditional_rendering", 2, [](av::vk::DeviceCaps &c) { c.has_conditional_rendering = false; }, {}},
      {"box_decimate_off", 2, nullptr, {{"APRILTAG_VK_BOX_DECIMATE", "0"}}},
      {"cpu_decimate_off", 2, nullptr, {{"APRILTAG_VK_CPU_DECIMATE", "0"}}},
      {"cpu_threshold_on", 2, nullptr, {{"APRILTAG_VK_CPU_THRESHOLD", "1"}}},
      {"adaptive_floor_off", 2, nullptr, {{"APRILTAG_VK_ADAPTIVE_FLOOR", "0"}}},
      {"fused_threshold_off", 2, nullptr, {{"APRILTAG_VK_FUSED_THRESHOLD", "0"}}},
      {"uf_init_scan_off", 2, nullptr, {{"APRILTAG_VK_UF_INIT_SCAN", "0"}}},
      {"uf_verify", 2, nullptr, {{"APRILTAG_VK_UF_VERIFY", "1"}}},
      {"bit_runs_off", 2, nullptr, {{"APRILTAG_VK_BIT_RUNS", "0"}}},
      {"sparse_off", 2, nullptr, {{"APRILTAG_VK_SPARSE", "0"}}},
      {"merge_x4_on", 2, nullptr, {{"APRILTAG_VK_MERGE_X4", "1"}}},
      {"merge_band_16", 2, nullptr, {{"APRILTAG_VK_MERGE_BAND", "16"}}},
      {"lean_tail_0", 2, nullptr, {{"APRILTAG_VK_LEAN_TAIL", "0"}}},
      {"lean_tail_3", 2, nullptr, {{"APRILTAG_VK_LEAN_TAIL", "3"}}},
      {"fuse_submits_off", 2, nullptr, {{"APRILTAG_VK_FUSE_SUBMITS", "0"}}},
      {"no_host_cached_readback", 2, nullptr, {}, false},
      {"prerecord_off", 2, nullptr, {{"APRILTAG_VK_PRERECORD", "0"}}},
      {"sort_counting_off", 2, nullptr, {{"APRILTAG_VK_SORT_COUNTING", "0"}}},
      {"sort_counting_on", 2, nullptr, {{"APRILTAG_VK_SORT_COUNTING", "1"}}},
      {"sort_wg_128", 2, nullptr, {{"APRILTAG_VK_SORT_WG", "128"}, {"APRILTAG_VK_SORT_SPLIT", "512"}}},
      {"small_shared_memory", 2, [](av::vk::DeviceCaps &c) { c.max_shared_memory_bytes = 16384; }, {}},
  };
  for (size_t i = 0; i < av::kNumStages; ++i) {
    const av::StageDesc &d = av::StageInfo(static_cast<av::Stage>(i));
    CHECK(static_cast<size_t>(d.id) == i);
    CHECK(!d.bindings.empty());
  }
  const av::vk::DeviceCaps classes[2] = {DiscreteCaps(), IntegratedCaps()};
  const char *const names[2] = {"discrete", "integrated"};
  for (int k = 0; k < 2; ++k) {
    std::string text;
    for (const Case &cs : cases) {
      av::vk::DeviceCaps caps = classes[k];
      if (cs.tweak != nullptr) cs.tweak(caps);
      for (const auto &e : cs.env) SetEnv(e.first, e.second);
      const av::Options env = av::Options::FromEnvironment();
      av::DetectorConfig config;
      config.width = 640;
      config.height = 480;
      config.decimation = static_cast<uint32_t>(cs.decimation);
      av::PipelinePlan plan = av::ResolvePlan(caps, config, env);
      av::FinalisePlan(plan, caps, env, false, av::BufferOutcome{true, cs.readback_direct, cs.readback_direct, true, true});
      for (const auto &e : cs.env) SetEnv(e.first, nullptr);
      text += std::string("# ") + cs.name + "\n" + plan.Describe();
    }
    const std::string path = std::string(golden_dir) + "/" + names[k] + ".txt";
    if (std::getenv("GPU_TRACE_UPDATE") != nullptr) {
      std::ofstream(path, std::ios::binary) << text;
      continue;
    }
    const std::string want = ReadWholeFile(path);
    if (want != text) {
      std::printf("plan of the %s class differs from %s\n", names[k], path.c_str());
      std::istringstream a(want), b(text);
      std::string la, lb;
      for (int n = 1; std::getline(a, la) && std::getline(b, lb); ++n) {
        if (la != lb) {
          std::printf("  line %d: golden '%s' now '%s'\n", n, la.c_str(), lb.c_str());
          break;
        }
      }
    }
    CHECK(want == text);
  }
}

void TestDecimate() {
  std::mt19937 rng(7);
  const uint32_t sizes[][3] = {{96, 48, 2}, {64, 32, 4}, {60, 30, 3}, {200, 100, 2}, {200, 100, 4}, {100, 50, 5},
                               {46, 22, 2}, {52, 20, 4}, {8, 8, 8}, {640, 480, 2}, {640, 480, 4}, {1280, 720, 2}};
  for (const auto &s : sizes) {
    const uint32_t w = s[0], h = s[1], d = s[2];
    for (int pattern = 0; pattern < 3; ++pattern) {
      std::vector<uint8_t> src(size_t(w) * h);
      for (auto &v : src) v = pattern == 0 ? uint8_t(rng()) : pattern == 1 ? 255 : 0;
      const uint32_t dw = w / d, dh = h / d;
      for (int box = 0; box < 2; ++box) {
        std::vector<uint8_t> want(size_t(dw) * dh);
        for (uint32_t y = 0; y < dh; ++y) {
          for (uint32_t x = 0; x < dw; ++x) {
            uint32_t sum = 0;
            for (uint32_t j = 0; j < d; ++j) {
              for (uint32_t i = 0; i < d; ++i) sum += src[size_t(y * d + j) * w + x * d + i];
            }
            want[size_t(y) * dw + x] = box ? uint8_t((sum + d * d / 2) / (d * d)) : src[size_t(y * d) * w + x * d];
          }
        }
        std::vector<uint8_t> got(want.size(), 0xAA);
        av::CpuDecimate(src.data(), w, h, d, box != 0, false, got.data());
        CHECK(got == want);
        std::vector<uint32_t> wide(want.size(), 0xAAAAAAAAu);
        av::CpuDecimate(src.data(), w, h, d, box != 0, true, wide.data());
        bool same = true;
        for (size_t i = 0; i < want.size(); ++i) same = same && wide[i] == want[i];
        CHECK(same);
      }
    }
  }
}

// CpuThreshold against the shaders' steps written out pixel by pixel.
void TestThreshold() {
  std::mt19937 rng(11);
  av::WorkerPool pool(3);
  const uint32_t sizes[][3] = {{640, 480, 2}, {642, 474, 2}, {1280, 720, 2}, {132, 70, 2}, {1300, 508, 4}, {40, 24, 2}, {518, 262, 2}};
  for (const auto &s : sizes) {
    const uint32_t w = s[0], h = s[1], d = s[2], dw = w / d, dh = h / d, bw = (dw + 3) / 4, bh = (dh + 3) / 4;
    for (int round = 0; round < 12; ++round) {
      std::vector<uint8_t> src(size_t(w) * h);
      for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
          const int noise = int(rng() % 7), edge = (x / 37 + y / 23) % 5 == 0 ? 90 : 0;
          src[size_t(y) * w + x] = round % 4 == 0 ? uint8_t(rng()) : round % 4 == 1 ? uint8_t(100 + noise + edge) : round % 4 == 2 ? uint8_t(x > w / 2 ? 40 + edge + noise / 3 : 40) : 77;
        }
      }
      const uint32_t scale = round % 3 == 0 ? 0 : round % 3 == 1 ? 20 : 35, diff = round % 2 ? 5 : 20;
      std::vector<uint8_t> dec(size_t(dw) * dh), masks(size_t(dw + 15) / 16 * 4 * dh);
      av::CpuDecimate(src.data(), w, h, d, true, false, dec.data());
      std::vector<int> lo(size_t(bw) * bh, 255), hi(size_t(bw) * bh, 0), ranges;
      for (uint32_t y = 0; y < bh * 4; ++y) {
        for (uint32_t x = 0; x < bw * 4; ++x) {
          const int v = dec[size_t(std::min(y, dh - 1)) * dw + std::min(x, dw - 1)];
          const size_t b = size_t(y / 4) * bw + x / 4;
          lo[b] = std::min(lo[b], v);
          hi[b] = std::max(hi[b], v);
        }
      }
      const uint32_t step = std::max(1u, bw * bh / 2048u);
      for (size_t b = 0; b < lo.size(); b += step) ranges.push_back(hi[b] - lo[b]);
      std::sort(ranges.begin(), ranges.end());
      uint32_t floor = diff;
      if (scale != 0) floor = std::min(255u, std::max(diff, (uint32_t(ranges[(ranges.size() + 1) / 2 - 1]) * scale + 9) / 10));
      std::vector<uint32_t> cells;
      for (uint32_t by = 0; by < bh; ++by) {
        for (uint32_t bx = 0; bx < bw; ++bx) {
          int mn = 255, mx = 0;
          for (int j = std::max(0, int(by) - 1); j <= std::min(int(bh) - 1, int(by) + 1); ++j) {
            for (int i = std::max(0, int(bx) - 1); i <= std::min(int(bw) - 1, int(bx) + 1); ++i) {
              mn = std::min(mn, lo[size_t(j) * bw + i]);
              mx = std::max(mx, hi[size_t(j) * bw + i]);
            }
          }
          if (uint32_t(mx - mn) < floor) continue;
          const uint32_t cell = by * ((bw + 15) / 16) + bx / 16;
          if (cells.empty() || cells.back() != cell) cells.push_back(cell);
          for (uint32_t y = by * 4; y < std::min(by * 4 + 4, dh); ++y) {
            for (uint32_t x = bx * 4; x < std::min(bx * 4 + 4, dw); ++x) {
              masks[size_t(y) * ((dw + 15) / 16 * 4) + bx] |= uint8_t((dec[size_t(y) * dw + x] > mn + (mx - mn) / 2 ? 1 : 16) << (x & 3));
            }
          }
        }
      }
      av::CpuThreshold threshold({w, h, d, true, diff, scale});
      for (uint32_t bands : {1u, 6u}) {
        std::vector<uint8_t> got_dec(dec.size(), 0xAA), got_masks(masks.size(), 0xAA);
        std::vector<uint32_t> list(size_t(bw + 15) / 16 * bh, 0), args(3, 9);
        threshold.Run(src.data(), {got_dec.data(), got_masks.data(), list.data(), args.data()}, bands > 1 ? &pool : nullptr, bands);
        CHECK(got_dec == dec);
        CHECK(got_masks == masks);
        CHECK(args[0] == cells.size() && args[1] == (cells.empty() ? 0u : 1u) && args[2] == args[1]);
        list.resize(std::min<size_t>(args[0], list.size()));
        CHECK(list == cells);
      }
    }
  }
}

// The vector kernels of the refinement against their scalar forms.
void TestKernels() {
  std::mt19937 rng(20261223);
  constexpr int kW = 64, kH = 48, kStride = 70;
  std::vector<uint8_t> pixels(size_t(kStride) * kH);
  const av::Image im{pixels.data(), kW, kH, kStride};
  for (int round = 0; round < 400; ++round) {
    // Noise, few levels (ties) and steps of black and white.
    for (size_t i = 0; i < pixels.size(); ++i) {
      pixels[i] = round % 3 == 0 ? uint8_t(rng()) : round % 3 == 1 ? uint8_t(rng() % 3) : uint8_t(rng() % 5 ? 255 : 0);
    }
    const int n = 1 + int(rng() % 60);
    const double angle = double(rng() % 6283) / 1000.0, step = 0.01 * double(rng() % 100);
    const double nx = std::cos(angle), ny = std::sin(angle), x0 = double(rng() % 6400) / 100.0, y0 = double(rng() % 4800) / 100.0;
    const double u0 = -0.5 * step * n;
    std::vector<float> line(n);
    double value = 0;
    const auto at = [&](int m, double *out) {
      const double u = u0 + step * m;
      return av::geom::SampleEdge<double>(&im, x0 + u * nx, y0 + u * ny, out);
    };
    const double clear = 0.01;  // ends this close to the image's edge may round either way
    const auto within = [&](int m, double by) {
      const double u = u0 + step * m, x = x0 + u * nx, y = y0 + u * ny;
      return x >= 0.5 + by && x < kW - 0.5 - by && y >= 0.5 + by && y < kH - 0.5 - by;
    };
    const bool ok = av::geom::SampleLine(&im, float(x0), float(y0), float(u0), float(step), float(nx), float(ny), n, line.data());
    CHECK(!ok || (within(0, -clear) && within(n - 1, -clear)));
    CHECK(ok || !(within(0, clear) && within(n - 1, clear)));
    if (ok) {
      for (int m = 0; m < n; ++m) {
        if (at(m, &value)) CHECK(std::fabs(value - double(line[m])) < 0.05);
      }
    }
#if defined(VKAPRILTAG_LOBE_SIMD)
    for (int count = 2; count <= av::lobe::kMaxSimdDifferences; ++count) {
      const bool smooth = rng() % 2 != 0;
      const int sign = rng() % 2 ? 1 : -1, minimum = smooth ? 12 : 3;
      const int x = 1 + int(rng() % (kW - 17)), y = 1 + int(rng() % (kH - 26));
      const auto same = [&](bool a, const av::lobe::Lobe &p, bool b, const av::lobe::Lobe &q) {
        return a == b && (!a || (p.best == q.best && p.first == q.first && p.last == q.last && p.sum == q.sum && p.moment == q.moment));
      };
      const uint8_t *p = pixels.data() + y * kStride + x;
      av::lobe::V16 a, b;
      av::lobe::RowValues(p, kStride, smooth, &a, &b);
      av::lobe::Lobe want, got;
      const auto row = [&](int j) { return smooth ? 2 * p[j] + p[j - kStride] + p[j + kStride] : int(p[j]); };
      const bool row_want = av::lobe::FindScalar(row, count, sign, minimum, &want);
      CHECK(same(row_want, want, av::lobe::Find(a, b, count, sign, minimum, &got), got));
      int16_t columns[8][40] = {};
      const int rows = count + 1 + int(rng() % 8);
      av::lobe::ColumnValues(p, kStride, rows, smooth, columns);
      for (int k = 0; k < 8; ++k) {
        const int skip = rows - count - 1;
        const uint8_t *q = p + skip * kStride + k;
        const auto column = [&](int j) { const uint8_t *c = q + j * kStride; return smooth ? 2 * c[0] + c[-1] + c[1] : int(c[0]); };
        const bool column_want = av::lobe::FindScalar(column, count, sign, minimum, &want);
        const bool column_got = av::lobe::Find(av::lobe::Load(columns[k] + skip), av::lobe::Load(columns[k] + skip + 8), count, sign, minimum, &got);
        CHECK(same(column_want, want, column_got, got));
      }
    }
#endif
  }
}

}  // namespace

int main(int argc, char **argv) {
  const char *which = argc > 1 ? argv[1] : "all";
  const bool all = !std::strcmp(which, "all");
  bool ran = false;
  if (all || !std::strcmp(which, "decode")) TestDecode(), ran = true;
  if (all || !std::strcmp(which, "geometry")) TestGeometry(), ran = true;
  if (all || !std::strcmp(which, "geom")) TestGeom(), ran = true;
  if (all || !std::strcmp(which, "edges")) TestEdges(), ran = true;
  if (all || !std::strcmp(which, "polish")) TestPolish(), ran = true;
  if (all || !std::strcmp(which, "quadfit")) TestQuadFit(), ran = true;
  if (all || !std::strcmp(which, "quadfit32")) TestQuadFitF32(), ran = true;
  if (all || !std::strcmp(which, "options")) TestOptions(), ran = true;
  if (all || !std::strcmp(which, "steps")) TestSteps(), ran = true;
  if (all || !std::strcmp(which, "pool")) TestPool(), ran = true;
  if (all || !std::strcmp(which, "decimate")) TestDecimate(), ran = true;
  if (all || !std::strcmp(which, "threshold")) TestThreshold(), ran = true;
  if (all || !std::strcmp(which, "kernels")) TestKernels(), ran = true;
  if (!std::strcmp(which, "plan")) TestPlan(argc > 2 ? argv[2] : "tests/plan"), ran = true;
  if (!ran) {
    std::printf("unknown test group %s\n", which);
    return 2;
  }
  if (testcheck::Failures() != 0) {
    std::printf("%d check(s) failed\n", testcheck::Failures());
    return 1;
  }
  std::printf("ok\n");
  return 0;
}
