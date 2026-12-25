#include "vkapriltag/Pose.h"

#include <cmath>

#include "OwnDecode.h"
#include "vkapriltag/PoseSolver.h"
#include "vkapriltag/common/WorkerPool.h"

namespace vkat {
namespace {

// A point pushed through the lens model, at focal length 1, with the model's derivatives there.
struct LensPoint {
  double x, y;
  double dxdx, dxdy, dydx, dydy;
  double Denominator;  // of the radial factor; the model holds only where it is positive

  // Returns the determinant of the derivatives; the model folds over where it is not positive.
  double Det() const { return dxdx * dydy - dxdy * dydx; }
};

// Applies the lens model to a point.
// d: the coefficients.
// x: the undistorted point.
// y: the undistorted point.
LensPoint Distort(const LensDistortion &d, double x, double y) {
  const double r2 = x * x + y * y;
  const double Num = 1.0 + r2 * (d.k1 + r2 * (d.k2 + r2 * d.k3));
  const double Den = 1.0 + r2 * (d.k4 + r2 * (d.k5 + r2 * d.k6));
  const double Radial = Num / Den;
  // Derivative of the radial factor by r2.
  const double DNum = d.k1 + r2 * (2.0 * d.k2 + r2 * 3.0 * d.k3);
  const double DDen = d.k4 + r2 * (2.0 * d.k5 + r2 * 3.0 * d.k6);
  const double DRadial = (DNum - Radial * DDen) / Den;
  LensPoint Out;
  Out.x = x * Radial + 2.0 * d.p1 * x * y + d.p2 * (r2 + 2.0 * x * x);
  Out.y = y * Radial + d.p1 * (r2 + 2.0 * y * y) + 2.0 * d.p2 * x * y;
  Out.dxdx = Radial + 2.0 * x * x * DRadial + 2.0 * d.p1 * y + 6.0 * d.p2 * x;
  Out.dxdy = 2.0 * x * y * DRadial + 2.0 * d.p1 * x + 2.0 * d.p2 * y;
  Out.dydx = Out.dxdy;
  Out.dydy = Radial + 2.0 * y * y * DRadial + 6.0 * d.p1 * y + 2.0 * d.p2 * x;
  Out.Denominator = Den;
  return Out;
}

// Returns how far from the axis the radial part of the lens model keeps growing. Beyond that it folds back, so two
// points of the scene would share a pixel.
// d: the coefficients.
double ValidRadius(const LensDistortion &d) {
  LensDistortion Radial = d;
  Radial.p1 = Radial.p2 = 0.0;
  constexpr double kStep = 0.01;
  constexpr int kSteps = 2000;  // up to 87 degrees from the axis
  for (int i = 1; i <= kSteps; ++i) {
    const LensPoint p = Distort(Radial, i * kStep, 0.0);
    if (!(p.Denominator > 0.0) || !(p.dxdx > 0.0) || !(p.dydy > 0.0)) return (i - 1) * kStep;
  }
  return kSteps * kStep;
}

}  // namespace

TagPoseEstimate RankPoses(const TagPosePair &Pair) {
  TagPoseEstimate Out;
  if (!Pair.Solution1.Valid) return Out;
  // As libapriltag, solution 1 wins ties.
  const bool Second = Pair.Solution2.Valid && Pair.Solution2.Error < Pair.Solution1.Error;
  Out.BestPose = Second ? Pair.Solution2 : Pair.Solution1;
  if (!Pair.Solution2.Valid) return Out;

  // The search for a second pose can end at the first one again, which is then the only one.
  double Trace = 0.0;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) Trace += Pair.Solution1.R[i][j] * Pair.Solution2.R[i][j];
  if (3.0 - Trace < kSamePoseTrace) return Out;

  Out.AltPose = Second ? Pair.Solution1 : Pair.Solution2;
  // The larger error is zero only if both are: equally good, and not to be divided.
  Out.PoseAmbiguity = Out.AltPose.Error > 0.0 ? Out.BestPose.Error / Out.AltPose.Error : 1.0;
  return Out;
}

void EstimatePoses(const PoseEstimator &Estimator, WorkerPool &Pool, std::span<const Detection> Detections,
                   std::vector<TagPoseEstimate> &Out) {
  Out.assign(Detections.size(), TagPoseEstimate{});
  // Each entry is written by exactly one task, in input order.
  Pool.ParallelFor(Detections.size(), [&](size_t i, unsigned /*slot*/) { Out[i] = Estimator.Estimate(Detections[i]); });
}

PoseEstimator::PoseEstimator(const CameraIntrinsics &Intrinsics, double TagSize)
    : m_Intrinsics(Intrinsics), m_TagSize(TagSize) {
  const auto Positive = [](double v) { return std::isfinite(v) && v > 0.0; };
  if (!Positive(TagSize) || !Positive(Intrinsics.fx) || !Positive(Intrinsics.fy) || !std::isfinite(Intrinsics.cx) ||
      !std::isfinite(Intrinsics.cy)) {
    throw Error(ErrorCode::kInvalidArgument, "TagSize, fx and fy must be finite and positive, cx and cy finite");
  }
  const LensDistortion &d = Intrinsics.Distortion;
  for (const double k : {d.k1, d.k2, d.p1, d.p2, d.k3, d.k4, d.k5, d.k6}) {
    if (!std::isfinite(k)) throw Error(ErrorCode::kInvalidArgument, "the distortion coefficients must be finite");
    if (k != 0.0) m_HasDistortion = true;
  }
  if (m_HasDistortion) m_MaxRadius = ValidRadius(d);
}

bool PoseEstimator::Undistort(const double Pixel[2], double Out[2]) const {
  const double xd = (Pixel[0] - m_Intrinsics.cx) / m_Intrinsics.fx;
  const double yd = (Pixel[1] - m_Intrinsics.cy) / m_Intrinsics.fy;
  const double rd = std::sqrt(xd * xd + yd * yd);
  if (!std::isfinite(rd)) return false;

  // Newton's method; a step is halved until it stays where the model holds and brings the point closer.
  constexpr double kTolerance = 1e-12;  // at focal length 1: far below a millionth of a pixel
  constexpr int kMaxSteps = 50;
  constexpr int kMaxHalvings = 30;
  const double Start = rd > 0.5 * m_MaxRadius ? 0.5 * m_MaxRadius / rd : 1.0;
  double x = xd * Start, y = yd * Start;
  LensPoint At = Distort(m_Intrinsics.Distortion, x, y);
  double ex = At.x - xd, ey = At.y - yd;
  double Residual = std::sqrt(ex * ex + ey * ey);
  for (int Step = 0; Step < kMaxSteps && Residual > kTolerance; ++Step) {
    const double Det = At.Det();
    if (!(Det > 0.0)) return false;
    double dx = (At.dydy * ex - At.dxdy * ey) / Det;
    double dy = (At.dxdx * ey - At.dydx * ex) / Det;
    bool Closer = false;
    for (int Halving = 0; Halving < kMaxHalvings && !Closer; ++Halving, dx *= 0.5, dy *= 0.5) {
      const double nx = x - dx, ny = y - dy;
      if (!(nx * nx + ny * ny <= m_MaxRadius * m_MaxRadius)) continue;
      const LensPoint Next = Distort(m_Intrinsics.Distortion, nx, ny);
      const double fx = Next.x - xd, fy = Next.y - yd;
      const double NextResidual = std::sqrt(fx * fx + fy * fy);
      if (!(NextResidual < Residual)) continue;
      x = nx, y = ny, At = Next, ex = fx, ey = fy, Residual = NextResidual;
      Closer = true;
    }
    if (!Closer) return false;
  }
  if (!(Residual <= kTolerance) || !(At.Det() > 0.0)) return false;
  Out[0] = m_Intrinsics.fx * x + m_Intrinsics.cx;
  Out[1] = m_Intrinsics.fy * y + m_Intrinsics.cy;
  return true;
}

TagPoseEstimate PoseEstimator::Estimate(const Detection &Tag) const {
  // The homography of a distorted image does not describe the undistorted corners.
  if (m_HasDistortion) return Estimate(Tag.p);
  double H[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) H[i][j] = Tag.H[i * 3 + j];
  return RankPoses(PoseSolver(m_Intrinsics, m_TagSize).EstimateBoth(Tag.p, H));
}

TagPoseEstimate PoseEstimator::Estimate(const double Corners[4][2]) const {
  double Straight[4][2];
  float Quad[4][2];
  for (int i = 0; i < 4; ++i) {
    if (!std::isfinite(Corners[i][0]) || !std::isfinite(Corners[i][1])) return TagPoseEstimate();
    if (!m_HasDistortion) {
      Straight[i][0] = Corners[i][0];
      Straight[i][1] = Corners[i][1];
    } else if (!Undistort(Corners[i], Straight[i])) {
      return TagPoseEstimate();
    }
    // ComputeHomography() takes the corners in the opposite order.
    Quad[3 - i][0] = static_cast<float>(Straight[i][0]);
    Quad[3 - i][1] = static_cast<float>(Straight[i][1]);
  }
  own::Homography Seed;
  if (!own::ComputeHomography(Quad, &Seed)) return TagPoseEstimate();
  double H[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) H[i][j] = Seed.h[i * 3 + j];
  return RankPoses(PoseSolver(m_Intrinsics, m_TagSize).EstimateBoth(Straight, H));
}

}  // namespace vkat
