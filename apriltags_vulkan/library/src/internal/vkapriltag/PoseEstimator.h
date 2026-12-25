#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "vkapriltag/Detection.h"
#include "vkapriltag/Pose.h"
#include "vkapriltag/common/WorkerPool.h"

namespace vkat {

// Estimates tag poses from detections with a pinhole camera (libapriltag's method); lens distortion is not modelled.
class PoseEstimator {
 public:
  // Iteration cap (libapriltag uses 50).
  static constexpr int kDefaultIterations = 50;

  // Orthogonal iteration stops when both the relative translation change and the largest
  // elementwise rotation change fall below this; 0 disables early exit and always runs the full
  // iteration count.
  static constexpr double kDefaultConvergenceTol = 1e-8;

  // Makes an estimator for one camera and tag size. Throws std::invalid_argument unless TagSize, fx and fy are finite
  // and positive and cx, cy finite.
  // Intrinsics: the camera, in pixels.
  // TagSize: width of the square whose corners are Detection::p (the black border), in the unit the poses are wanted in
  // (libapriltag: metres).
  // CpuThreads: total parallelism of EstimateAll() (0 = hardware_concurrency).
  // ConvergenceTol: the early-exit threshold, see kDefaultConvergenceTol; 0 or less disables it.
  // pPool: used instead of a pool of its own (CpuThreads is then ignored); null makes one.
  PoseEstimator(CameraIntrinsics Intrinsics, double TagSize, uint32_t CpuThreads = 0,
                double ConvergenceTol = kDefaultConvergenceTol, std::shared_ptr<WorkerPool> pPool = nullptr);

  PoseEstimator(const PoseEstimator &) = delete;
  PoseEstimator &operator=(const PoseEstimator &) = delete;

  // Returns the initial estimate from the homography (libapriltag's estimate_pose_for_tag_homography); not `Valid` if
  // the homography is degenerate. `Error` and `Iterations` are left 0.
  // H: the tag's homography, row-major like Detection::H.
  TagPose EstimateSeed(const double H[3][3]) const;

  // Returns both candidate solutions, unranked (libapriltag's estimate_tag_pose_orthogonal_iteration).
  // Corners: the four corners in pixels, in the order of Detection::p.
  // H: the tag's homography, as Detection::H.
  // Iterations: most orthogonal iteration steps per solution.
  TagPosePair EstimateBoth(const double Corners[4][2], const double H[3][3],
                           int Iterations = kDefaultIterations) const;

  // Returns the candidate with the lower error (libapriltag's estimate_tag_pose); not `Valid` if none was found.
  // Corners: the four corners in pixels, in the order of Detection::p.
  // H: the tag's homography, as Detection::H.
  TagPose Estimate(const double Corners[4][2], const double H[3][3]) const;

  // Estimates the pose of every detection in parallel.
  // Detections: the tags (a DetectionList converts).
  // Out: resized to match and filled in input order.
  void EstimateAll(std::span<const Detection> Detections, std::vector<TagPose> &Out) const;

  // Returns the camera intrinsics, in pixels; the reference lasts as long as the estimator.
  const CameraIntrinsics &GetIntrinsics() const { return m_Intrinsics; }

  // Returns the tag size.
  double GetTagSize() const { return m_TagSize; }

  // Returns the early-exit threshold; 0 if disabled.
  double GetConvergenceTol() const { return m_ConvergenceTol; }

  // Returns the number of threads EstimateAll() uses.
  unsigned GetThreads() const { return m_pPool->GetThreads(); }

 private:
  CameraIntrinsics m_Intrinsics;
  double m_TagSize = 0.0;
  double m_ConvergenceTol = kDefaultConvergenceTol;
  std::shared_ptr<WorkerPool> m_pPool;
};

}  // namespace vkat
