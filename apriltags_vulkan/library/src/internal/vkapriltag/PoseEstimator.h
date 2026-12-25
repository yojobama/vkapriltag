#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "vkapriltag/Detection.h"
#include "vkapriltag/Pose.h"
#include "vkapriltag/common/WorkerPool.h"

namespace vkat {

// Pinhole camera intrinsics in pixels; lens distortion is not modelled.
class PoseEstimator {
 public:
  // Iteration cap (libapriltag uses 50).
  static constexpr int kDefaultIterations = 50;

  // Orthogonal iteration stops when both the relative translation change and the largest
  // elementwise rotation change fall below this; 0 disables early exit and always runs the full
  // iteration count.
  static constexpr double kDefaultConvergenceTol = 1e-8;

  // `tagsize` is the full width of the tag's black border in metres, as in libapriltag. Throws
  // std::invalid_argument unless tagsize, fx and fy are finite and positive and cx, cy finite.
  //
  // `CpuThreads` is the total parallelism for EstimateAll (0 = hardware_concurrency).
  // `convergence_tol` is the early-exit threshold above. `pPool`, if given, is
  // used instead of a pool of its own (`CpuThreads` is then ignored).
  PoseEstimator(CameraIntrinsics Intrinsics, double TagSize, uint32_t CpuThreads = 0,
                double ConvergenceTol = kDefaultConvergenceTol, std::shared_ptr<WorkerPool> pPool = nullptr);

  PoseEstimator(const PoseEstimator &) = delete;
  PoseEstimator &operator=(const PoseEstimator &) = delete;

  // The homography-based initial estimate (libapriltag's estimate_pose_for_tag_homography).
  TagPose EstimateSeed(const double H[3][3]) const;

  // Both candidate solutions, unranked (libapriltag's estimate_tag_pose_orthogonal_iteration).
  TagPosePair EstimateBoth(const double Corners[4][2], const double H[3][3],
                           int Iterations = kDefaultIterations) const;

  // The lower-error candidate (libapriltag's estimate_tag_pose).
  TagPose Estimate(const double Corners[4][2], const double H[3][3]) const;

  // Estimates every detection in parallel (a DetectionList converts); results are in input order.
  void EstimateAll(std::span<const Detection> Detections, std::vector<TagPose> &Out) const;

  const CameraIntrinsics &GetIntrinsics() const { return m_Intrinsics; }
  double GetTagSize() const { return m_TagSize; }
  double GetConvergenceTol() const { return m_ConvergenceTol; }
  unsigned GetThreads() const { return m_pPool->GetThreads(); }

 private:
  CameraIntrinsics m_Intrinsics;
  double m_TagSize = 0.0;
  double m_ConvergenceTol = kDefaultConvergenceTol;
  std::shared_ptr<WorkerPool> m_pPool;
};

}  // namespace vkat
