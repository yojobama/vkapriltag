#pragma once

#include <span>
#include <vector>

#include "vkapriltag/Pose.h"

namespace vkat {

class WorkerPool;

// Both candidate solutions of one tag, unranked. `Valid` is false for a solution that does not exist.
struct TagPosePair {
  TagPose Solution1;  // found from the homography
  TagPose Solution2;  // the other local minimum
};

// Two rotations with 3 - trace(R1' * R2) below this are the same pose: about 0.06 degrees apart.
inline constexpr double kSamePoseTrace = 1e-6;

// Ranks the two solutions by their errors and works out the ambiguity. Solution 1 wins a tie; a second solution equal to
// the first is dropped.
// Pair: the solutions.
TagPoseEstimate RankPoses(const TagPosePair &Pair);

// Estimates the poses of all detections in parallel.
// Estimator: the camera and tag size.
// Pool: the threads to use.
// Detections: the tags (a DetectionList converts).
// Out: resized to match and filled in input order.
void EstimatePoses(const PoseEstimator &Estimator, WorkerPool &Pool, std::span<const Detection> Detections,
                   std::vector<TagPoseEstimate> &Out);

// Solves for a tag's pose with a pinhole camera (libapriltag's method). PoseEstimator is the public interface to it and
// takes care of lens distortion, which this class ignores.
class PoseSolver {
 public:
  // Iteration cap (libapriltag uses 50).
  static constexpr int kDefaultIterations = 50;

  // Orthogonal iteration stops when both the relative translation change and the largest
  // elementwise rotation change fall below this; 0 disables early exit and always runs the full
  // iteration count.
  static constexpr double kDefaultConvergenceTol = 1e-8;

  // Makes a solver for one camera and tag size. Throws std::invalid_argument unless TagSize, fx and fy are finite
  // and positive and cx, cy finite.
  // Intrinsics: the camera, in pixels.
  // TagSize: width of the square whose corners are Detection::p (the black border), in the unit the poses are wanted in
  // (libapriltag: metres).
  // ConvergenceTol: the early-exit threshold, see kDefaultConvergenceTol; 0 or less disables it.
  PoseSolver(const CameraIntrinsics &Intrinsics, double TagSize, double ConvergenceTol = kDefaultConvergenceTol);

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

  // Returns the early-exit threshold; 0 if disabled.
  double GetConvergenceTol() const { return m_ConvergenceTol; }

 private:
  CameraIntrinsics m_Intrinsics;
  double m_TagSize = 0.0;
  double m_ConvergenceTol = kDefaultConvergenceTol;
};

}  // namespace vkat
