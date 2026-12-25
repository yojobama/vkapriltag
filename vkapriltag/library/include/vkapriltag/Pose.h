#pragma once

#include "vkapriltag/Detection.h"
#include "vkapriltag/Error.h"

namespace vkat {

// Lens distortion in OpenCV's standard model, with the coefficients cv::calibrateCamera gives (in its order: k1, k2, p1,
// p2, k3, k4, k5, k6; leave the ones it does not give at zero). All zero means none. Fisheye calibrations use another
// model and do not fit here.
struct LensDistortion {
  double k1 = 0.0;
  double k2 = 0.0;
  double p1 = 0.0;
  double p2 = 0.0;
  double k3 = 0.0;
  double k4 = 0.0;
  double k5 = 0.0;
  double k6 = 0.0;
};

// Camera intrinsics in pixels: focal lengths fx, fy and principal point cx, cy, for the size of the frames given to the
// detector. The centre of the image's first pixel is (0.5, 0.5) here, as in Detection, but (0, 0) in OpenCV: add 0.5 to
// cx and cy of an OpenCV calibration.
struct CameraIntrinsics {
  double fx = 0.0;
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;
  LensDistortion Distortion;
};

// A tag's pose in the camera frame (x right, y down, z forward): tag points p map to R * p + t, in the unit of the tag
// size.
struct TagPose {
  double R[3][3] = {};
  double t[3] = {};
  double Error = 0.0;  // sum of the four corners' squared object-space distances, in that unit squared
  bool Valid = false;
  int Iterations = 0;  // orthogonal iteration steps run
};

// The poses that can explain the four corners of one flat tag. Often there are two, and for a tag that is small, far away
// or seen nearly straight on they fit almost equally well.
//
// With `PoseAmbiguity` near 1, noise decides which of them is `BestPose`, and that can change from frame to frame. Compare
// both with the previous pose or another sensor then, rather than relying on `BestPose`.
struct TagPoseEstimate {
  TagPose BestPose;  // the one with the smaller error; not `Valid` if no pose was found
  TagPose AltPose;   // the other one; not `Valid` if there is only one

  // BestPose.Error / AltPose.Error, always from 0 to 1: near 0 `BestPose` is clearly the right one, at 1 both fit equally
  // well. 0 if there is no `AltPose`. The errors are squared object-space distances, so limits chosen for a ratio of
  // reprojection errors do not carry over.
  double PoseAmbiguity = 0.0;
};

// Estimates the poses of tags from their corners, which may come from any detector. It uses the CPU only and needs no
// Vulkan device. Several threads may use one estimator at once.
class PoseEstimator {
 public:
  // Makes an estimator for one camera and tag size. Throws Error (kInvalidArgument) unless TagSize, fx and fy are finite
  // and positive and all other values finite.
  // Intrinsics: the camera, with its lens distortion if it has any.
  // TagSize: width of the square whose corners are Detection::p (the black border), in the unit the poses are wanted in.
  PoseEstimator(const CameraIntrinsics &Intrinsics, double TagSize);

  // Returns the poses of a detected tag. They are not `Valid` if the tag is degenerate or a corner lies where the lens
  // model does not hold.
  // Tag: the detection; its corners and homography are used.
  TagPoseEstimate Estimate(const Detection &Tag) const;

  // Returns the poses of a tag from its corners alone, otherwise as above.
  // Corners: x and y of the four corners in pixels, in the order of Detection::p.
  TagPoseEstimate Estimate(const double Corners[4][2]) const;

 private:
  // Converts a point of the image to where a lens without distortion would put it. Returns false if the lens model has no
  // valid solution there.
  // Pixel: x and y in pixels.
  // Out: receives the converted x and y, in pixels.
  bool Undistort(const double Pixel[2], double Out[2]) const;

  CameraIntrinsics m_Intrinsics;
  double m_TagSize = 0.0;
  bool m_HasDistortion = false;
  double m_MaxRadius = 0.0;  // the lens model holds up to this distance from the axis, at focal length 1
};

}  // namespace vkat
