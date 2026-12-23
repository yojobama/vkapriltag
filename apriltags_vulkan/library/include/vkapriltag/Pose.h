#pragma once

namespace apriltag_vulkan {

// Pinhole camera intrinsics in pixels.
struct CameraIntrinsics {
  double fx = 0.0;
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;
};

// A tag's pose in the camera frame: tag points p map to R * p + t, in the unit of the tag size.
struct TagPose {
  double R[3][3] = {};
  double t[3] = {};
  double error = 0.0;  // object-space error of the solution
  bool valid = false;
  int iterations = 0;
};

// The two poses that can explain the four corners of one flat tag; seen from far away or straight on they are hard to
// tell apart. `Result::poses` holds the one with the smaller error. `valid` is false for a solution that does not exist.
struct TagPosePair {
  TagPose solution1;  // found from the detection's homography
  TagPose solution2;  // the other local minimum
};

}  // namespace apriltag_vulkan
