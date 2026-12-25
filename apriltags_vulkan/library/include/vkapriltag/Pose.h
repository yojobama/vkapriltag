#pragma once

namespace vkat {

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
  double Error = 0.0;  // object-space error of the solution
  bool Valid = false;
  int Iterations = 0;
};

// The two poses that can explain the four corners of one flat tag; seen from far away or straight on they are hard to
// tell apart. `Result::poses` holds the one with the smaller error. `Valid` is false for a solution that does not exist.
struct TagPosePair {
  TagPose Solution1;  // found from the detection's homography
  TagPose Solution2;  // the other local minimum
};

}  // namespace vkat
