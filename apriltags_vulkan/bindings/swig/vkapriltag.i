// SWIG interface of the public Detector (include/vkapriltag/Detector.h): Python is built and tested, Java and C#
// are generated from the same file.
%module vkapriltag

%{
#include "vkapriltag/Detector.h"
%}

%include <stdint.i>
%include <std_string.i>
%include <std_vector.i>
%include <std_shared_ptr.i>
%include <exception.i>

// Every library error becomes the target language's closest exception.
%exception {
  try {
    $action
  } catch (const vkat::Error &e) {
    switch (e.GetCode()) {
      case vkat::ErrorCode::kInvalidArgument: SWIG_exception(SWIG_ValueError, e.what());
      case vkat::ErrorCode::kDevice: SWIG_exception(SWIG_IOError, e.what());
      default: SWIG_exception(SWIG_RuntimeError, e.what());
    }
  } catch (const std::exception &e) {
    SWIG_exception(SWIG_RuntimeError, e.what());
  }
}

%shared_ptr(vkat::Device)

// Raw pointers, internals and fixed arrays are reached through the accessors below instead.
%ignore vkat::Family;
%ignore vkat::Error;
%ignore vkat::Detection::pFamily;
%ignore vkat::Detection::H;
%ignore vkat::Detection::c;
%ignore vkat::Detection::p;
%ignore vkat::TagPose::R;
%ignore vkat::TagPose::t;
%ignore vkat::PoseEstimator::Estimate(const double[4][2]) const;
%ignore vkat::Device::GetImpl;
%ignore vkat::Device::Impl;
%ignore vkat::Detector::Impl;
%ignore vkat::Detector::Detect;
%ignore vkat::Detector::DetectCopy;
%ignore vkat::Detector::ImportHostFrame;
%ignore vkat::Detector::ImportDmaBufFrame;

// A result's members are copied out, so they stay valid after the result itself is dropped.
%naturalvar vkat::Result::Detections;
%naturalvar vkat::Result::Poses;
%naturalvar vkat::Result::FrameTiming;

%template(StringVector) std::vector<std::string>;
%template(DeviceInfoVector) std::vector<vkat::DeviceInfo>;
%template(LevelVector) std::vector<vkat::Level>;
%template(DetectionVector) std::vector<vkat::Detection>;
%template(PoseVector) std::vector<vkat::TagPoseEstimate>;
%template(ByteVector) std::vector<uint8_t>;
%template(DoubleVector) std::vector<double>;

%extend vkat::Detection {
  // The tag family's name.
  std::string GetFamilyName() const { return $self->pFamily != nullptr ? $self->pFamily->pName : std::string(); }
  // The centre in pixels.
  double GetCentreX() const { return $self->c[0]; }
  double GetCentreY() const { return $self->c[1]; }
  // Corner i (0 to 3) in pixels.
  double GetCornerX(int i) const { return $self->p[i & 3][0]; }
  double GetCornerY(int i) const { return $self->p[i & 3][1]; }
  // Element i (0 to 8, row-major) of the homography from tag coordinates to the image.
  double GetHomography(int i) const { return $self->H[i % 9]; }
}

%extend vkat::TagPose {
  // Element (i, j) of the rotation and element i of the translation.
  double GetRotation(int i, int j) const { return $self->R[i % 3][j % 3]; }
  double GetTranslation(int i) const { return $self->t[i % 3]; }
}

%extend vkat::PoseEstimator {
  // Estimates the poses of a tag from 8 numbers: x and y of its four corners, in the order of GetCornerX(0) to (3).
  vkat::TagPoseEstimate EstimateCorners(const std::vector<double> &Corners) const {
    if (Corners.size() != 8) throw vkat::Error(vkat::ErrorCode::kInvalidArgument, "8 numbers are needed: x and y of 4 corners");
    double p[4][2];
    for (int i = 0; i < 8; ++i) p[i / 2][i % 2] = Corners[i];
    return $self->Estimate(p);
  }
}

%extend vkat::Detector {
  // Detects the tags of a frame given as a list of bytes (width * height of them, or rows `Stride` bytes apart).
  // The result is a copy that stays valid.
  vkat::Result DetectBytes(const std::vector<uint8_t> &Frame, size_t Stride = 0) {
    const size_t Row = Stride != 0 ? Stride : $self->GetWidth();
    if (Frame.size() < (static_cast<size_t>($self->GetHeight()) - 1) * Row + $self->GetWidth()) {
      throw vkat::Error(vkat::ErrorCode::kInvalidArgument, "the frame is smaller than width * height");
    }
    return $self->DetectCopy(Frame.data(), Stride);
  }
#ifdef SWIGPYTHON
  // Detects the tags of any contiguous buffer (bytes, bytearray, memoryview, a numpy array). Only pipelined
  // mode copies the frame, so the buffer may be reused at once.
  vkat::Result DetectBuffer(const uint8_t *pData, size_t Length, size_t Stride = 0) {
    const size_t Row = Stride != 0 ? Stride : $self->GetWidth();
    if (Length < (static_cast<size_t>($self->GetHeight()) - 1) * Row + $self->GetWidth()) {
      throw vkat::Error(vkat::ErrorCode::kInvalidArgument, "the frame is smaller than width * height");
    }
    return $self->DetectCopy(pData, Stride);
  }
#endif
}

#ifdef SWIGPYTHON
%typemap(in) (const uint8_t *pData, size_t Length) (Py_buffer View) {
  if (PyObject_GetBuffer($input, &View, PyBUF_C_CONTIGUOUS) != 0) {
    SWIG_exception_fail(SWIG_TypeError, "a contiguous buffer (bytes, bytearray, memoryview or numpy array) is expected");
  }
  $1 = ($1_ltype)View.buf;
  $2 = static_cast<size_t>(View.len);
}
%typecheck(SWIG_TYPECHECK_POINTER) (const uint8_t *pData, size_t Length) {
  $1 = PyObject_CheckBuffer($input) ? 1 : 0;
}
%typemap(freearg) (const uint8_t *pData, size_t Length) {
  PyBuffer_Release(&View$argnum);
}
#endif

%include "vkapriltag/Version.h"
%include "vkapriltag/Error.h"
%include "vkapriltag/Detection.h"
%include "vkapriltag/Pose.h"
%include "vkapriltag/Detector.h"
