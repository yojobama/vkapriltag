#pragma once

#include <stdexcept>

namespace apriltag_vulkan {

// Vulkan or the driver failed; the public interface reports it as ErrorCode::kDevice.
class DeviceError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// The device or the platform cannot do what was asked; reported as ErrorCode::kUnsupported.
class UnsupportedError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

}  // namespace apriltag_vulkan
