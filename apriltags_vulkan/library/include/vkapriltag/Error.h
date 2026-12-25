#pragma once

#include <stdexcept>
#include <string>

namespace vkat {

enum class ErrorCode {
  kInvalidArgument,  // an option or an argument is out of range
  kUnsupported,      // the combination of options or the device cannot do it
  kDevice,           // Vulkan or the driver failed
  kRuntime,          // anything else
};

// Every failure the library reports.
class Error : public std::runtime_error {
 public:
  // Makes an error with a code and a text; what() returns the text.
  // Code: the kind of failure.
  // Message: what went wrong, for a person to read.
  Error(ErrorCode Code, const std::string &Message) : std::runtime_error(Message), m_Code(Code) {}

  // Returns the kind of failure.
  ErrorCode GetCode() const { return m_Code; }

 private:
  ErrorCode m_Code;
};

}  // namespace vkat
