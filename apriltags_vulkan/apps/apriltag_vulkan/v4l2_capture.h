#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vkat {

// Minimal V4L2 mmap-mode capture device requesting a YUYV stream and exposing only the luma plane.
class V4l2Capture {
 public:
  V4l2Capture(const std::string &Device, uint32_t Width, uint32_t Height);
  ~V4l2Capture();

  V4l2Capture(const V4l2Capture &) = delete;
  V4l2Capture &operator=(const V4l2Capture &) = delete;

  uint32_t GetWidth() const { return m_Width; }
  uint32_t GetHeight() const { return m_Height; }

  // Waits up to `TimeoutMs` for the next frame and extracts its luma plane into `Out` (resized
  // to width() * height()). Returns false on a timeout, a signal or a frame the driver marked bad;
  // throws std::runtime_error on V4L2 failure.
  bool CaptureGreyFrame(std::vector<uint8_t> &Out, int TimeoutMs);

 private:
  struct MappedBuffer {
    void *pStart = nullptr;
    size_t Length = 0;
  };

  void Release();

  int m_Fd = -1;
  uint32_t m_Width = 0;
  uint32_t m_Height = 0;
  uint32_t m_Stride = 0;  // bytes per YUYV row
  std::vector<MappedBuffer> m_Buffers;
};

}  // namespace vkat
