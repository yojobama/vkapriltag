#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vkat {

// Minimal V4L2 mmap-mode capture device requesting a YUYV stream and exposing only the luma plane.
class V4l2Capture {
 public:
  // Opens the device, sets a YUYV format, maps the buffers and starts streaming. Throws std::runtime_error on failure.
  // Device: the device's path, such as /dev/video0.
  // Width: the requested width in pixels; the driver may choose another, see GetWidth().
  // Height: the requested height in pixels; the driver may choose another, see GetHeight().
  V4l2Capture(const std::string &Device, uint32_t Width, uint32_t Height);

  // Stops streaming, unmaps the buffers and closes the device.
  ~V4l2Capture();

  V4l2Capture(const V4l2Capture &) = delete;
  V4l2Capture &operator=(const V4l2Capture &) = delete;

  // Returns the frame width in pixels that the driver chose.
  uint32_t GetWidth() const { return m_Width; }

  // Returns the frame height in pixels that the driver chose.
  uint32_t GetHeight() const { return m_Height; }

  // Waits for the next frame and extracts its luma plane. Returns false on a timeout, a signal or a frame that
  // the driver marked bad or that is too short; throws std::runtime_error on V4L2 failure.
  // Out: receives the luma, resized to GetWidth() * GetHeight() bytes; unchanged when false is returned.
  // TimeoutMs: the longest wait in milliseconds.
  bool CaptureGreyFrame(std::vector<uint8_t> &Out, int TimeoutMs);

 private:
  struct MappedBuffer {
    void *pStart = nullptr;
    size_t Length = 0;
  };

  // Stops streaming, unmaps the buffers and closes the device; does nothing if it is already closed.
  void Release();

  int m_Fd = -1;
  uint32_t m_Width = 0;
  uint32_t m_Height = 0;
  uint32_t m_Stride = 0;  // bytes per YUYV row
  std::vector<MappedBuffer> m_Buffers;
};

}  // namespace vkat
