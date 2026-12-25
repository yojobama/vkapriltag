#include "v4l2_capture.h"

#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>

namespace vkat {
namespace {

// Calls ioctl(), repeating it while it is interrupted by a signal, and returns its result.
// fd: the open device.
// Request: the ioctl request code.
// pArg: the request's argument.
int XIoctl(int fd, unsigned long Request, void *pArg) {
  int r;
  do {
    r = ioctl(fd, Request, pArg);
  } while (r == -1 && errno == EINTR);
  return r;
}

// Calls XIoctl() and throws std::runtime_error if the call fails.
// fd: the open device.
// Request: the ioctl request code.
// pArg: the request's argument.
// pWhat: the name of the call, used in the error message.
void CheckIoctl(int fd, unsigned long Request, void *pArg, const char *pWhat) {
  if (XIoctl(fd, Request, pArg) == -1) {
    throw std::runtime_error(std::string(pWhat) + " failed: " + std::strerror(errno));
  }
}

}  // namespace

V4l2Capture::V4l2Capture(const std::string &Device, uint32_t Width, uint32_t Height)
    : m_Width(Width), m_Height(Height) {
  m_Fd = open(Device.c_str(), O_RDWR | O_NONBLOCK, 0);
  if (m_Fd < 0) {
    throw std::runtime_error("Failed to open " + Device + ": " + std::strerror(errno));
  }
  // Releases the descriptor and mappings if a later step throws.
  struct Cleanup {
    V4l2Capture *pSelf;

    // Releases pSelf's resources unless pSelf has been cleared.
    ~Cleanup() {
      if (pSelf != nullptr) pSelf->Release();
    }
  } Guard{this};

  v4l2_format Fmt{};
  Fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  Fmt.fmt.pix.width = m_Width;
  Fmt.fmt.pix.height = m_Height;
  Fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
  Fmt.fmt.pix.field = V4L2_FIELD_NONE;
  CheckIoctl(m_Fd, VIDIOC_S_FMT, &Fmt, "VIDIOC_S_FMT");

  // The driver may adjust width/height/format; reflect that back.
  m_Width = Fmt.fmt.pix.width;
  m_Height = Fmt.fmt.pix.height;
  m_Stride = Fmt.fmt.pix.bytesperline != 0 ? Fmt.fmt.pix.bytesperline : 2 * m_Width;
  if (Fmt.fmt.pix.pixelformat != V4L2_PIX_FMT_YUYV) {
    throw std::runtime_error(Device + " does not support YUYV capture");
  }
  if (m_Stride < 2 * m_Width) {
    throw std::runtime_error(Device + " reports a row shorter than its width");
  }

  constexpr uint32_t kNumBuffers = 4;
  v4l2_requestbuffers Req{};
  Req.count = kNumBuffers;
  Req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  Req.memory = V4L2_MEMORY_MMAP;
  CheckIoctl(m_Fd, VIDIOC_REQBUFS, &Req, "VIDIOC_REQBUFS");

  m_Buffers.resize(Req.count);
  for (uint32_t i = 0; i < Req.count; ++i) {
    v4l2_buffer Buffer{};
    Buffer.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    Buffer.memory = V4L2_MEMORY_MMAP;
    Buffer.index = i;
    CheckIoctl(m_Fd, VIDIOC_QUERYBUF, &Buffer, "VIDIOC_QUERYBUF");

    if (Buffer.length < static_cast<size_t>(m_Stride) * m_Height) {
      throw std::runtime_error("V4L2 buffer smaller than one frame");
    }
    void *pStart = mmap(nullptr, Buffer.length, PROT_READ | PROT_WRITE, MAP_SHARED, m_Fd, Buffer.m.offset);
    if (pStart == MAP_FAILED) {
      throw std::runtime_error(std::string("mmap failed: ") + std::strerror(errno));
    }
    m_Buffers[i].pStart = pStart;
    m_Buffers[i].Length = Buffer.length;

    CheckIoctl(m_Fd, VIDIOC_QBUF, &Buffer, "VIDIOC_QBUF (initial queue)");
  }

  v4l2_buf_type Type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  CheckIoctl(m_Fd, VIDIOC_STREAMON, &Type, "VIDIOC_STREAMON");
  Guard.pSelf = nullptr;
}

V4l2Capture::~V4l2Capture() { Release(); }

void V4l2Capture::Release() {
  if (m_Fd < 0) return;
  v4l2_buf_type Type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  XIoctl(m_Fd, VIDIOC_STREAMOFF, &Type);
  for (auto &b : m_Buffers) {
    if (b.pStart) munmap(b.pStart, b.Length);
  }
  m_Buffers.clear();
  close(m_Fd);
  m_Fd = -1;
}

bool V4l2Capture::CaptureGreyFrame(std::vector<uint8_t> &Out, int TimeoutMs) {
  pollfd Pfd{m_Fd, POLLIN, 0};
  const int Ready = poll(&Pfd, 1, TimeoutMs);
  if (Ready < 0 && errno != EINTR) {
    throw std::runtime_error(std::string("poll failed: ") + std::strerror(errno));
  }
  if (Ready <= 0) return false;

  v4l2_buffer Buffer{};
  Buffer.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  Buffer.memory = V4L2_MEMORY_MMAP;
  if (XIoctl(m_Fd, VIDIOC_DQBUF, &Buffer) == -1) {
    if (errno == EAGAIN) return false;
    throw std::runtime_error(std::string("VIDIOC_DQBUF failed: ") + std::strerror(errno));
  }

  // A buffer the driver flagged, or one shorter than a frame, is requeued unread.
  const size_t FrameBytes = static_cast<size_t>(m_Stride) * m_Height;
  const bool Usable = Buffer.index < m_Buffers.size() && (Buffer.flags & V4L2_BUF_FLAG_ERROR) == 0 &&
                      (Buffer.bytesused == 0 || Buffer.bytesused >= FrameBytes);
  if (Usable) {
    Out.resize(static_cast<size_t>(m_Width) * m_Height);
    const uint8_t *pYuyv = static_cast<const uint8_t *>(m_Buffers[Buffer.index].pStart);
    // YUYV: bytes are [Y0 U0 Y1 V0 Y2 U1 Y3 V1 ...] - luma is every other byte.
    for (uint32_t y = 0; y < m_Height; ++y) {
      const uint8_t *pRow = pYuyv + static_cast<size_t>(y) * m_Stride;
      uint8_t *pDst = Out.data() + static_cast<size_t>(y) * m_Width;
      for (uint32_t x = 0; x < m_Width; ++x) pDst[x] = pRow[2 * x];
    }
  }

  CheckIoctl(m_Fd, VIDIOC_QBUF, &Buffer, "VIDIOC_QBUF (requeue)");
  return Usable;
}

}  // namespace vkat
