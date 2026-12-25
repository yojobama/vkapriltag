#include <csignal>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "v4l2_capture.h"
#include "vkapriltag/Detector.h"

namespace {

volatile std::sig_atomic_t g_Stop = 0;

// Sets g_Stop so that the capture loop ends; the handler for SIGINT and SIGTERM.
void HandleSignal(int) { g_Stop = 1; }

// Writes a greyscale frame as a binary PGM (P5) for visual checking.
// Path: the file to write.
// Grey: Width * Height bytes, row by row.
// Width: in pixels.
// Height: in pixels.
void DumpPgm(const std::string &Path, const std::vector<uint8_t> &Grey, uint32_t Width,
            uint32_t Height) {
  std::ofstream f(Path, std::ios::binary);
  f << "P5\n" << Width << " " << Height << "\n255\n";
  f.write(reinterpret_cast<const char *>(Grey.data()), Grey.size());
}

// Returns the value of a positive integer argument up to 65535; throws std::invalid_argument otherwise.
// pName: the option's name, used in the error message.
// Text: the argument's value.
uint32_t ParsePositive(const char *pName, const std::string &Text) {
  size_t Used = 0;
  unsigned long Value = 0;
  try {
    Value = std::stoul(Text, &Used);
  } catch (const std::exception &) {
    Used = 0;
  }
  if (Used == 0 || Used != Text.size() || Text[0] == '-' || Value == 0 || Value > 65535) {
    throw std::invalid_argument(std::string(pName) + " needs a positive integer, not '" + Text +
                                "'");
  }
  return static_cast<uint32_t>(Value);
}

// Prints the GPUs that --gpu can choose, best first.
void ListGpus() {
  const char *const kTypes[] = {"discrete", "integrated", "virtual", "software", "other"};
  for (const vkat::DeviceInfo &Info : vkat::Device::List()) {
    std::cout << Info.Index << ": " << Info.Name << " (" << kTypes[static_cast<int>(Info.Type)] << ") " << Info.Uuid << std::endl;
  }
}

}  // namespace

// Captures frames from a V4L2 camera, detects tags and prints them until interrupted. Returns 1 on an error.
// Argc: the number of command line arguments.
// pArgv: --device (the camera), --gpu, --width, --height, --family, --dump and --dump-every, each with a value; or
// --list-gpus, which prints the GPUs and exits.
int main(int Argc, char **pArgv) {
  std::string DeviceName = "/dev/video0";
  uint32_t Width = 1280;
  uint32_t Height = 720;
  std::string FamilyName = "tag36h11";
  std::string DumpPath;  // If non-empty, periodically dump the raw frame here.
  int DumpEveryNFrames = 0;
  vkat::DeviceOptions Gpu;

  try {
    for (int i = 1; i < Argc; ++i) {
      std::string Arg = pArgv[i];
      auto Next = [&](const char *pName) -> std::string {
        if (i + 1 >= Argc) throw std::invalid_argument(std::string("missing value for ") + pName);
        return pArgv[++i];
      };
      if (Arg == "--device") {
        DeviceName = Next("--device");
      } else if (Arg == "--list-gpus") {
        ListGpus();
        return 0;
      } else if (Arg == "--gpu") {
        Gpu.DeviceIndex = std::stoi(Next("--gpu"));
      } else if (Arg == "--width") {
        Width = ParsePositive("--width", Next("--width"));
      } else if (Arg == "--height") {
        Height = ParsePositive("--height", Next("--height"));
      } else if (Arg == "--family") {
        FamilyName = Next("--family");
      } else if (Arg == "--dump") {
        DumpPath = Next("--dump");
      } else if (Arg == "--dump-every") {
        DumpEveryNFrames =
            static_cast<int>(ParsePositive("--dump-every", Next("--dump-every")));
      } else {
        throw std::invalid_argument("unknown argument: " + Arg);
      }
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }

  std::signal(SIGINT, HandleSignal);
  std::signal(SIGTERM, HandleSignal);

  try {
    // The camera first: the detector is built for the size the driver actually negotiated.
    vkat::V4l2Capture Capture(DeviceName, Width, Height);
    if (Capture.GetWidth() != Width || Capture.GetHeight() != Height) {
      std::cerr << "Requested " << Width << "x" << Height << " but device negotiated "
               << Capture.GetWidth() << "x" << Capture.GetHeight() << "; adjust --width/--height."
               << std::endl;
      return 1;
    }

    vkat::DetectorOptions Options;
    Options.Width = Width;
    Options.Height = Height;
    Options.Families = {FamilyName};
    Options.RefineEdges = false;  // Set to true to refine each quad's corners before decoding.
    vkat::Detector TagDetector(Options, vkat::Device::Create(Gpu));

    std::vector<uint8_t> Grey;
    uint64_t FrameIndex = 0;
    std::cout << "AprilTag Vulkan detector running on " << DeviceName << " (" << Width << "x"
             << Height << "), tag family " << FamilyName << ". Press Ctrl+C to stop."
             << std::endl;

    while (!g_Stop) {
      // A short timeout keeps Ctrl+C responsive when the stream stalls.
      if (!Capture.CaptureGreyFrame(Grey, 200)) continue;

      const vkat::Result &FrameResult = TagDetector.Detect(Grey.data());
      const vkat::Timing &FrameTiming = FrameResult.FrameTiming;

      std::cout << "Frame " << FrameIndex << ": " << FrameTiming.Candidates << " candidate quad(s), "
                << FrameResult.Detections.size() << " decoded tag(s). GPU(total=" << FrameTiming.GpuMs
                << " ms, submits=" << FrameTiming.Submits << "), CPU(quad_decode=" << FrameTiming.QuadMs
                << " ms, decode=" << FrameTiming.DecodeMs << " ms)" << std::endl;
      for (const vkat::Detection &d : FrameResult.Detections) {
        std::cout << "  id=" << d.Id << " hamming=" << d.Hamming << " margin=" << d.DecisionMargin
                  << " centre=(" << d.c[0] << ", " << d.c[1] << ")" << std::endl;
      }

      if (!DumpPath.empty() && DumpEveryNFrames > 0 &&
          FrameIndex % DumpEveryNFrames == 0) {
        DumpPgm(DumpPath, Grey, Width, Height);
      }

      ++FrameIndex;
    }

    std::cout << "Shutting down." << std::endl;
  } catch (const std::exception &e) {
    std::cerr << "Fatal error: " << e.what() << std::endl;
    return 1;
  }
  return 0;
}
