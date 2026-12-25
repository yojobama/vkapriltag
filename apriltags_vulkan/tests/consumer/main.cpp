// Detects the tags of one grey image with an installed vkapriltag and prints "id <n>" per detection.
// usage: consumer <image.png|image.pgm> [family]
#include <cstdio>
#include <cstdlib>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_PNM
#include "stb_image.h"

#include "vkapriltag/Detector.h"

// Detects the tags of an image file and prints them. Returns 0, 1 on a library error or 2 on bad arguments or an
// unreadable image.
// Argc: number of command-line arguments.
// pArgv: the program name, the image path and optionally the family name.
int main(int Argc, char **pArgv) {
  if (Argc < 2) {
    std::printf("usage: consumer <image> [family]\n");
    return 2;
  }
  int Width = 0, Height = 0, Channels = 0;
  stbi_uc *pGrey = stbi_load(pArgv[1], &Width, &Height, &Channels, 1);
  if (pGrey == nullptr) {
    std::printf("cannot load %s\n", pArgv[1]);
    return 2;
  }
  try {
    vkat::DetectorOptions Options;
    Options.Width = static_cast<uint32_t>(Width);
    Options.Height = static_cast<uint32_t>(Height);
    Options.Families = {Argc > 2 ? pArgv[2] : "tag36h11"};
    vkat::Detector TagDetector(Options);
    const vkat::Result &FrameResult = TagDetector.Detect(pGrey);
    for (const vkat::Detection &d : FrameResult.Detections) std::printf("id %d hamming %d\n", d.Id, d.Hamming);
    std::printf("detections %zu\n", FrameResult.Detections.size());
  } catch (const vkat::Error &e) {
    std::printf("error: %s\n", e.what());
    return 1;
  }
  stbi_image_free(pGrey);
  return 0;
}
