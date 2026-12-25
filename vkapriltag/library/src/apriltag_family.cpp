#include "vkapriltag/apriltag_family.h"

#include <iostream>

bool SetupTagFamily(const vkat::Family **tf, const char *pFamname) {
  *tf = vkat::Family::ByName(pFamname);
  if (*tf == nullptr) {
    std::cerr << "Unknown tag family: " << pFamname << std::endl;
    return false;
  }
  return true;
}

void TeardownTagFamily(const vkat::Family **tf, const char *) { *tf = nullptr; }

void PrintDetections(const std::vector<vkat::Detection> &Detections) {
  for (const vkat::Detection &Det : Detections) {
    std::cout << "tag #: " << Det.Id << "  hamming: " << Det.Hamming << "  margin: " << Det.DecisionMargin
              << "  centre: (" << Det.c[0] << ", " << Det.c[1] << ")" << std::endl;
  }
}
