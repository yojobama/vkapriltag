#pragma once

#include <vector>

#include "vkapriltag/Detection.h"
#include "vkapriltag/Family.h"

// Looks up a built-in tag family by name (see Family::ByName); false, with a message, if unknown.
bool SetupTagFamily(const vkat::Family **tf, const char *pFamname);
// Releases nothing (the tables are static); clears *tf.
void TeardownTagFamily(const vkat::Family **tf, const char *pFamname);
void PrintDetections(const std::vector<vkat::Detection> &Detections);
