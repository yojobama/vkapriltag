#pragma once

#include <vector>

#include "vkapriltag/Detection.h"
#include "vkapriltag/Family.h"

// Looks up a built-in tag family by name (see Family::ByName). Returns false, with a message on standard error, if the
// name is unknown.
// tf: receives the family, or null.
// pFamname: the family's name.
bool SetupTagFamily(const vkat::Family **tf, const char *pFamname);

// Clears the family pointer; nothing is released, as the tables are static.
// tf: the pointer to set to null.
// pFamname: not used.
void TeardownTagFamily(const vkat::Family **tf, const char *pFamname);

// Writes one line per detection (id, hamming, margin and centre) to standard output.
// Detections: the tags to list.
void PrintDetections(const std::vector<vkat::Detection> &Detections);
