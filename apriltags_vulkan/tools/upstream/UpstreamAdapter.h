#pragma once

// Access to the upstream libapriltag for the tools that compare against it (built only with
// VKAPRILTAG_UPSTREAM_VALIDATION=ON). The library itself does not include upstream headers.
#include <cstring>
#include <vector>

#include "vkapriltag/Detection.h"

extern "C" {
#include "apriltag.h"
#include "tag16h5.h"
#include "tag25h9.h"
#include "tag36h11.h"
#include "tagCircle21h7.h"
#include "tagCircle49h12.h"
#include "tagCustom48h12.h"
#include "tagStandard41h12.h"
#include "tagStandard52h13.h"
}

namespace upstream {

// Returns a new upstream family, or null if the name is unknown; free it with DestroyFamily().
// pName: the family's name, such as tag36h11.
inline apriltag_family_t *CreateFamily(const char *pName) {
  if (!std::strcmp(pName, "tag36h11")) return tag36h11_create();
  if (!std::strcmp(pName, "tag25h9")) return tag25h9_create();
  if (!std::strcmp(pName, "tag16h5")) return tag16h5_create();
  if (!std::strcmp(pName, "tagCircle21h7")) return tagCircle21h7_create();
  if (!std::strcmp(pName, "tagCircle49h12")) return tagCircle49h12_create();
  if (!std::strcmp(pName, "tagStandard41h12")) return tagStandard41h12_create();
  if (!std::strcmp(pName, "tagStandard52h13")) return tagStandard52h13_create();
  if (!std::strcmp(pName, "tagCustom48h12")) return tagCustom48h12_create();
  return nullptr;
}

// Destroys an upstream family; does nothing if it is null or the name is unknown.
// f: the family.
// pName: the name it was created with.
inline void DestroyFamily(apriltag_family_t *f, const char *pName) {
  if (f == nullptr) return;
  if (!std::strcmp(pName, "tag36h11")) tag36h11_destroy(f);
  else if (!std::strcmp(pName, "tag25h9")) tag25h9_destroy(f);
  else if (!std::strcmp(pName, "tag16h5")) tag16h5_destroy(f);
  else if (!std::strcmp(pName, "tagCircle21h7")) tagCircle21h7_destroy(f);
  else if (!std::strcmp(pName, "tagCircle49h12")) tagCircle49h12_destroy(f);
  else if (!std::strcmp(pName, "tagStandard41h12")) tagStandard41h12_destroy(f);
  else if (!std::strcmp(pName, "tagStandard52h13")) tagStandard52h13_destroy(f);
  else if (!std::strcmp(pName, "tagCustom48h12")) tagCustom48h12_destroy(f);
}

// Returns an upstream detection as a vkat::Detection.
// d: the upstream detection; H is copied only if it is present.
// pFamily: the family to put in the result; may be null.
inline vkat::Detection ToDetection(const apriltag_detection_t *d, const vkat::Family *pFamily = nullptr) {
  vkat::Detection Out;
  Out.pFamily = pFamily;
  Out.Id = d->id;
  Out.Hamming = d->hamming;
  Out.DecisionMargin = d->decision_margin;
  if (d->H != nullptr) std::memcpy(Out.H, d->H->data, sizeof(Out.H));
  Out.c[0] = d->c[0];
  Out.c[1] = d->c[1];
  for (int k = 0; k < 4; ++k) {
    Out.p[k][0] = d->p[k][0];
    Out.p[k][1] = d->p[k][1];
  }
  return Out;
}

// Returns a set of upstream detections as vkat::Detections, in the same order.
// z: an array of apriltag_detection_t pointers.
// pFamily: the family to put in each result; may be null.
inline std::vector<vkat::Detection> ToDetections(const zarray_t *z, const vkat::Family *pFamily = nullptr) {
  std::vector<vkat::Detection> Out;
  for (int i = 0; i < zarray_size(z); ++i) {
    apriltag_detection_t *d = nullptr;
    zarray_get(const_cast<zarray_t *>(z), i, &d);
    Out.push_back(ToDetection(d, pFamily));
  }
  return Out;
}

}  // namespace upstream
