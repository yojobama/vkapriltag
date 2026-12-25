#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "vkapriltag/Detection.h"
#include "vkapriltag/Family.h"
#include "vkapriltag/Types.h"

// The decode of a quad into tags: bit sampling, code lookup, homography and reconcile. It gives the
// results of libapriltag's quad_decode_index and reconcile_detections bit for bit, without their
// per-attempt heap allocations. Derived from AprilRobotics apriltag (BSD-2-Clause); see NOTICE.
namespace vkat::own {

// Maps tag coordinates ([-1, 1] across the border square) to pixels, row-major.
struct Homography {
  double h[9];
};

// Computes the homography of a quad. Returns false, leaving pOut unchanged, if the quad is degenerate.
// p: the corners in pixels, at tag coordinates (-1, -1), (1, -1), (1, 1) and (-1, 1) in turn: clockwise on
// screen for a tag that is not mirrored.
// pOut: receives the homography.
bool ComputeHomography(const float p[4][2], Homography *pOut);

// Maps a point of the tag plane to pixels.
// h: the homography, 9 values.
// x: tag coordinate.
// y: tag coordinate.
// ox: receives the pixel x.
// oy: receives the pixel y.
inline void Project(const double *h, double x, double y, double *ox, double *oy) {
  const double xx = h[0] * x + h[1] * y + h[2];
  const double yy = h[3] * x + h[4] * y + h[5];
  const double zz = h[6] * x + h[7] * y + h[8];
  *ox = xx / zz;
  *oy = yy / zz;
}

// What one family's bit sampling read from a quad.
struct RawSample {
  float Margin = -1.0f;  // the decision margin; negative if the quad was rejected
  uint64_t Rcode = 0;    // the code word read (0 if rejected)
  bool Valid = false;    // set once a family sampled the quad
};

struct DecodedTag {
  const Family *pFamily = nullptr;
  int Id = 0;
  int Hamming = 0;
  int Rotation = 0;
  float Margin = 0.0f;
  double h[9] = {};
  double c[2] = {};
  double p[4][2] = {};
};

// One family's sampling grid, border sums and code index, built once.
class FamilyTables;

class Decoder {
 public:
  // Makes a decoder without families; call Refresh() before decoding.
  Decoder();

  // Frees the family tables.
  ~Decoder();
  Decoder(const Decoder &) = delete;
  Decoder &operator=(const Decoder &) = delete;

  // Rebuilds the tables if the family list (or a family's MaxHamming) changed. Returns false if there are more than
  // kMaxFamilies or a family is not supported.
  // Families: the families, which must outlive their use here.
  // Sharpening: the decode's sharpening weight.
  bool Refresh(std::span<const Family *const> Families, double Sharpening);

  // Samples the quad with the first family of its border polarity (libapriltag's quad_sample_code). Returns false if
  // the quad is degenerate, leaving *h and *pRaw unset.
  // p: the corners, as for ComputeHomography().
  // ReversedBorder: the quad's border polarity.
  // pImage: the frame.
  // h: receives the quad's homography.
  // pRaw: receives the sample; not `Valid` if no family has that polarity.
  bool SampleCode(const float p[4][2], bool ReversedBorder, const Image *pImage, Homography *h,
                  RawSample *pRaw) const;

  static constexpr int kMaxFamilies = 8;

  // Decodes the quad against every family of its border polarity (libapriltag's quad_decode_index). Returns the number
  // of tags, or -1 if the quad is degenerate.
  // p: the corners, as for ComputeHomography().
  // ReversedBorder: the quad's border polarity.
  // pImage: the frame.
  // h: receives the quad's homography; may be null.
  // pFirst: receives the first family's raw sample; may be null.
  // pOut: receives the tags; room for kMaxFamilies.
  int Decode(const float p[4][2], bool ReversedBorder, const Image *pImage, Homography *h, RawSample *pFirst,
             DecodedTag *pOut) const;

  // Returns a decoded tag as a Detection.
  // Tag: the decoded tag.
  static Detection ToDetection(const DecodedTag &Tag);

  // Builds a DecodedTag from a decode: homography turned by `Rotation`, centre and corners.
  // pFamily: the tag's family.
  // Id: the tag id.
  // Hamming: wrong bits corrected.
  // Rotation: quarter turns, 0 to 3.
  // Margin: the decision margin.
  // h: the quad's homography, 9 values.
  // pOut: receives the tag.
  static void FillTag(const Family *pFamily, int Id, int Hamming, int Rotation, float Margin,
                      const double *h, DecodedTag *pOut);

 private:
  double m_Sharpening = 0.0;
  std::vector<std::unique_ptr<FamilyTables>> m_pFamilies;
};

// Removes the lesser of two overlapping detections of one tag, as libapriltag's reconcile_detections and in the same
// order (a removed entry is replaced by the last one).
// pDetections: the list, changed in place.
void Reconcile(DetectionList *pDetections);

// Sorts the list by tag id; detections with equal ids keep their order (stable).
// pDetections: the list, sorted in place.
void SortById(DetectionList *pDetections);

}  // namespace vkat::own
