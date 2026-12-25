#pragma once

#include <cstdint>

#include "DecodeSwitches.h"
#include "vkapriltag/TagDecoder.h"

// Entry points to helpers that are otherwise private to a source file, for the unit tests only.
namespace vkat::testing {

// Returns a code word turned by a quarter turn (libapriltag's rotate90).
// w: the code word.
// NumBits: its length in bits.
uint64_t Rotate90(uint64_t w, int NumBits);

// Returns whether the wrong bits of a code form one 8-connected group of cells; only the first eight set bits are
// looked at.
// f: the family, which places the bits in cells.
// Diff: the wrong bits, the most significant of the code being the first cell.
bool ErrorsConnected(const Family *f, uint64_t Diff);

// Fills the index of a family's codes by four bit blocks.
// f: the family.
// pIndex: receives the index.
void BuildThirdBitIndex(const Family *f, ThirdBitIndex *pIndex);

// Finds the one code that differs from the word read in exactly three touching cells, over the four rotations. Returns
// false if there is none, two or more, or a code is closer.
// Index: the family's index.
// Rcode: the code word read.
// pId: receives the tag id.
// pRotation: receives the number of quarter turns, 0 to 3.
bool MatchThreeTouchingBits(const ThirdBitIndex &Index, uint64_t Rcode, int *pId, int *pRotation);

// Returns the most wrong bits worth correcting in a family, 0 to 2.
// f: the family.
int MaxCorrectedBits(const Family *f);

// What RunCandidateSteps() found. `Outcome` is 0 dropped, 1 stopped by the margin gate, 2 rejected before refining, 3
// ran to the end.
struct StepResult {
  int Outcome = 0;
  int Count = 0;
  int Id = -1;
  int Hamming = -1;
  double Corners[4][2] = {};  // the first detection's corners
};

// Returns whether the checks on the unrefined quad reject it.
// Config: families and decode settings.
// Decimation: the detector's decimation.
// pImage: the full-resolution frame.
// Corners: the quad in pixels, clockwise on screen.
// ReversedBorder: the quad's border polarity.
// Switches: which optional steps run.
bool PreRefineRejects(const TagDecoderConfig &Config, int Decimation, const Image *pImage, const double Corners[4][2],
                      bool ReversedBorder, const DecodeSwitches &Switches);

// Runs all decode steps on one quad and returns what came out.
// Config: families and decode settings.
// Decimation: the detector's decimation.
// pImage: the full-resolution frame.
// Corners: the quad in pixels, clockwise on screen.
// ReversedBorder: the quad's border polarity.
// Switches: which optional steps run.
StepResult RunCandidateSteps(const TagDecoderConfig &Config, int Decimation, const Image *pImage,
                             const double Corners[4][2], bool ReversedBorder, const DecodeSwitches &Switches);

// Refines a quad with upstream's gradient refinement in double precision, which RefineEdges falls back to.
// Decimation: sets the search radius.
// pImage: the full-resolution frame.
// pQuad: the quad, refined in place.
void RefineEdgesExact(int Decimation, const Image *pImage, Quad *pQuad);

// Moves each corner to where its two adjacent lines meet; a corner of near-parallel lines is kept.
// Lines: per side (side i from corner i to corner i + 1), a point (x, y) and the unit normal (x, y).
// pQuad: the quad whose corners are moved.
void IntersectLines(const double Lines[4][4], Quad *pQuad);

// Fits a weighted total-least-squares line to the points of a side, dropping far points and fitting again.
// pBxs: x of the points, relative to the side's midpoint; compacted when points are dropped.
// pBys: y of the points, likewise.
// ws: their weights, likewise.
// Used: number of points.
// Range: the search half-width in pixels, which sets how far a point may lie from the line.
// mx: receives the x of a point on the line, relative to the midpoint.
// my: receives its y.
// pNormalTheta: receives the angle of the line's normal in radians.
void FitSide(double *pBxs, double *pBys, double *ws, int Used, double Range, double *mx, double *my,
             double *pNormalTheta);

}  // namespace vkat::testing
