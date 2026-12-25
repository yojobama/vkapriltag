#pragma once

#include <cstdint>

#include "DecodeSwitches.h"
#include "vkapriltag/TagDecoder.h"

// Entry points to helpers that are otherwise private to a source file, for the unit tests only.
namespace vkat::testing {

uint64_t Rotate90(uint64_t w, int NumBits);
bool ErrorsConnected(const Family *f, uint64_t Diff);
void BuildThirdBitIndex(const Family *f, ThirdBitIndex *pIndex);
bool MatchThreeTouchingBits(const ThirdBitIndex &Index, uint64_t Rcode, int *pId, int *pRotation);
int MaxCorrectedBits(const Family *f);

// The decode steps on one quad (corners in pixel coordinates, top left first, clockwise on screen).
// `Outcome` is 0 dropped, 1 stopped by the margin gate, 2 rejected before refining, 3 ran to the end.
struct StepResult {
  int Outcome = 0;
  int Count = 0;
  int Id = -1;
  int Hamming = -1;
  double Corners[4][2] = {};  // the first detection's corners
};
bool PreRefineRejects(const TagDecoderConfig &Config, int Decimation, const Image *pImage, const double Corners[4][2],
                      bool ReversedBorder, const DecodeSwitches &Switches);
StepResult RunCandidateSteps(const TagDecoderConfig &Config, int Decimation, const Image *pImage,
                             const double Corners[4][2], bool ReversedBorder, const DecodeSwitches &Switches);

// Upstream's gradient refinement in double, which RefineEdges falls back to.
void RefineEdgesExact(int Decimation, const Image *pImage, Quad *pQuad);

void IntersectLines(const double Lines[4][4], Quad *pQuad);
void FitSide(double *pBxs, double *pBys, double *ws, int Used, double Range, double *mx, double *my,
             double *pNormalTheta);

}  // namespace vkat::testing
