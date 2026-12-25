#include "vkapriltag/TagDecoder.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>

#include "BorderSample.h"
#include "DecodeSwitches.h"
#include "Geometry.h"
#include "OwnDecode.h"
#include "SmallQuad.h"
#include "TestHooks.h"
#include "vkapriltag/PolishFit.h"
#include "vkapriltag/gpu/GpuPolisher.h"
#include "vkapriltag/gpu/GpuRefiner.h"
#include "vkapriltag/common/Profiler.h"

namespace vkat {
namespace {

// Returns a code word turned by a quarter turn (libapriltag's rotate90() on an nbits-bit word).
// w: the code word.
// NumBits: its length in bits.
uint64_t Rotate90(uint64_t w, int NumBits) {
  int p = NumBits;
  uint64_t l = 0;
  if (NumBits % 4 == 1) {
    p = NumBits - 1;
    l = 1;
  }
  w = ((w >> l) << (p / 4 + l)) | (w >> (3 * p / 4 + l) << l) | (w & l);
  return w & ((uint64_t{1} << NumBits) - 1);
}

// The sparsest code a family may have for a third corrected bit (minimum Hamming distance).
constexpr uint32_t kMinThirdBitDistance = 9;

// Returns whether the set bits of Diff form one 8-connected group of cells; only the first eight set bits are looked
// at.
// f: the family, which places the bits in cells.
// Diff: the wrong bits, bit k from the most significant end being the family's k-th cell.
bool ErrorsConnected(const Family *f, uint64_t Diff) {
  int Cells[8], n = 0;
  for (int k = 0; k < static_cast<int>(f->NumBits) && n < 8; ++k) {
    if ((Diff >> (f->NumBits - 1 - k)) & 1) Cells[n++] = k;
  }
  if (n <= 1) return true;
  bool Reached[8] = {true};
  for (bool Grew = true; Grew;) {
    Grew = false;
    for (int a = 0; a < n; ++a) {
      if (!Reached[a]) continue;
      for (int b = 0; b < n; ++b) {
        if (Reached[b]) continue;
        const int dx = static_cast<int>(f->pBitX[Cells[a]]) - static_cast<int>(f->pBitX[Cells[b]]);
        const int dy = static_cast<int>(f->pBitY[Cells[a]]) - static_cast<int>(f->pBitY[Cells[b]]);
        if (std::abs(dx) <= 1 && std::abs(dy) <= 1) Reached[b] = Grew = true;
      }
    }
  }
  for (int a = 0; a < n; ++a) {
    if (!Reached[a]) return false;
  }
  return true;
}

// Fills the index of a family's codes by four bit blocks.
// f: the family.
// pIndex: receives the index.
void BuildThirdBitIndex(const Family *f, ThirdBitIndex *pIndex) {
  pIndex->pFamily = f;
  int at = 0;
  for (int k = 0; k < 4; ++k) {
    pIndex->Shift[k] = at;
    pIndex->Bits[k] = (static_cast<int>(f->NumBits) - at) / (4 - k);
    at += pIndex->Bits[k];
    const uint64_t Mask = (uint64_t{1} << pIndex->Bits[k]) - 1;
    pIndex->Start[k].assign((size_t{1} << pIndex->Bits[k]) + 1, 0);
    for (uint32_t i = 0; i < f->NumCodes; ++i) ++pIndex->Start[k][((f->pCodes[i] >> pIndex->Shift[k]) & Mask) + 1];
    for (size_t b = 1; b < pIndex->Start[k].size(); ++b) pIndex->Start[k][b] += pIndex->Start[k][b - 1];
    pIndex->Ids[k].assign(f->NumCodes, 0);
    std::vector<uint32_t> Fill(pIndex->Start[k].begin(), pIndex->Start[k].end() - 1);
    for (uint32_t i = 0; i < f->NumCodes; ++i) pIndex->Ids[k][Fill[(f->pCodes[i] >> pIndex->Shift[k]) & Mask]++] = i;
  }
}

// Finds the one code of the family that Rcode matches, over the four rotations, with exactly three wrong bits in
// touching cells. Returns false if there is none, there are two or more, or a code is closer.
// Index: the family's index.
// Rcode: the code word read.
// pId: receives the tag id.
// pRotation: receives the quarter turns, 0 to 3.
bool MatchThreeTouchingBits(const ThirdBitIndex &Index, uint64_t Rcode, int *pId, int *pRotation) {
  const Family *f = Index.pFamily;
  int Found = 0;
  uint64_t r = Rcode;
  for (int Rot = 0; Rot < 4; ++Rot, r = Rotate90(r, f->NumBits)) {
    uint32_t Seen[64];
    int NSeen = 0;
    for (int k = 0; k < 4; ++k) {
      const uint64_t Value = (r >> Index.Shift[k]) & ((uint64_t{1} << Index.Bits[k]) - 1);
      for (uint32_t p = Index.Start[k][Value]; p < Index.Start[k][Value + 1]; ++p) {
        const uint32_t i = Index.Ids[k][p];
        if (std::find(Seen, Seen + NSeen, i) != Seen + NSeen) continue;
        if (NSeen < 64) Seen[NSeen++] = i;
        const uint64_t Diff = r ^ f->pCodes[i];
        if (std::popcount(Diff) > 3) continue;
        if (std::popcount(Diff) < 3 || !ErrorsConnected(f, Diff)) return false;  // decodable, or not touching
        if (Found++ == 0) {
          *pId = static_cast<int>(i);
          *pRotation = Rot;
        }
      }
    }
  }
  return Found == 1;
}

// Returns whether the family's codes are far enough apart for a third corrected bit to still leave a wide gap to every
// other code.
// pFirstFamily: the first registered family, or null (false).
bool AllowsThirdBit(const Family *pFirstFamily) {
  return pFirstFamily != nullptr && pFirstFamily->h >= kMinThirdBitDistance;
}

// Returns the most wrong bits worth correcting in a family, at most 2 (upstream's default): the largest d for which a
// random bit pattern lands within d bits of one of the family's codes, in any of the four rotations, at most 0.5% of
// the time. tag16h5 gets 0, tag36h11 and tag25h9 get 2.
// f: the family.
int MaxCorrectedBits(const Family *f) {
  const double Patterns = std::ldexp(1.0, static_cast<int>(f->NumBits));
  int Best = 0;
  double Ball = 1.0;  // the number of patterns within d bits of a code
  double Choose = 1.0;
  for (int d = 1; d <= 2; ++d) {
    Choose = Choose * (static_cast<double>(f->NumBits) - d + 1) / d;
    Ball += Choose;
    if (4.0 * f->NumCodes * Ball / Patterns > 0.005) break;
    Best = d;
  }
  return Best;
}

// A Quad with the homography of its corners; HasH is false if they are degenerate or the
// quad has not been decoded or sampled yet.
struct OwnedQuad {
  OwnedQuad() = default;

  // Makes a copy of a quad without a homography.
  // From: the quad.
  explicit OwnedQuad(const Quad &From) : q(From) {}

  Quad q = {};
  own::Homography h = {};
  bool HasH = false;
};

// Sets a quad's corners to tag-coordinate points projected through a homography.
// h: the homography, 9 values.
// us: the four x tag coordinates.
// vs: the four y tag coordinates.
// ReversedBorder: the quad's border polarity.
// pOut: receives the quad.
void QuadFromHomography(const double *h, const double us[4], const double vs[4], bool ReversedBorder,
                        Quad *pOut) {
  for (int k = 0; k < 4; ++k) {
    double x, y;
    own::Project(h, us[k], vs[k], &x, &y);
    pOut->p[k][0] = static_cast<float>(x);
    pOut->p[k][1] = static_cast<float>(y);
  }
  pOut->ReversedBorder = ReversedBorder;
}

// Computes the inner WidthCells cells of a square of WidthCells + 2 cells.
// h: the outer square's homography.
// WidthCells: cells of the inner square.
// ReversedBorder: the quad's border polarity.
// pOut: receives the inner quad.
void InnerQuad(const double *h, int WidthCells, bool ReversedBorder, Quad *pOut) {
  const double r = static_cast<double>(WidthCells) / (WidthCells + 2);
  const double us[4] = {-r, r, r, -r}, vs[4] = {-r, -r, r, r};  // quad_update_homographies' corners
  QuadFromHomography(h, us, vs, ReversedBorder, pOut);
}

// Returns nanoseconds as milliseconds.
// ns: the time.
double NsToMs(prof::Ns ns) { return static_cast<double>(ns) / 1.0e6; }

}  // namespace

namespace {

// Returns the pool options to use; a decoder used from a background thread never pins threads.
// Configured: the options asked for.
// BackgroundThread: whether the decoder runs on a background thread.
WorkerPoolOptions ResolvePoolOptions(const WorkerPoolOptions &Configured, bool BackgroundThread) {
  WorkerPoolOptions o = Configured;
  if (BackgroundThread) o.BigCores = false;
  return o;
}

}  // namespace

TagDecoder::TagDecoder(const TagDecoderConfig &Config, uint32_t Decimation, uint32_t CpuThreads,
                       float ProbeMargin, const WorkerPoolOptions &PoolOptions, bool BackgroundThread,
                       bool SmallTagRescue, std::shared_ptr<WorkerPool> pPool)
    : m_Config(Config),
      m_pPool(pPool ? std::move(pPool)
                 : std::make_shared<WorkerPool>(CpuThreads, "tag-worker",
                                                ResolvePoolOptions(PoolOptions, BackgroundThread))),
      m_Decimation(static_cast<int>(Decimation)),
      m_SmallRescue(SmallTagRescue),
      m_ProbeMargin(ProbeMargin) {
  m_pOwnDecoder = std::make_unique<own::Decoder>();
  m_Probe.resize(m_pPool->GetThreads());
  m_SlotStats.assign(m_pPool->GetThreads(), SlotStats{});
}

TagDecoder::~TagDecoder() = default;

// What every candidate of one Decode() call shares: the frame, the switches and the family, read once.
struct DecodeEnv : DecodeSwitches {
  bool RefineQuadEdges = true;
  const Image *pImage = nullptr;
  bool ReversedBorder = false;
  bool Timing = false;
  int MinWhiteCells = 0;
  const ThirdBitIndex *pThirdIndex = nullptr;
  const Family *pFamily = nullptr;  // the first registered family, null if none
  int Decimation = 1;
  int WidthAtBorder = 0;  // the first family's, 0 if none
  int FamilyCount = 0;
  const own::Decoder *pOwn = nullptr;
  GpuPolisher *pPolisher = nullptr;  // set while the GPU polishes the frame's tags
  std::atomic<uint32_t> *pRefined = nullptr;  // counts the refined candidates, if not null
  const GpuRefiner *pRefiner = nullptr;  // set while the GPU refines part of the frame's candidates
};

namespace {

// Splits a candidate's time into laps; every call is a no-op unless profiling is on.
class StepClock {
 public:
  // Starts the clock.
  // on: whether to take times.
  explicit StepClock(bool on) : m_On(on), m_Start(on ? prof::NowNs() : 0), m_Mark(m_Start) {}

  // Adds the milliseconds since the previous lap to a total.
  // pTotal: the total.
  void Lap(double *pTotal) {
    if (!m_On) return;
    const prof::Ns Now = prof::NowNs();
    *pTotal += NsToMs(Now - m_Mark);
    m_Mark = Now;
  }

  // Returns the milliseconds since the clock started, or 0 if it is off.
  double SinceStartMs() const { return m_On ? NsToMs(prof::NowNs() - m_Start) : 0.0; }

 private:
  bool m_On;
  prof::Ns m_Start, m_Mark;
};

// Decodes a quad against the families. Returns the number of tags.
// Env: the frame's inputs and switches.
// CandidateQuad: the quad; receives its homography.
// pFound: the tags are appended to it; null only counts them.
// pRaw: receives the first family's raw sample; may be null.
int DecodeQuad(const DecodeEnv &Env, OwnedQuad &CandidateQuad, DetectionList *pFound, own::RawSample *pRaw = nullptr) {
  own::DecodedTag Tags[own::Decoder::kMaxFamilies];
  const int n = Env.pOwn->Decode(CandidateQuad.q.p, CandidateQuad.q.ReversedBorder, Env.pImage, &CandidateQuad.h, pRaw, Tags);
  CandidateQuad.HasH = n >= 0;
  for (int i = 0; pFound && i < n; ++i) {
    pFound->push_back(own::Decoder::ToDetection(Tags[i]));
  }
  return std::max(n, 0);
}

// A quad sampled as the decoder would, before it is refined: the code word read, the decision margin
// and the homography built for it (HasH is false if the quad is degenerate).
struct UnrefinedSample {
  // Samples a quad as the decoder would.
  // Env: the frame's inputs and switches.
  // From: the quad.
  UnrefinedSample(const DecodeEnv &Env, const Quad &From) : CandidateQuad(From) {
    own::RawSample Raw;
    CandidateQuad.HasH = Env.pOwn->SampleCode(CandidateQuad.q.p, CandidateQuad.q.ReversedBorder, Env.pImage, &CandidateQuad.h, &Raw);
    Margin = Raw.Valid ? Raw.Margin : -1.0f;
    Rcode = Raw.Rcode;
  }

  float Margin = -1.0f;
  uint64_t Rcode = 0;
  OwnedQuad CandidateQuad;
};

// One quad candidate and the state its steps share.
struct Candidate {
  // Sets up the state of one candidate.
  // Env: the frame's inputs and switches.
  // Input: the quad to decode; referred to, not copied.
  // pFound: receives its detections.
  // pProbe: the thread's scratch list.
  Candidate(const DecodeEnv &Env, const DetectedQuad &Input, DetectionList *pFound, DetectionList *pProbe)
      : Input(Input), pFound(pFound), pProbe(pProbe), Clock(Env.Timing) {
    for (int k = 0; k < 4; ++k) {
      CandidateQuad.q.p[k][0] = static_cast<float>(Input.p[k][0]);
      CandidateQuad.q.p[k][1] = static_cast<float>(Input.p[k][1]);
    }
    CandidateQuad.q.ReversedBorder = Env.ReversedBorder;
  }

  const DetectedQuad &Input;
  size_t Index = 0;  // in the frame's candidates
  OwnedQuad CandidateQuad;  // refined in place; its homography is set by the decode
  DetectionList *pFound;  // this candidate's detections, copied to the result once merged
  DetectionList *pProbe;  // the thread's scratch for trial decodes
  std::optional<UnrefinedSample> Unrefined;  // taken once, shared by the early checks
  own::RawSample Raw;  // the final decode's raw sample, for the third bit
  StepClock Clock;
  double ProbeMs = 0.0, RefineMs = 0.0, DecodeMs = 0.0;
};

// Refits a coarse box to a quad from the full-resolution frame. Returns false, which drops the candidate, if that fails
// or the small tag rescue is off; other candidates are left unchanged.
// Env: the frame's inputs and switches.
// c: the candidate.
bool NormaliseCandidate(const DecodeEnv &Env, Candidate &c) {
  if (!c.Input.Coarse) return true;
  double Fitted[4][2];
  const double Xlo = std::min(c.Input.p[0][0], c.Input.p[2][0]), Xhi = std::max(c.Input.p[0][0], c.Input.p[2][0]);
  const double Ylo = std::min(c.Input.p[0][1], c.Input.p[2][1]), Yhi = std::max(c.Input.p[0][1], c.Input.p[2][1]);
  if (!Env.SmallRescue || !FitSmallQuad(Env.pImage->pData, Env.pImage->Width, Env.pImage->Height, Env.pImage->Stride, Xlo, Ylo, Xhi, Yhi, Fitted)) {
    return false;
  }
  for (int k = 0; k < 4; ++k) {
    c.CandidateQuad.q.p[k][0] = static_cast<float>(Fitted[k][0]);
    c.CandidateQuad.q.p[k][1] = static_cast<float>(Fitted[k][1]);
  }
  return true;
}

// Returns the unrefined sample of the candidate's quad, taken on first use.
// Env: the frame's inputs and switches.
// c: the candidate.
const UnrefinedSample &SharedSample(const DecodeEnv &Env, Candidate &c) {
  if (!c.Unrefined) c.Unrefined.emplace(Env, c.CandidateQuad.q);
  return *c.Unrefined;
}

// Returns whether the margin gate rejects the candidate: its unrefined decision margin is below the gate.
// Env: the frame's inputs and switches.
// c: the candidate.
bool MarginGateRejects(const DecodeEnv &Env, Candidate &c) {
  // The gate reads the first family only, so it needs exactly one registered.
  if (!(Env.ProbeMargin > 0.0f && Env.FamilyCount == 1 && Env.RefineQuadEdges)) return false;
  const UnrefinedSample &Sample = SharedSample(Env, c);
  c.Clock.Lap(&c.ProbeMs);
  return Sample.Margin < Env.ProbeMargin;
}

// Returns whether a sample cannot be a tag, with one family only: fewer than 22 of 28 of the border cells dark, or (for
// a normal border) more than two white payload cells fewer than the sparsest code has. A border that cannot be read
// passes the first check.
// Env: the frame's inputs and switches.
// Sample: the quad's unrefined sample.
bool SampleCannotDecode(const DecodeEnv &Env, const UnrefinedSample &Sample) {
  const bool SingleFamily = Env.FamilyCount == 1;
  bool Bad = false;
  if (SingleFamily) {
    BorderLevels Border;
    const bool Read = Sample.CandidateQuad.HasH && ReadBorder(Sample.CandidateQuad.h.h, Env.pImage, Env.pFamily->WidthAtBorder, &Border);
    Bad = Read && Border.Dark * 28 < 22 * Border.Cells;
  }
  const bool CheckDark = !Env.ReversedBorder && SingleFamily;
  if (CheckDark && !Bad) Bad = std::popcount(Sample.Rcode) + 2 < Env.MinWhiteCells;
  return Bad;
}

// Returns whether the border and dark checks reject the unrefined quad. It is rejected only if its inner W cells, which
// TryInnerSquare() decodes, also fail them.
// Env: the frame's inputs and switches.
// c: the candidate.
bool PreRefineRejects(const DecodeEnv &Env, Candidate &c) {
  const bool SingleFamily = Env.FamilyCount == 1;
  const bool CheckBorder = SingleFamily;
  const bool CheckDark = !Env.ReversedBorder && SingleFamily;
  const Family *pFamily = SingleFamily ? Env.pFamily : nullptr;
  // A coarse box or a quad under 1.5 pixels per cell is not rejected: its unrefined sample is too coarse.
  bool LargeEnough = true;
  if (pFamily) {
    const double ShortestSide = geom::MinSide(c.CandidateQuad.q.p);
    LargeEnough = !c.Input.Coarse && ShortestSide >= 1.5 * pFamily->WidthAtBorder;
    // A quad the small rescue would refit when it fails to decode is kept.
    if (Env.SmallRescue && Env.Decimation > 1 && !c.Input.Coarse && c.Input.Gradient >= 60.0f) {
      const geom::Bounds Box = geom::QuadBounds(c.Input.p);
      if (Box.Xhi - Box.Xlo <= 40.0 && Box.Yhi - Box.Ylo <= 40.0) LargeEnough = false;
    }
  }
  if (!(LargeEnough && (CheckBorder || CheckDark))) return false;
  const UnrefinedSample &Outer = SharedSample(Env, c);
  bool Reject = SampleCannotDecode(Env, Outer);
  if (Reject) {
    Reject = false;
    if (Outer.CandidateQuad.HasH) {
      Quad Inner;
      InnerQuad(Outer.CandidateQuad.h.h, pFamily->WidthAtBorder, Env.ReversedBorder, &Inner);
      Reject = SampleCannotDecode(Env, UnrefinedSample(Env, Inner));
    }
  }
  c.Clock.Lap(&c.ProbeMs);
  return Reject;
}

// Refines the quad's corners against the image, if edge refinement is on.
// Env: the frame's inputs and switches.
// c: the candidate.
void RefineCandidate(const DecodeEnv &Env, Candidate &c) {
  if (!Env.RefineQuadEdges) return;
  VKA_PROF_SCOPE("tag.refine");
  if (Env.pRefined != nullptr) Env.pRefined->fetch_add(1, std::memory_order_relaxed);
  RefineEdges(Env.Decimation, Env.WidthAtBorder, Env.pImage, &c.CandidateQuad.q,
              Env.pRefiner != nullptr && !c.Input.Coarse ? Env.pRefiner->Result(c.Index) : nullptr);
  c.Clock.Lap(&c.RefineMs);
}

// Decodes the quad into c.pFound.
// Env: the frame's inputs and switches.
// c: the candidate.
void DecodeCandidate(const DecodeEnv &Env, Candidate &c) {
  VKA_PROF_SCOPE("tag.decode");
  DecodeQuad(Env, c.CandidateQuad, c.pFound, &c.Raw);
}

// Tries the inner W cells of a quad that did not decode: if they decode unrefined, refines and decodes them. This
// covers a grey quiet zone on a bright wall, which makes the quad the (W + 2) cell square.
// Env: the frame's inputs and switches.
// c: the candidate.
void TryInnerSquare(const DecodeEnv &Env, Candidate &c) {
  if (!(Env.RefineQuadEdges && c.pFound->empty() && c.CandidateQuad.HasH && Env.FamilyCount > 0)) {
    return;
  }
  VKA_PROF_SCOPE("tag.inner");
  OwnedQuad Inner;
  InnerQuad(c.CandidateQuad.h.h, Env.pFamily->WidthAtBorder, Env.ReversedBorder, &Inner.q);
  if (DecodeQuad(Env, Inner, nullptr) == 0) return;
  RefineEdges(Env.Decimation, Env.WidthAtBorder, Env.pImage, &Inner.q);
  DecodeQuad(Env, Inner, c.pFound);
}

// For a quad with one detection, moves the sides whose border cells read white (unless all four do) one cell in and
// refits; keeps the result if it decodes the same tag with a darker border.
// Env: the frame's inputs and switches.
// c: the candidate.
void TrySideOneOut(const DecodeEnv &Env, Candidate &c) {
  if (!(c.CandidateQuad.HasH && c.pFound->size() == 1 && Env.FamilyCount > 0)) return;
  const int w = Env.pFamily->WidthAtBorder;
  BorderLevels Before;
  int Bad = 0;
  if (ReadBorder(c.CandidateQuad.h.h, Env.pImage, w, &Before)) {
    for (int k = 0; k < 4; ++k) Bad |= (Before.SideLevel[k] > 0.3) << k;
  }
  if (Bad == 0 || Bad == 15) return;
  VKA_PROF_SCOPE("tag.side");
  const double One = 2.0 / w;  // a cell, in the tag's [-1, 1] coordinates
  const double u0 = (Bad & 8) ? -1 + One : -1, u1 = (Bad & 2) ? 1 - One : 1;
  const double v0 = (Bad & 1) ? -1 + One : -1, v1 = (Bad & 4) ? 1 - One : 1;
  const double us[4] = {u0, u1, u1, u0}, vs[4] = {v0, v0, v1, v1};
  OwnedQuad Moved;
  QuadFromHomography(c.CandidateQuad.h.h, us, vs, Env.ReversedBorder, &Moved.q);
  RefineEdges(Env.Decimation, Env.WidthAtBorder, Env.pImage, &Moved.q);
  c.pProbe->clear();
  DecodeQuad(Env, Moved, c.pProbe);
  if (c.pProbe->size() == 1 && Moved.HasH) {
    bool Keep = false;
    const Detection &OldDetection = (*c.pFound)[0];
    const Detection &NewDetection = (*c.pProbe)[0];
    BorderLevels After;
    if (NewDetection.Id == OldDetection.Id && ReadBorder(Moved.h.h, Env.pImage, w, &After)) {
      double LevelBefore = 0, LevelAfter = 0;
      for (int k = 0; k < 4; ++k) LevelBefore += Before.SideLevel[k], LevelAfter += After.SideLevel[k];
      Keep = LevelAfter < LevelBefore - 0.2;
    }
    if (Keep) (*c.pFound)[0] = NewDetection;
  }
  c.pProbe->clear();
}

// For a quad that did not decode, adds a detection with three corrected bits if the first family's codes are far enough
// apart and the three wrong cells touch.
// Env: the frame's inputs and switches.
// c: the candidate.
void TryThirdBit(const DecodeEnv &Env, Candidate &c) {
  if (!(Env.RefineQuadEdges && c.pFound->empty() && AllowsThirdBit(Env.pFamily))) return;
  VKA_PROF_SCOPE("tag.thirdbit");
  const float Margin = c.Raw.Valid ? c.Raw.Margin : -1.0f;
  const uint64_t Rcode = c.Raw.Rcode;
  const bool HasH = c.CandidateQuad.HasH;
  const own::Homography h = c.CandidateQuad.h;
  int Id = 0, Rotation = 0;
  if (!(Margin >= 0 && HasH && MatchThreeTouchingBits(*Env.pThirdIndex, Rcode, &Id, &Rotation))) return;
  own::DecodedTag Tag;
  own::Decoder::FillTag(Env.pFamily, Id, 3, Rotation, Margin, h.h, &Tag);
  c.pFound->push_back(own::Decoder::ToDetection(Tag));
}

// Refits a small quad that did not decode from the full-resolution image and tries again.
// Env: the frame's inputs and switches.
// c: the candidate.
void TrySmallRescue(const DecodeEnv &Env, Candidate &c) {
  const DetectedQuad &in = c.Input;
  if (!(Env.SmallRescue && Env.Decimation > 1 && !in.Coarse && in.Gradient >= 60.0f && Env.RefineQuadEdges &&
        c.pFound->empty())) {
    return;
  }
  const geom::Bounds Box = geom::QuadBounds(in.p);
  double Fitted[4][2];
  if (!(Box.Xhi - Box.Xlo <= 40.0 && Box.Yhi - Box.Ylo <= 40.0 &&
        FitSmallQuad(Env.pImage->pData, Env.pImage->Width, Env.pImage->Height, Env.pImage->Stride, Box.Xlo, Box.Ylo, Box.Xhi, Box.Yhi, Fitted))) {
    return;
  }
  VKA_PROF_SCOPE("tag.rescue");
  OwnedQuad Refit;
  for (int k = 0; k < 4; ++k) {
    Refit.q.p[k][0] = static_cast<float>(Fitted[k][0]);
    Refit.q.p[k][1] = static_cast<float>(Fitted[k][1]);
  }
  Refit.q.ReversedBorder = Env.ReversedBorder;
  RefineEdges(Env.Decimation, Env.WidthAtBorder, Env.pImage, &Refit.q);
  DecodeQuad(Env, Refit, c.pFound);
}

// Drops detections with more corrected bits than MaxCorrectedBits() allows; those with exactly three are kept.
// Env: the frame's inputs and switches.
// c: the candidate.
void ApplyFamilyLimits(const DecodeEnv &Env, Candidate &c) {
  for (int j = static_cast<int>(c.pFound->size()) - 1; j >= 0; --j) {
    const Detection &Det = (*c.pFound)[j];
    // the third-bit match is the deliberate exception to the family limit
    if (Det.Hamming > MaxCorrectedBits(Det.pFamily) && Det.Hamming != 3) {
      c.pFound->erase(c.pFound->begin() + j);
    }
  }
}

// Refits each detection's homography to every cell edge of its code, if polish is on.
// Env: the frame's inputs and switches.
// c: the candidate.
void PolishFound(const DecodeEnv &Env, Candidate &c) {
  if (!Env.Polish) return;
  VKA_PROF_SCOPE("tag.polish");
  for (Detection &Det : *c.pFound) {
    if (Env.pPolisher == nullptr || !Env.pPolisher->Add(Env.pImage, &Det)) PolishDetection(Env.pImage, &Det);
  }
  c.Clock.Lap(&c.RefineMs);
}

// How RunSteps ended.
enum class Outcome { kDropped, kMarginGate, kPreCheck, kFinished };

// Runs the decode steps on one candidate and returns how they ended.
// Env: the frame's inputs and switches.
// c: the candidate.
Outcome RunSteps(const DecodeEnv &Env, Candidate &c) {
  if (!NormaliseCandidate(Env, c)) return Outcome::kDropped;

  // Checks on the unrefined quad.
  if (MarginGateRejects(Env, c)) return Outcome::kMarginGate;
  if (PreRefineRejects(Env, c)) return Outcome::kPreCheck;
  c.Unrefined.reset();

  RefineCandidate(Env, c);
  DecodeCandidate(Env, c);

  // Recoveries for a quad that did not decode, or decoded with a side one cell out.
  TryInnerSquare(Env, c);
  TrySideOneOut(Env, c);
  TryThirdBit(Env, c);
  TrySmallRescue(Env, c);

  ApplyFamilyLimits(Env, c);
  PolishFound(Env, c);
  c.Clock.Lap(&c.DecodeMs);
  return Outcome::kFinished;
}

}  // namespace

void TagDecoder::ProcessCandidate(const DecodeEnv &Env, const DetectedQuad &q, size_t i, unsigned Slot) {
  prof::Scope QuadScope("tag.quad");
  Candidate c(Env, q, &m_PerQuad[i], &m_Probe[Slot]);
  c.Index = i;
  RunSteps(Env, c);
  const bool Decoded = !c.pFound->empty();
  QuadScope.SetArg(Decoded ? 1 : 0);
  if (!Env.Timing) return;
  SlotStats &st = m_SlotStats[Slot];
  ++st.Quads;
  if (Decoded) ++st.Decoded;
  st.ProbeMs += c.ProbeMs;
  (Decoded ? st.RefineMsDecoded : st.RefineMsRejected) += c.RefineMs;
  st.DecodeMs += c.DecodeMs;
  st.BusyMs += c.Clock.SinceStartMs();
}

namespace {

// Returns the inputs and switches shared by the candidates of one frame.
// Config: families and settings.
// Decimation: the detector's decimation.
// pImage: the frame; referred to.
// ReversedBorder: the border polarity.
// Timing: whether to time the steps.
// pThirdIndex: the first family's third-bit index.
// Switches: which optional steps run.
// pOwnDecoder: a decoder refreshed with the families.
DecodeEnv MakeDecodeEnv(const TagDecoderConfig &Config, int Decimation, const Image *pImage, bool ReversedBorder, bool Timing,
                        const ThirdBitIndex *pThirdIndex, const DecodeSwitches &Switches, const own::Decoder *pOwnDecoder) {
  DecodeEnv Env;
  Env.pOwn = pOwnDecoder;
  static_cast<DecodeSwitches &>(Env) = Switches;
  Env.RefineQuadEdges = Config.RefineQuadEdges;
  Env.Decimation = Decimation;
  Env.pImage = pImage;
  Env.ReversedBorder = ReversedBorder;
  Env.Timing = Timing;
  Env.pThirdIndex = pThirdIndex;
  Env.FamilyCount = static_cast<int>(Config.pFamilies.size());
  if (Env.FamilyCount > 0) Env.pFamily = Config.pFamilies[0];
  if (Env.pFamily) Env.WidthAtBorder = Env.pFamily->WidthAtBorder;
  if (Env.FamilyCount == 1) {
    Env.MinWhiteCells = Env.pFamily->NumBits;
    for (uint32_t k = 0; k < Env.pFamily->NumCodes; ++k) {
      Env.MinWhiteCells = std::min(Env.MinWhiteCells, std::popcount(Env.pFamily->pCodes[k]));
    }
  }
  return Env;
}

}  // namespace

DecodeEnv TagDecoder::MakeEnv(const Image *pImage, bool ReversedBorder, bool Timing) {
  if (!m_Config.pFamilies.empty()) {
    const Family *pFamily = m_Config.pFamilies[0];
    if (m_ThirdIndex.pFamily != pFamily) BuildThirdBitIndex(pFamily, &m_ThirdIndex);
  }
  DecodeSwitches Switches;
  Switches.SmallRescue = m_SmallRescue;
  Switches.Polish = m_Polish;
  Switches.ProbeMargin = m_ProbeMargin;
  if (!m_pOwnDecoder->Refresh(m_Config.pFamilies, m_Config.DecodeSharpening)) {
    throw std::invalid_argument("TagDecoder: unsupported tag family");
  }
  return MakeDecodeEnv(m_Config, m_Decimation, pImage, ReversedBorder, Timing, &m_ThirdIndex, Switches, m_pOwnDecoder.get());
}

TagDecoder::Stats TagDecoder::SumSlotStats() const {
  Stats DecodeStats;
  unsigned Active = 0;
  double BusySum = 0.0;
  for (const SlotStats &st : m_SlotStats) {
    DecodeStats.Quads += st.Quads;
    DecodeStats.Decoded += st.Decoded;
    DecodeStats.ProbeMs += st.ProbeMs;
    DecodeStats.RefineMsDecoded += st.RefineMsDecoded;
    DecodeStats.RefineMsRejected += st.RefineMsRejected;
    DecodeStats.DecodeMs += st.DecodeMs;
    DecodeStats.BusyMsMax = std::max(DecodeStats.BusyMsMax, st.BusyMs);
    if (st.BusyMs > 0.0) {
      ++Active;
      BusySum += st.BusyMs;
    }
  }
  DecodeStats.BusyMsMean = Active > 0 ? BusySum / Active : 0.0;
  return DecodeStats;
}

const DetectionList &TagDecoder::Decode(const std::vector<DetectedQuad> &Quads, const uint8_t *pGreyFrame,
                                        uint32_t Width, uint32_t Height, bool ReversedBorder) {
  const Image Im{
      .pData = pGreyFrame,
      .Width = static_cast<int32_t>(Width),
      .Height = static_cast<int32_t>(Height),
      .Stride = static_cast<int32_t>(Width),
  };
  return Decode(Quads, Im, ReversedBorder);
}

const DetectionList &TagDecoder::Decode(const std::vector<DetectedQuad> &Quads, const Image &GreyImage,
                                        bool ReversedBorder) {
  m_Detections.clear();
  const Image Im = GreyImage;

  // One scratch list per quad, so tasks share no mutable state.
  if (m_PerQuad.size() < Quads.size()) m_PerQuad.resize(Quads.size());
  for (size_t i = 0; i < Quads.size(); ++i) m_PerQuad[i].clear();

  VKA_PROF_SCOPE("tag.decode_all");
  const bool Timing = prof::Enabled();
  const prof::Ns Wall0 = Timing ? prof::NowNs() : 0;
  if (Timing) m_SlotStats.assign(m_pPool->GetThreads(), SlotStats{});

  DecodeEnv Env = MakeEnv(&Im, ReversedBorder, Timing);
  // The GPU takes candidates from the end of the list while the CPU works from its start.
  if (m_pRefiner != nullptr && Env.RefineQuadEdges &&
      m_pRefiner->Start(Quads, Im, Env.Decimation, Env.WidthAtBorder, ReversedBorder)) {
    Env.pRefiner = m_pRefiner.get();
  }
  std::atomic<uint32_t> Refined{0};
  if (m_pRefiner != nullptr) Env.pRefined = &Refined;
  if (m_pPolisher != nullptr && Env.Polish && m_pPolisher->Begin()) Env.pPolisher = m_pPolisher.get();
  m_pPool->ParallelFor(Quads.size(), [&](size_t i, unsigned Slot) { ProcessCandidate(Env, Quads[i], i, Slot); });
  if (m_pRefiner != nullptr) m_pRefiner->SetRefined(Refined.load());
  if (Env.pPolisher != nullptr) Env.pPolisher->End(&Im, m_pPool.get());

  // Merge in quad order over [0, Quads.size()), as in the reset loop above.
  for (size_t i = 0; i < Quads.size(); ++i) {
    m_Detections.insert(m_Detections.end(), m_PerQuad[i].begin(), m_PerQuad[i].end());
  }

  if (m_pPolisher != nullptr) m_pPolisher->SetTags(m_Detections.size());
  own::Reconcile(&m_Detections);
  own::SortById(&m_Detections);

  if (Timing) {
    m_LastStats = SumSlotStats();
    m_LastStats.WallMs = NsToMs(prof::NowNs() - Wall0);
  }
  return m_Detections;
}

namespace testing {

uint64_t Rotate90(uint64_t w, int NumBits) { return vkat::Rotate90(w, NumBits); }
bool ErrorsConnected(const Family *f, uint64_t Diff) { return vkat::ErrorsConnected(f, Diff); }
void BuildThirdBitIndex(const Family *f, ThirdBitIndex *pIndex) { vkat::BuildThirdBitIndex(f, pIndex); }
bool MatchThreeTouchingBits(const ThirdBitIndex &Index, uint64_t Rcode, int *pId, int *pRotation) {
  return vkat::MatchThreeTouchingBits(Index, Rcode, pId, pRotation);
}
int MaxCorrectedBits(const Family *f) { return vkat::MaxCorrectedBits(f); }

namespace {

// A candidate over the quad with the given corners, with its own scratch arrays.
struct TestRun {
  // Sets up the candidate; throws std::invalid_argument for an unsupported family.
  // Config: families and settings.
  // Decimation: the detector's decimation.
  // pImage: the frame.
  // Corners: the quad in pixels.
  // ReversedBorder: the quad's border polarity.
  // Switches: which optional steps run.
  TestRun(const TagDecoderConfig &Config, int Decimation, const Image *pImage, const double Corners[4][2],
          bool ReversedBorder, const DecodeSwitches &Switches) {
    if (!OwnDecoder.Refresh(Config.pFamilies, Config.DecodeSharpening)) {
      throw std::invalid_argument("unsupported tag family");
    }
    if (!Config.pFamilies.empty()) vkat::BuildThirdBitIndex(Config.pFamilies[0], &ThirdIndex);
    for (int k = 0; k < 4; ++k) {
      Input.p[k][0] = Corners[k][0];
      Input.p[k][1] = Corners[k][1];
    }
    Env = MakeDecodeEnv(Config, Decimation, pImage, ReversedBorder, false, &ThirdIndex, Switches, &OwnDecoder);
    BestCandidate.emplace(Env, Input, &Found, &Probe);
  }

  DetectedQuad Input;
  DetectionList Found;
  DetectionList Probe;
  ThirdBitIndex ThirdIndex;
  own::Decoder OwnDecoder;
  DecodeEnv Env;
  std::optional<Candidate> BestCandidate;
};

}  // namespace

bool PreRefineRejects(const TagDecoderConfig &Config, int Decimation, const Image *pImage, const double Corners[4][2],
                      bool ReversedBorder, const DecodeSwitches &Switches) {
  TestRun Run(Config, Decimation, pImage, Corners, ReversedBorder, Switches);
  return vkat::PreRefineRejects(Run.Env, *Run.BestCandidate);
}

StepResult RunCandidateSteps(const TagDecoderConfig &Config, int Decimation, const Image *pImage,
                             const double Corners[4][2], bool ReversedBorder, const DecodeSwitches &Switches) {
  TestRun Run(Config, Decimation, pImage, Corners, ReversedBorder, Switches);
  StepResult Result;
  Result.Outcome = static_cast<int>(RunSteps(Run.Env, *Run.BestCandidate));
  Result.Count = static_cast<int>(Run.Found.size());
  if (Result.Count > 0) {
    const Detection &Det = Run.Found[0];
    Result.Id = Det.Id;
    Result.Hamming = Det.Hamming;
    for (int k = 0; k < 4; ++k) std::memcpy(Result.Corners[k], Det.p[k], sizeof(Det.p[k]));
  }
  return Result;
}

}  // namespace testing

}  // namespace vkat
