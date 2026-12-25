// Differential test of the in-house decode (OwnDecode) against what upstream libapriltag produced for the same
// quads, recorded in tests/own_decode_vectors.bin by tools/upstream/gen_decode_vectors.cpp: every result must be
// bit-identical (ids, Hamming distance, margins, homographies, centres, corners, raw samples, reconcile and order).
// usage: own_decode_test <random|reconcile|families|corpus|bench|all> <vectors.bin> [corpus-dir [family]]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "DecodeVectors.h"
#include "OwnDecode.h"
#include "test_check.h"
#include "vkapriltag/Family.h"

namespace own = vkat::own;
namespace dv = decode_vectors;

namespace {

// Returns the bit pattern of a double.
// v: the value.
uint64_t Bits(double v) {
  uint64_t b;
  std::memcpy(&b, &v, sizeof(b));
  return b;
}

// Returns the bit pattern of a float.
// v: the value.
uint32_t Bits(float v) {
  uint32_t b;
  std::memcpy(&b, &v, sizeof(b));
  return b;
}

// Returns whether two arrays of doubles are bit-identical.
// a: one array.
// b: the other array.
// n: number of values.
bool SameDoubles(const double *a, const double *b, int n) {
  for (int i = 0; i < n; ++i) {
    if (Bits(a[i]) != Bits(b[i])) return false;
  }
  return true;
}

struct Counters {
  long Quads = 0, Decoded = 0, Multi = 0, Degenerate = 0, RejectedPolarity = 0, Mismatches = 0, Corrected = 0;
};

// An own decoder with the families of a recorded rig.
struct Rig {
  // Builds the rig's families and refreshes the decoder with them; unknown or unsupported families count as failures.
  // Entries: the recorded families.
  // Sharpening: the decode sharpening.
  Rig(const std::vector<dv::RigEntry> &Entries, double Sharpening) {
    OwnFamilies.reserve(Entries.size());
    for (const dv::RigEntry &e : Entries) {
      const vkat::Family *pBase = vkat::Family::ByName(e.Family);
      if (pBase == nullptr) {
        std::printf("FAIL: unknown family %s\n", e.Family.c_str());
        ++testcheck::Failures();
        continue;
      }
      vkat::Family f = *pBase;
      f.ReversedBorder = e.Reversed;
      f.MaxHamming = e.Bits;
      OwnFamilies.push_back(f);
      pOwnPointers.push_back(&OwnFamilies.back());
    }
    if (!OwnDecoder.Refresh(pOwnPointers, Sharpening)) {
      std::printf("FAIL: own decoder does not support the families\n");
      ++testcheck::Failures();
    }
  }
  Rig(const Rig &) = delete;
  Rig &operator=(const Rig &) = delete;

  // Returns the position of a family in the rig, or -1.
  // f: a pointer into pOwnPointers.
  int Index(const vkat::Family *f) const {
    for (size_t i = 0; i < pOwnPointers.size(); ++i) {
      if (pOwnPointers[i] == f) return static_cast<int>(i);
    }
    return -1;
  }

  std::vector<vkat::Family> OwnFamilies;
  std::vector<const vkat::Family *> pOwnPointers;
  own::Decoder OwnDecoder;
};

// Decodes a recorded quad with the own decoder and compares everything with the recording.
// TestRig: the decoder and families of the case.
// c: the recorded case.
// Oim: the image of the case.
// pCounters: the counts to add to.
void CompareCase(const Rig &TestRig, const dv::Case &c, const vkat::Image &Oim, Counters *pCounters) {
  ++pCounters->Quads;
  const dv::Expect &e = c.Expected;
  own::Homography h = {};
  own::RawSample First;
  own::DecodedTag Tags[own::Decoder::kMaxFamilies];
  const int n = TestRig.OwnDecoder.Decode(c.p, c.Reversed, &Oim, &h, &First, Tags);

  bool ok = true;
  const char *pWhy = "";
  if ((n >= 0) != e.HValid) ok = false, pWhy = "homography validity";
  if (ok && e.HValid && !SameDoubles(h.h, e.h, 9)) ok = false, pWhy = "homography bits";
  if (n < 0) ++pCounters->Degenerate;
  const int up_n = static_cast<int>(e.Detections.size());
  if (ok && std::max(n, 0) != up_n) ok = false, pWhy = "detection count";
  for (int i = 0; ok && i < up_n; ++i) {
    const dv::Det &d = e.Detections[i];
    const own::DecodedTag &t = Tags[i];
    if (d.Family != TestRig.Index(t.pFamily) || d.Id != t.Id) ok = false, pWhy = "id";
    else if (d.Hamming != t.Hamming) ok = false, pWhy = "hamming";
    else if (Bits(d.Margin) != Bits(t.Margin)) ok = false, pWhy = "margin";
    else if (!SameDoubles(d.h, t.h, 9)) ok = false, pWhy = "detection homography";
    else if (!SameDoubles(d.c, t.c, 2)) ok = false, pWhy = "centre";
    else if (!SameDoubles(&d.p[0][0], &t.p[0][0], 8)) ok = false, pWhy = "corner";
    if (!ok) std::printf("  detail: recorded id %d ham %d margin %.9g, own id %d ham %d margin %.9g\n", d.Id, d.Hamming, d.Margin, t.Id, t.Hamming, t.Margin);
  }
  for (const dv::Det &d : e.Detections) pCounters->Corrected += d.Hamming > 0;
  if (up_n > 0) ++pCounters->Decoded;
  if (up_n > 1) ++pCounters->Multi;

  // the raw sample of the first family of the polarity
  own::Homography sh = {};
  own::RawSample Raw;
  const bool SampleH = TestRig.OwnDecoder.SampleCode(c.p, c.Reversed, &Oim, &sh, &Raw);
  const float OwnMargin = Raw.Valid ? Raw.Margin : -1.0f;
  if (SampleH != e.Valid) ok = false, pWhy = "sample homography validity";
  if (ok && SampleH && !SameDoubles(sh.h, e.sh, 9)) ok = false, pWhy = "sample homography bits";
  if (ok && SampleH && Bits(OwnMargin) != Bits(e.Margin)) {
    ok = false, pWhy = "sample margin";
    std::printf("  detail: recorded margin %.9g, own %.9g\n", e.Margin, OwnMargin);
  }
  if (ok && SampleH && Raw.Rcode != e.Code) {
    ok = false, pWhy = "sample code";
    std::printf("  detail: recorded rcode %llx, own %llx\n", static_cast<unsigned long long>(e.Code), static_cast<unsigned long long>(Raw.Rcode));
  }
  // the first family's sample inside the decode is the same read
  if (ok && n >= 0 && SampleH && !(First.Valid == Raw.Valid && Bits(First.Margin) == Bits(Raw.Margin) && First.Rcode == Raw.Rcode)) ok = false, pWhy = "decode sample";
  if (SampleH && !Raw.Valid) ++pCounters->RejectedPolarity;

  if (!ok) {
    ++pCounters->Mismatches;
    if (pCounters->Mismatches <= 10) {
      const float(*p)[2] = c.p;
      std::printf("MISMATCH (%s: %s) corners %.9g %.9g  %.9g %.9g  %.9g %.9g  %.9g %.9g rev=%d: recorded n=%d own n=%d\n",
                  dv::kKindNames[c.Kind], pWhy, p[0][0], p[0][1], p[1][0], p[1][1], p[2][0], p[2][1], p[3][0], p[3][1],
                  c.Reversed, up_n, n);
    }
  }
}

// Runs and checks every case of a category.
// f: the recorded results.
// CaseCategory: dv::kRandom or dv::kCorpus.
// Corpus: the directory of the recorded image files.
// pOnlyFamily: the only family to run, by name; null runs all.
// Sharpening: the decode sharpening of the own decoder.
void RunCases(const dv::File &f, uint8_t CaseCategory, const std::string &Corpus, const char *pOnlyFamily, double Sharpening) {
  Counters Total;
  std::map<std::string, Counters> PerFamily;
  size_t CachedImage = SIZE_MAX;
  std::vector<uint8_t> PixelData;
  int w = 0, h = 0;
  std::vector<std::unique_ptr<Rig>> pRigs(f.Rigs.size());
  for (const dv::Case &c : f.Cases) {
    if (c.CaseCategory != CaseCategory) continue;
    if (pOnlyFamily && f.Rigs[c.Rig][0].Family != pOnlyFamily) continue;
    if (!pRigs[c.Rig]) pRigs[c.Rig] = std::make_unique<Rig>(f.Rigs[c.Rig], Sharpening);
    if (CachedImage != c.ImageIndex) {
      PixelData = dv::Pixels(f.Images[c.ImageIndex], Corpus, &w, &h);
      CachedImage = c.ImageIndex;
      if (PixelData.empty()) {
        std::printf("FAIL: cannot load %s\n", f.Images[c.ImageIndex].Path.c_str());
        ++testcheck::Failures();
        continue;
      }
    }
    if (PixelData.empty()) continue;
    const vkat::Image Oim{PixelData.data(), w, h, w};
    Counters One;
    CompareCase(*pRigs[c.Rig], c, Oim, &One);
    Counters &Fam = PerFamily[f.Rigs[c.Rig][0].Family];
    for (Counters *t : {&Total, &Fam}) {
      t->Quads += One.Quads, t->Decoded += One.Decoded, t->Multi += One.Multi, t->Degenerate += One.Degenerate;
      t->RejectedPolarity += One.RejectedPolarity, t->Mismatches += One.Mismatches, t->Corrected += One.Corrected;
    }
  }
  if (CaseCategory == dv::kRandom) {
    for (const auto &[Name, Fam] : PerFamily) {
      std::printf("  %-18s quads %6ld  decoded %5ld (corrected %ld, two families %ld)  degenerate %ld  polarity-rejected %ld  mismatches %ld\n",
                  Name.c_str(), Fam.Quads, Fam.Decoded, Fam.Corrected, Fam.Multi, Fam.Degenerate, Fam.RejectedPolarity, Fam.Mismatches);
    }
  }
  std::printf("%s: %ld recorded attempts, %ld decoded, %ld degenerate, %ld mismatches\n",
              CaseCategory == dv::kRandom ? "random" : "corpus", Total.Quads, Total.Decoded, Total.Degenerate, Total.Mismatches);
  CHECK(Total.Mismatches == 0);
  CHECK(Total.Decoded > (pOnlyFamily ? 30 : CaseCategory == dv::kRandom ? 400 : 500));
  CHECK(Total.Quads > (pOnlyFamily ? 100 : 1000));
}

// ---------------------------------------------------------------- reconcile

// Returns the detection of a recorded reconcile input.
// f: its family.
// d: the recorded values.
vkat::Detection MakeOwnDetection(const vkat::Family *f, const dv::ReconcileDet &d) {
  vkat::Detection Decoded;
  Decoded.pFamily = f;
  Decoded.Id = d.Id;
  Decoded.Hamming = d.Hamming;
  Decoded.DecisionMargin = d.Margin;
  for (int k = 0; k < 4; ++k) Decoded.p[k][0] = d.p[k][0], Decoded.p[k][1] = d.p[k][1];
  return Decoded;
}

// Returns whether a detection has the corners and id of a recorded one.
// y: the detection.
// x: the recorded one.
// Full: also compare the Hamming distance and the margin.
bool SameAs(const vkat::Detection &y, const dv::ReconcileDet &x, bool Full) {
  double p[4][2];
  for (int k = 0; k < 4; ++k) p[k][0] = x.p[k][0], p[k][1] = x.p[k][1];
  if (std::memcmp(p, y.p, sizeof(p)) != 0 || x.Id != y.Id) return false;
  return !Full || (x.Hamming == y.Hamming && Bits(x.Margin) == Bits(y.DecisionMargin));
}

// Checks that reconciling and sorting by id give the recorded survivors and order.
// f: the recorded results.
void TestReconcile(const dv::File &f) {
  Rig TestRig({{"tag36h11", false, 2}, {"tag25h9", false, 2}}, 0.25);
  long Sets = 0, Removed = 0, Mismatches = 0;
  for (const dv::ReconcileSet &s : f.Reconcile) {
    vkat::DetectionList b;
    for (const dv::ReconcileDet &d : s.Detections) b.push_back(MakeOwnDetection(TestRig.pOwnPointers[d.Family], d));
    own::Reconcile(&b);
    ++Sets;
    Removed += static_cast<long>(s.Detections.size() - s.Kept.size());
    const char *pStage = nullptr;
    size_t at = 0;
    if (b.size() != s.Kept.size()) pStage = "survivor count";
    for (size_t i = 0; !pStage && i < b.size(); ++i) {
      const dv::ReconcileDet &x = s.Detections[s.Kept[i]];
      if (!(SameAs(b[i], x, true) && TestRig.Index(b[i].pFamily) == x.Family)) pStage = "survivors", at = i;
    }
    // The expected id order: a stable sort of the recorded survivors (qsort's order for equal ids is not portable).
    std::vector<uint8_t> Expected = s.Kept;
    std::stable_sort(Expected.begin(), Expected.end(), [&](uint8_t l, uint8_t r) { return s.Detections[l].Id < s.Detections[r].Id; });
    if (!pStage) {
      own::SortById(&b);
      for (size_t i = 0; !pStage && i < b.size(); ++i) {
        if (!SameAs(b[i], s.Detections[Expected[i]], false)) pStage = "id order", at = i;
      }
    }
    if (pStage && ++Mismatches <= 5) {
      std::printf("MISMATCH reconcile set %ld (%s, position %zu): own ids", Sets - 1, pStage, at);
      for (const vkat::Detection &d : b) std::printf(" %d", d.Id);
      std::printf("; expected survivors");
      for (uint8_t k : s.Kept) std::printf(" %d", s.Detections[k].Id);
      std::printf("; recorded sorted");
      for (uint8_t k : s.Sorted) std::printf(" %d", s.Detections[k].Id);
      std::printf("\n");
    }
  }
  std::printf("reconcile: %ld sets, %ld detections removed, %ld mismatches\n", Sets, Removed, Mismatches);
  CHECK(Mismatches == 0);
  CHECK(Removed > 1000);
}

// ---------------------------------------------------------------- family tables

// Checks that every built-in family equals the table upstream builds for the same name (fields and a hash of the
// tables).
// f: the recorded results.
void TestFamilies(const dv::File &f) {
  long Checked = 0;
  CHECK(f.Families.size() == vkat::Family::All().size());
  for (const dv::FamilyRecord &r : f.Families) {
    const vkat::Family *pOwnFamily = vkat::Family::ByName(r.Name);
    CHECK(pOwnFamily != nullptr);
    if (!pOwnFamily) continue;
    const bool Same = r.Name == pOwnFamily->pName && pOwnFamily->NumCodes == r.NumCodes && pOwnFamily->NumBits == r.NumBits &&
                      pOwnFamily->WidthAtBorder == r.WidthAtBorder && pOwnFamily->TotalWidth == r.TotalWidth &&
                      pOwnFamily->ReversedBorder == r.ReversedBorder && pOwnFamily->h == r.h && pOwnFamily->MaxHamming == 2 &&
                      dv::FamilyHash(pOwnFamily->pCodes, pOwnFamily->NumCodes, pOwnFamily->pBitX, pOwnFamily->pBitY, pOwnFamily->NumBits) == r.Hash;
    if (!Same) std::printf("MISMATCH family %s\n", r.Name.c_str());
    CHECK(Same);
    Checked += r.NumCodes;
  }
  CHECK(vkat::Family::ByName("tag99h99") == nullptr);
  std::printf("families: %zu families, %ld codes compared\n", f.Families.size(), Checked);
}

// ---------------------------------------------------------------- speed of the decode attempts

// Returns the time of the steady clock in seconds.
double Seconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Replays the recorded corpus attempts of tag36h11 through the own decode and prints the rate.
// f: the recorded results.
// Corpus: the directory of the recorded image files.
void Bench(const dv::File &f, const std::string &Corpus) {
  struct Frame {
    std::vector<uint8_t> PixelData;
    int w, h;
    std::vector<const dv::Case *> pQuads;
  };
  std::vector<Frame> Frames;
  std::map<uint32_t, size_t> Index;
  for (const dv::Case &c : f.Cases) {
    if (c.CaseCategory != dv::kCorpus || f.Rigs[c.Rig][0].Family != "tag36h11") continue;
    auto it = Index.find(c.ImageIndex);
    if (it == Index.end()) {
      Frame fr;
      fr.PixelData = dv::Pixels(f.Images[c.ImageIndex], Corpus, &fr.w, &fr.h);
      Frames.push_back(std::move(fr));
      it = Index.emplace(c.ImageIndex, Frames.size() - 1).first;
    }
    Frames[it->second].pQuads.push_back(&c);
  }
  Rig TestRig({{"tag36h11", false, 2}}, 0.25);
  long Attempts = 0;
  for (const Frame &fr : Frames) Attempts += static_cast<long>(fr.pQuads.size());
  std::printf("bench: %ld recorded tag36h11 attempts over %zu frames\n", Attempts, Frames.size());
  for (int Round = 0; Round < 5; ++Round) {
    long Sink = 0;
    const double t0 = Seconds();
    for (const Frame &fr : Frames) {
      const vkat::Image Oim{fr.PixelData.data(), fr.w, fr.h, fr.w};
      for (const dv::Case *q : fr.pQuads) {
        own::DecodedTag Tags[own::Decoder::kMaxFamilies];
        own::Homography h;
        Sink += std::max(TestRig.OwnDecoder.Decode(q->p, q->Reversed, &Oim, &h, nullptr, Tags), 0);
      }
    }
    const double t = Seconds() - t0;
    std::printf("  round %d: %.0f attempts/s  [%ld]\n", Round, Attempts / t, Sink);
  }
}

}  // namespace

// Runs the named comparison. Returns 0 on success, 1 on a failure or unreadable vectors and 2 on bad arguments.
// Argc: number of command-line arguments.
// pArgv: the program name, the group, the vector file, optionally the corpus directory and one family.
int main(int Argc, char **pArgv) {
  const std::string Which = Argc > 1 ? pArgv[1] : "all";
  if (Argc < 3) {
    std::printf("usage: own_decode_test <random|reconcile|families|corpus|bench|all> <vectors.bin> [corpus-dir [family]]\n");
    return 2;
  }
  dv::File f;
  try {
    f = dv::Read(pArgv[2]);
  } catch (const std::exception &e) {
    std::printf("FAIL: %s\n", e.what());
    return 1;
  }
  const std::string Corpus = Argc > 3 ? pArgv[3] : "";
  const char *pOnlyFamily = Argc > 4 && pArgv[4][0] ? pArgv[4] : nullptr;
  // Lets a ctest entry prove that the comparison can fail.
  const double Sharpening = std::getenv("OWN_DECODE_TEST_SABOTAGE") ? 0.3 : 0.25;
  bool Ran = false;
  if (Which == "all" || Which == "random") RunCases(f, dv::kRandom, Corpus, pOnlyFamily, Sharpening), Ran = true;
  if (Which == "all" || Which == "reconcile") TestReconcile(f), Ran = true;
  if (Which == "all" || Which == "families") TestFamilies(f), Ran = true;
  if ((Which == "all" || Which == "corpus") && !Corpus.empty()) RunCases(f, dv::kCorpus, Corpus, nullptr, Sharpening), Ran = true;
  if (Which == "bench") Bench(f, Corpus), Ran = true;
  if (!Ran) {
    std::printf("usage: own_decode_test <random|reconcile|families|corpus|bench|all> <vectors.bin> [corpus-dir [family]]\n");
    return 2;
  }
  if (testcheck::Failures() != 0) {
    std::printf("%d check(s) failed\n", testcheck::Failures());
    return 1;
  }
  std::printf("ok\n");
  return 0;
}
