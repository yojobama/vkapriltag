// Records what the patched upstream libapriltag decodes for a deterministic set of quads, as the test vectors
// tests/own_decode_vectors.bin that tests/own_decode_test.cpp compares the library's decode against.
// usage: gen_decode_vectors <corpus-dir> <quads-file> <out.bin> [scenes-per-rig [reconcile-sets]]
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "DecodeVectors.h"
#include "OwnDecode.h"
#include "upstream/UpstreamAdapter.h"

extern "C" {
#include "common/g2d.h"
#include "common/matd.h"
// Exposed by tools/upstream/patches/apriltag-expose-decode-steps.patch and apriltag-expose-code-probe.patch.
void quad_decode_index(apriltag_detector_t *td, struct quad *pQuadOriginal, image_u8_t *pImage, image_u8_t *pImageSamples,
                       zarray_t *pDetections);
void reconcile_detections(zarray_t *pDetections, zarray_t *pPoly0, zarray_t *pPoly1);
float quad_sample_code(apriltag_detector_t *td, struct quad *pQuadOriginal, image_u8_t *pImage, uint64_t *pRcode);
}

namespace own = vkat::own;
namespace dv = decode_vectors;

namespace {

const char *const kFamilies[] = {"tag36h11",         "tag25h9",          "tag16h5",         "tagCircle21h7",
                                 "tagCircle49h12",   "tagStandard41h12", "tagStandard52h13", "tagCustom48h12"};

// The most wrong bits the table is built for: large tables stay at what fits in memory.
int MaxBitsFor(const apriltag_family_t *f, int Wanted) {
  if (f->nbits >= 41) return std::min(Wanted, 1);
  if (f->nbits >= 25) return std::min(Wanted, 2);
  return Wanted;
}

// An upstream detector with the given families, each with its own polarity and corrected-bit limit.
struct Rig {
  explicit Rig(std::vector<dv::RigEntry> *pEntries) : td(apriltag_detector_create()) {
    for (dv::RigEntry &e : *pEntries) {
      apriltag_family_t *f = upstream::CreateFamily(e.Family.c_str());
      f->reversed_border = e.Reversed;
      e.Bits = MaxBitsFor(f, e.Bits);
      apriltag_detector_add_family_bits(td, f, e.Bits);
      Families.push_back({f, e.Family});
    }
    td->decode_sharpening = 0.25;
  }
  ~Rig() {
    apriltag_detector_destroy(td);
    for (auto &f : Families) upstream::DestroyFamily(f.first, f.second.c_str());
  }
  Rig(const Rig &) = delete;
  Rig &operator=(const Rig &) = delete;

  int Index(const apriltag_family_t *f) const {
    for (size_t i = 0; i < Families.size(); ++i) {
      if (Families[i].first == f) return static_cast<int>(i);
    }
    return -1;
  }

  apriltag_detector_t *td;
  std::vector<std::pair<apriltag_family_t *, std::string>> Families;
};

// The decode and the raw sample of one quad, as upstream gives them.
dv::Expect Record(Rig &TestRig, image_u8_t *pImage, const float p[4][2], bool Reversed) {
  dv::Expect e;
  struct quad up = {};
  std::memcpy(up.p, p, sizeof(up.p));
  up.reversed_border = Reversed;
  zarray_t *pDetections = zarray_create(sizeof(apriltag_detection_t *));
  quad_decode_index(TestRig.td, &up, pImage, nullptr, pDetections);
  e.HValid = up.H != nullptr;
  if (up.H) std::memcpy(e.h, up.H->data, sizeof(e.h));
  for (int i = 0; i < zarray_size(pDetections); ++i) {
    apriltag_detection_t *d;
    zarray_get(pDetections, i, &d);
    dv::Det r;
    r.Family = static_cast<uint8_t>(TestRig.Index(d->family));
    r.Id = d->id;
    r.Hamming = d->hamming;
    r.Margin = d->decision_margin;
    std::memcpy(r.h, d->H->data, sizeof(r.h));
    std::memcpy(r.c, d->c, sizeof(r.c));
    std::memcpy(r.p, d->p, sizeof(r.p));
    e.Detections.push_back(r);
    apriltag_detection_destroy(d);
  }
  zarray_destroy(pDetections);
  if (up.H) matd_destroy(up.H);

  struct quad Probe = {};
  std::memcpy(Probe.p, p, sizeof(Probe.p));
  Probe.reversed_border = Reversed;
  uint64_t Code = 0;
  e.Margin = quad_sample_code(TestRig.td, &Probe, pImage, &Code);
  e.Code = Code;
  e.Valid = Probe.H != nullptr;
  if (Probe.H) std::memcpy(e.sh, Probe.H->data, sizeof(e.sh)), matd_destroy(Probe.H);
  return e;
}

// ---------------------------------------------------------------- scene rendering

constexpr int kSize = 256;

struct Scene {
  std::vector<uint8_t> Pix;
  Scene() : Pix(size_t(kSize) * kSize, 128) {}
};

bool Invert3(const double *h, double *pInv) {
  const double a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7], i = h[8];
  const double FrameDetection = a * (e * i - f * hh) - b * (d * i - f * g) + c * (d * hh - e * g);
  if (std::fabs(FrameDetection) < 1e-18) return false;
  pInv[0] = (e * i - f * hh) / FrameDetection;
  pInv[1] = (c * hh - b * i) / FrameDetection;
  pInv[2] = (b * f - c * e) / FrameDetection;
  pInv[3] = (f * g - d * i) / FrameDetection;
  pInv[4] = (a * i - c * g) / FrameDetection;
  pInv[5] = (c * d - a * f) / FrameDetection;
  pInv[6] = (d * hh - e * g) / FrameDetection;
  pInv[7] = (b * g - a * hh) / FrameDetection;
  pInv[8] = (a * e - b * d) / FrameDetection;
  return true;
}

// Draws the tag whose border square maps through h (tag coordinates [-1, 1] to pixels) onto the scene.
void DrawTag(Scene *pScene, apriltag_family_t *f, int Id, const double *h, double Black, double White, double Shade,
             double Sigma, double Noise, std::mt19937_64 &Rng) {
  image_u8_t *pTag = apriltag_to_image(f, static_cast<uint32_t>(Id));
  const int tw = f->total_width, w = f->width_at_border, Start = (tw - w) / 2;
  double Inv[9];
  if (!Invert3(h, Inv)) {
    image_u8_destroy(pTag);
    return;
  }
  std::vector<float> Img(size_t(kSize) * kSize);
  std::normal_distribution<double> Gauss(0, 1);
  for (int y = 0; y < kSize; ++y) {
    for (int x = 0; x < kSize; ++x) {
      double Acc = 0;
      for (int sy = 0; sy < 3; ++sy) {
        for (int sx = 0; sx < 3; ++sx) {
          double u, v;
          own::Project(Inv, x + (sx + 0.5) / 3, y + (sy + 0.5) / 3, &u, &v);
          const int cu = static_cast<int>(std::floor((u + 1) / 2 * w + Start));
          const int cv = static_cast<int>(std::floor((v + 1) / 2 * w + Start));
          if (cu < 0 || cv < 0 || cu >= tw || cv >= tw) {
            Acc += White;
          } else {
            Acc += Black + (White - Black) * pTag->buf[cv * pTag->stride + cu] / 255.0;
          }
        }
      }
      Img[size_t(y) * kSize + x] = float(Acc / 9);
    }
  }
  image_u8_destroy(pTag);
  if (Sigma > 0) {
    const int r = int(std::ceil(3 * Sigma));
    std::vector<float> k(2 * r + 1), Tmp(Img.size());
    float Sum = 0;
    for (int i = -r; i <= r; ++i) Sum += k[i + r] = float(std::exp(-0.5 * i * i / (Sigma * Sigma)));
    for (float &t : k) t /= Sum;
    for (int Pass = 0; Pass < 2; ++Pass) {
      for (int y = 0; y < kSize; ++y) {
        for (int x = 0; x < kSize; ++x) {
          float a = 0;
          for (int i = -r; i <= r; ++i) {
            const int xx = Pass == 0 ? std::clamp(x + i, 0, kSize - 1) : x, yy = Pass == 1 ? std::clamp(y + i, 0, kSize - 1) : y;
            a += k[i + r] * Img[size_t(yy) * kSize + xx];
          }
          Tmp[size_t(y) * kSize + x] = a;
        }
      }
      Img.swap(Tmp);
    }
  }
  for (int y = 0; y < kSize; ++y) {
    for (int x = 0; x < kSize; ++x) {
      double v = Img[size_t(y) * kSize + x] * (1.0 + Shade * (x / double(kSize) - 0.5));
      if (Noise > 0) v += Noise * Gauss(Rng);
      pScene->Pix[size_t(y) * kSize + x] = uint8_t(std::clamp(int(std::lround(v)), 0, 255));
    }
  }
}

void BorderCorners(const own::Homography &h, float p[4][2]) {
  const double c[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
  for (int k = 0; k < 4; ++k) {
    double x, y;
    own::Project(h.h, c[k][0], c[k][1], &x, &y);
    p[k][0] = static_cast<float>(x);
    p[k][1] = static_cast<float>(y);
  }
}

// A random pose: a square of the given side, turned, with its corners moved by up to `Jitter` of the side.
void RandomCorners(std::mt19937_64 &Rng, double Side, double Jitter, float p[4][2]) {
  std::uniform_real_distribution<double> u(0, 1);
  const double cx = u(Rng) * kSize, cy = u(Rng) * kSize, a = u(Rng) * 6.283185307179586;
  const double Base[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
  for (int k = 0; k < 4; ++k) {
    const double x = Base[k][0] * Side / 2, y = Base[k][1] * Side / 2;
    p[k][0] = float(cx + x * std::cos(a) - y * std::sin(a) + (u(Rng) - 0.5) * 2 * Jitter * Side);
    p[k][1] = float(cy + x * std::sin(a) + y * std::cos(a) + (u(Rng) - 0.5) * 2 * Jitter * Side);
  }
}

// ---------------------------------------------------------------- the vector file

struct Builder {
  dv::File VectorFile;

  uint32_t AddImage(dv::Image Im) {
    VectorFile.Images.push_back(std::move(Im));
    return static_cast<uint32_t>(VectorFile.Images.size() - 1);
  }
  dv::Image Fill(int w, int h, uint8_t v) {
    dv::Image Im;
    Im.Kind = dv::ImageKind::kFill;
    Im.w = w, Im.h = h, Im.Fill = v;
    return Im;
  }
};

// Stores the scene as a crop around `Box` (x0, y0, x1, y1), dilated; the rest of the frame is zeros.
dv::Image CropImage(const Scene &SourceScene, const float Box[4]) {
  const float ex = Box[2] - Box[0], ey = Box[3] - Box[1];
  const float Pad = 0.12f * std::max(ex, ey) + 5;
  int x0 = std::max(0, int(std::floor(Box[0] - Pad))), y0 = std::max(0, int(std::floor(Box[1] - Pad)));
  int x1 = std::min(kSize, int(std::ceil(Box[2] + Pad))), y1 = std::min(kSize, int(std::ceil(Box[3] + Pad)));
  if (x1 <= x0 || y1 <= y0) x0 = y0 = 0, x1 = y1 = 1;
  dv::Image Im;
  Im.Kind = dv::ImageKind::kCrop;
  Im.w = Im.h = kSize;
  Im.x0 = x0, Im.y0 = y0, Im.cw = x1 - x0, Im.ch = y1 - y0;
  Im.Crop.resize(size_t(Im.cw) * Im.ch);
  for (int y = 0; y < Im.ch; ++y) std::memcpy(&Im.Crop[size_t(y) * Im.cw], &SourceScene.Pix[size_t(y0 + y) * kSize + x0], Im.cw);
  return Im;
}

// Runs the quad on the stored image with the upstream rig and appends the case.
void AddCase(Builder &b, Rig &TestRig, uint16_t RigIndex, uint32_t ImageIndex, const float p[4][2], bool Reversed,
             uint8_t Kind, uint8_t CaseCategory, std::vector<uint8_t> &PixelData, int w, int h) {
  dv::Case c;
  c.CaseCategory = CaseCategory;
  c.Kind = Kind;
  c.Rig = RigIndex;
  c.ImageIndex = ImageIndex;
  std::memcpy(c.p, p, sizeof(c.p));
  c.Reversed = Reversed;
  image_u8_t Im{w, h, w, PixelData.data()};
  c.Expected = Record(TestRig, &Im, p, Reversed);
  b.VectorFile.Cases.push_back(std::move(c));
}

void GenerateRandom(Builder &b, int ScenesPerRig) {
  std::mt19937_64 Rng(12345);
  std::uniform_real_distribution<double> u(0, 1);
  std::normal_distribution<double> Gauss(0, 1);
  const struct {
    bool Reversed;
    int Bits;
  } Variants[] = {{false, 2}, {true, 1}, {false, 0}, {true, 3}};
  const uint32_t Blank = b.AddImage(b.Fill(kSize, kSize, 128));
  std::vector<uint8_t> BlankPx(size_t(kSize) * kSize, 128);
  for (const char *pName : kFamilies) {
    for (const auto &v : Variants) {
      for (int Pair = 0; Pair < 2; ++Pair) {
        std::vector<dv::RigEntry> Entries = {{pName, v.Reversed, v.Bits}};
        if (Pair == 1) {
          if (!std::strcmp(pName, "tag16h5")) continue;
          Entries.push_back({"tag16h5", v.Reversed, 1});
        }
        Rig TestRig(&Entries);
        b.VectorFile.Rigs.push_back(Entries);
        const uint16_t RigIndex = static_cast<uint16_t>(b.VectorFile.Rigs.size() - 1);
        apriltag_family_t *f = TestRig.Families[0].first;
        for (int s = 0; s < ScenesPerRig; ++s) {
          Scene SourceScene;
          const double Side = std::exp(std::log(14.0) + u(Rng) * (std::log(150.0) - std::log(14.0)));
          float Corners[4][2];
          RandomCorners(Rng, Side, s % 3 == 0 ? 0.0 : 0.12, Corners);
          own::Homography hq;
          if (!own::ComputeHomography(Corners, &hq)) continue;
          const double Black = u(Rng) * 70, White = 150 + u(Rng) * 105;
          const int Id = int(Rng() % f->ncodes);
          DrawTag(&SourceScene, f, Id, hq.h, Black, White, (u(Rng) - 0.5) * 0.8, (s % 4 == 0) ? 0 : u(Rng) * 2.0,
                  (s % 5 == 0) ? 0 : u(Rng) * 12, Rng);
          float p[4][2];
          BorderCorners(hq, p);
          struct Pending {
            float q[4][2];
            bool Reversed;
            uint8_t Kind;
          };
          std::vector<Pending> PendingCases;
          auto Add = [&](const float q[4][2], bool Rev, uint8_t Kind) {
            Pending pd;
            std::memcpy(pd.q, q, sizeof(pd.q));
            pd.Reversed = Rev, pd.Kind = Kind;
            PendingCases.push_back(pd);
          };
          Add(p, v.Reversed, 0);
          const double Sigmas[] = {0.2, 0.6, 1.5, 3.0};
          for (double sg : Sigmas) {
            float q[4][2];
            for (int k = 0; k < 4; ++k) {
              q[k][0] = float(p[k][0] + sg * Gauss(Rng));
              q[k][1] = float(p[k][1] + sg * Gauss(Rng));
            }
            Add(q, v.Reversed, 1);
          }
          float Rolled[4][2];
          for (int k = 0; k < 4; ++k) std::memcpy(Rolled[k], p[(k + 1) % 4], sizeof(Rolled[k]));
          Add(Rolled, v.Reversed, 2);
          Add(p, !v.Reversed, 3);
          // the crop covers the exact, perturbed and rolled quads
          float Box[4] = {1e30f, 1e30f, -1e30f, -1e30f};
          for (const Pending &pd : PendingCases) {
            for (int k = 0; k < 4; ++k) {
              Box[0] = std::min(Box[0], pd.q[k][0]), Box[1] = std::min(Box[1], pd.q[k][1]);
              Box[2] = std::max(Box[2], pd.q[k][0]), Box[3] = std::max(Box[3], pd.q[k][1]);
            }
          }
          float Junk[4][2];
          for (int k = 0; k < 4; ++k) {
            Junk[k][0] = float(u(Rng) * (kSize + 40) - 20);
            Junk[k][1] = float(u(Rng) * (kSize + 40) - 20);
          }
          Add(Junk, v.Reversed, 4);
          const uint32_t ImageIndex = b.AddImage(CropImage(SourceScene, Box));
          int w, h;
          std::vector<uint8_t> px = dv::Pixels(b.VectorFile.Images[ImageIndex], "", &w, &h);
          for (const Pending &pd : PendingCases) AddCase(b, TestRig, RigIndex, ImageIndex, pd.q, pd.Reversed, pd.Kind, dv::kRandom, px, w, h);
          // a quad of the right size and place on a scene of noise
          dv::Image Noise;
          Noise.Kind = dv::ImageKind::kNoise;
          Noise.w = Noise.h = kSize;
          Noise.Seed = Rng();
          const uint32_t NoiseIndex = b.AddImage(Noise);
          std::vector<uint8_t> Npx = dv::Pixels(b.VectorFile.Images[NoiseIndex], "", &w, &h);
          AddCase(b, TestRig, RigIndex, NoiseIndex, p, v.Reversed, 5, dv::kRandom, Npx, w, h);
        }
        const float Degenerate[][4][2] = {
            {{50, 50}, {50, 50}, {50, 50}, {50, 50}},
            {{10, 10}, {100, 10}, {100, 10}, {10, 100}},
            {{10, 10}, {50, 50}, {90, 90}, {130, 130}},
            {{10, 10}, {100, 10}, {100, 100}, {10, 100}},
            {{-100000, -100000}, {100000, -100000}, {100000, 100000}, {-100000, 100000}},
            {{1e20f, 1e20f}, {1e20f, 2e20f}, {2e20f, 2e20f}, {2e20f, 1e20f}},
            {{0, 0}, {255, 0}, {255, 255}, {0, 255}},
            {{-3, -3}, {300, -3}, {300, 300}, {-3, 300}},
        };
        for (const auto &d : Degenerate) {
          AddCase(b, TestRig, RigIndex, Blank, d, v.Reversed, 6, dv::kRandom, BlankPx, kSize, kSize);
          AddCase(b, TestRig, RigIndex, Blank, d, !v.Reversed, 6, dv::kRandom, BlankPx, kSize, kSize);
        }
      }
    }
  }
}

// ---------------------------------------------------------------- recorded corpus attempts

std::vector<std::string> ReadLines(const std::string &Path) {
  std::vector<std::string> Lines;
  std::ifstream in(Path);
  std::string Line;
  while (std::getline(in, Line)) {
    if (!Line.empty() && Line.back() == '\r') Line.pop_back();
    if (!Line.empty()) Lines.push_back(Line);
  }
  return Lines;
}

void GenerateCorpus(Builder &b, const std::string &Corpus, const std::string &QuadsFile) {
  std::vector<std::string> Lines = ReadLines(QuadsFile);
  std::vector<std::string> Images;
  std::unique_ptr<Rig> pRig;
  uint16_t RigIndex = 0;
  uint32_t ImageIndex = 0;
  std::vector<uint8_t> px;
  int w = 0, h = 0;
  size_t Frame = 0;
  std::string Scenario;
  for (const std::string &Line : Lines) {
    std::istringstream is(Line);
    std::string Tag;
    is >> Tag;
    if (Tag == "S") {
      std::string TagFamily;
      is >> Scenario >> TagFamily;
      std::vector<dv::RigEntry> Entries = {{TagFamily, false, 2}};
      pRig = std::make_unique<Rig>(&Entries);
      b.VectorFile.Rigs.push_back(Entries);
      RigIndex = static_cast<uint16_t>(b.VectorFile.Rigs.size() - 1);
      Images = ReadLines(Corpus + "/" + Scenario + "/list.txt");
      Frame = 0;
    } else if (Tag == "D") {
      dv::Image Im;
      Im.Kind = dv::ImageKind::kFile;
      Im.Path = Scenario + "/" + Images.at(Frame++);
      ImageIndex = b.AddImage(Im);
      px = dv::Pixels(b.VectorFile.Images[ImageIndex], Corpus, &w, &h);
      if (px.empty()) {
        std::fprintf(stderr, "cannot load %s\n", Im.Path.c_str());
        std::exit(1);
      }
    } else if (Tag == "Q") {
      int Rev;
      float p[4][2];
      is >> Rev;
      for (int k = 0; k < 4; ++k) is >> p[k][0] >> p[k][1];
      AddCase(b, *pRig, RigIndex, ImageIndex, p, Rev != 0, 7, dv::kCorpus, px, w, h);
    }
  }
}

// ---------------------------------------------------------------- reconcile

void GenerateReconcile(Builder &b, int Count) {
  std::vector<dv::RigEntry> Entries = {{"tag36h11", false, 2}, {"tag25h9", false, 2}};
  Rig TestRig(&Entries);
  std::mt19937_64 Rng(777);
  std::uniform_real_distribution<double> u(0, 1);
  zarray_t *pPoly0 = g2d_polygon_create_zeros(4);
  zarray_t *pPoly1 = g2d_polygon_create_zeros(4);
  for (int Iter = 0; Iter < Count; ++Iter) {
    const int n = 2 + int(Rng() % 14);
    std::vector<std::array<float, 8>> Shapes;
    dv::ReconcileSet Set;
    const double Span = 30 + u(Rng) * 60;
    for (int i = 0; i < n; ++i) {
      std::array<float, 8> sh;
      if (!Shapes.empty() && u(Rng) < 0.2) {
        sh = Shapes[Rng() % Shapes.size()];  // an identical shape
      } else {
        double p[4][2];
        const double cx = u(Rng) * Span, cy = u(Rng) * Span, Side = 6 + u(Rng) * 40, Ang = u(Rng) * 6.283185307179586;
        const double Base[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
        for (int k = 0; k < 4; ++k) {
          const double x = Base[k][0] * Side / 2, y = Base[k][1] * Side / 2;
          p[k][0] = cx + x * std::cos(Ang) - y * std::sin(Ang) + (u(Rng) - 0.5) * Side * 0.3;
          p[k][1] = cy + x * std::sin(Ang) + y * std::cos(Ang) + (u(Rng) - 0.5) * Side * 0.3;
        }
        if (u(Rng) < 0.3) {  // quantise so that ties in the corner comparison occur
          for (auto &pt : p) pt[0] = std::floor(pt[0]), pt[1] = std::floor(pt[1]);
        }
        for (int k = 0; k < 8; ++k) sh[k] = static_cast<float>(p[k / 2][k % 2]);
      }
      Shapes.push_back(sh);
      dv::ReconcileDet d;
      d.Family = static_cast<uint8_t>(Rng() % 2);
      d.Id = static_cast<uint8_t>(Rng() % 3);
      d.Hamming = static_cast<uint8_t>(Rng() % 3);
      d.Margin = u(Rng) < 0.5 ? float(int(Rng() % 4) * 10) : float(u(Rng) * 40);
      std::memcpy(d.p, sh.data(), sizeof(d.p));
      Set.Detections.push_back(d);
    }
    zarray_t *a = zarray_create(sizeof(apriltag_detection_t *));
    std::vector<apriltag_detection_t *> pOriginal;
    for (const dv::ReconcileDet &d : Set.Detections) {
      apriltag_detection_t *pDetection = static_cast<apriltag_detection_t *>(std::calloc(1, sizeof(apriltag_detection_t)));
      pDetection->family = TestRig.Families[d.Family].first;
      pDetection->id = d.Id;
      pDetection->hamming = d.Hamming;
      pDetection->decision_margin = d.Margin;
      pDetection->H = matd_create(3, 3);
      for (int k = 0; k < 4; ++k) pDetection->p[k][0] = d.p[k][0], pDetection->p[k][1] = d.p[k][1];
      zarray_add(a, &pDetection);
      pOriginal.push_back(pDetection);
    }
    reconcile_detections(a, pPoly0, pPoly1);
    auto Indices = [&](std::vector<uint8_t> *pOut) {
      pOut->clear();
      for (int i = 0; i < zarray_size(a); ++i) {
        apriltag_detection_t *x;
        zarray_get(a, i, &x);
        pOut->push_back(static_cast<uint8_t>(std::find(pOriginal.begin(), pOriginal.end(), x) - pOriginal.begin()));
      }
    };
    Indices(&Set.Kept);
    qsort(a->data, a->size, a->el_sz, [](const void *l, const void *r) {
      return (*static_cast<apriltag_detection_t *const *>(l))->id - (*static_cast<apriltag_detection_t *const *>(r))->id;
    });
    Indices(&Set.Sorted);
    for (int i = 0; i < zarray_size(a); ++i) {
      apriltag_detection_t *d;
      zarray_get(a, i, &d);
      apriltag_detection_destroy(d);
    }
    zarray_destroy(a);
    b.VectorFile.Reconcile.push_back(std::move(Set));
  }
  zarray_destroy(pPoly0);
  zarray_destroy(pPoly1);
}

void RecordFamilies(Builder &b) {
  for (const char *pName : kFamilies) {
    apriltag_family_t *up = upstream::CreateFamily(pName);
    dv::FamilyRecord r;
    r.Name = up->name;
    r.NumCodes = up->ncodes, r.NumBits = up->nbits, r.h = up->h;
    r.WidthAtBorder = up->width_at_border, r.TotalWidth = up->total_width;
    r.ReversedBorder = up->reversed_border;
    r.Hash = dv::FamilyHash(up->codes, up->ncodes, up->bit_x, up->bit_y, up->nbits);
    b.VectorFile.Families.push_back(r);
    upstream::DestroyFamily(up, pName);
  }
}

}  // namespace

int main(int Argc, char **pArgv) {
  if (Argc < 4) {
    std::printf("usage: gen_decode_vectors <corpus-dir> <quads-file> <out.bin> [scenes-per-rig [reconcile-sets]]\n");
    return 2;
  }
  const int Scenes = Argc > 4 ? std::atoi(pArgv[4]) : 6;
  const int Sets = Argc > 5 ? std::atoi(pArgv[5]) : 3000;
  Builder b;
  RecordFamilies(b);
  GenerateRandom(b, Scenes);
  const size_t RandomCases = b.VectorFile.Cases.size();
  GenerateCorpus(b, pArgv[1], pArgv[2]);
  GenerateReconcile(b, Sets);
  long Decoded = 0, Degenerate = 0, Corrected = 0, Multi = 0;
  for (const dv::Case &c : b.VectorFile.Cases) {
    Decoded += !c.Expected.Detections.empty();
    Degenerate += !c.Expected.HValid;
    Multi += c.Expected.Detections.size() > 1;
    for (const dv::Det &d : c.Expected.Detections) Corrected += d.Hamming > 0;
  }
  long Removed = 0;
  for (const dv::ReconcileSet &s : b.VectorFile.Reconcile) Removed += static_cast<long>(s.Detections.size() - s.Kept.size());
  dv::Write(b.VectorFile, pArgv[3]);
  size_t CropBytes = 0;
  for (const dv::Image &Im : b.VectorFile.Images) CropBytes += Im.Crop.size();
  std::printf("%zu bytes of image crops\n", CropBytes);
  std::printf("%zu families, %zu rigs, %zu images, %zu cases (%zu random, %zu corpus), %ld with a detection, %ld corrected, %ld with two families, %ld degenerate;\n",
              b.VectorFile.Families.size(), b.VectorFile.Rigs.size(), b.VectorFile.Images.size(), b.VectorFile.Cases.size(), RandomCases,
              b.VectorFile.Cases.size() - RandomCases, Decoded, Corrected, Multi, Degenerate);
  std::printf("%zu reconcile sets, %ld detections removed\n", b.VectorFile.Reconcile.size(), Removed);
  return 0;
}
