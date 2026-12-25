#pragma once

// The recorded upstream decode results (tests/own_decode_vectors.bin): the format, its reader and writer, and the
// images the cases refer to. tools/upstream/gen_decode_vectors.cpp writes it; tests/own_decode_test.cpp reads it.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include "stb_image.h"

namespace decode_vectors {

constexpr char kMagic[8] = {'V', 'K', 'D', 'V', 'E', 'C', '0', '1'};

struct RigEntry {
  std::string Family;
  bool Reversed = false;
  int Bits = 2;  // the corrected-bit limit the table was built for
};

enum class ImageKind : uint8_t { kCrop = 0, kFill = 1, kNoise = 2, kFile = 3 };

// An image of w x h: a crop pasted on zeros, a constant, bytes of mt19937_64(Seed), or a PNG below the corpus directory.
struct Image {
  ImageKind Kind = ImageKind::kFill;
  int w = 0, h = 0;
  int x0 = 0, y0 = 0, cw = 0, ch = 0;
  std::vector<uint8_t> Crop;
  uint8_t Fill = 0;
  uint64_t Seed = 0;
  std::string Path;
};

struct Det {
  uint8_t Family = 0;
  int32_t Id = 0, Hamming = 0;
  float Margin = 0;
  double h[9] = {}, c[2] = {}, p[4][2] = {};
};

// What libapriltag produced for one quad: the decode and the raw sample of its first family.
struct Expect {
  bool HValid = false;
  double h[9] = {};
  std::vector<Det> Detections;
  bool Valid = false;
  double sh[9] = {};
  float Margin = 0;
  uint64_t Code = 0;
};

enum Category : uint8_t { kRandom = 0, kCorpus = 1 };
inline const char *const kKindNames[] = {"exact", "perturbed", "rolled", "other polarity", "random", "noise", "degenerate", "corpus"};

struct Case {
  uint8_t CaseCategory = kRandom;
  uint8_t Kind = 0;
  uint16_t Rig = 0;
  uint32_t ImageIndex = 0;
  float p[4][2] = {};
  bool Reversed = false;
  Expect Expected;
};

struct ReconcileDet {
  uint8_t Family = 0, Id = 0, Hamming = 0;
  float Margin = 0;
  float p[4][2] = {};
};

// A detection set, the indices of the detections left after reconcile_detections (in order) and after the sort by id.
struct ReconcileSet {
  std::vector<ReconcileDet> Detections;
  std::vector<uint8_t> Kept, Sorted;
};

struct FamilyRecord {
  std::string Name;
  uint32_t NumCodes = 0, NumBits = 0, h = 0;
  int32_t WidthAtBorder = 0, TotalWidth = 0;
  bool ReversedBorder = false;
  uint64_t Hash = 0;  // FNV-1a over the codes and the bit cells
};

struct File {
  std::vector<std::vector<RigEntry>> Rigs;
  std::vector<Image> Images;
  std::vector<Case> Cases;
  std::vector<ReconcileSet> Reconcile;
  std::vector<FamilyRecord> Families;
};

// Returns the FNV-1a hash continued over a block of bytes.
// h: the hash so far.
// pData: the bytes.
// n: number of bytes.
inline uint64_t Fnv(uint64_t h, const void *pData, size_t n) {
  const uint8_t *b = static_cast<const uint8_t *>(pData);
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}

// Returns the hash of a family's tables, for both the recording and the check.
// pCodes: the codes.
// NumCodes: number of codes.
// pBitX, pBitY: the cell of every bit.
// NumBits: number of bits in a code.
inline uint64_t FamilyHash(const uint64_t *pCodes, uint32_t NumCodes, const uint32_t *pBitX, const uint32_t *pBitY, uint32_t NumBits) {
  uint64_t h = 14695981039346656037ull;
  h = Fnv(h, pCodes, sizeof(uint64_t) * NumCodes);
  h = Fnv(h, pBitX, sizeof(uint32_t) * NumBits);
  return Fnv(h, pBitY, sizeof(uint32_t) * NumBits);
}

class Out {
 public:
  // Appends the bytes of a value.
  // v: the value, of a trivially copyable type.
  template <class T>
  void Put(T v) {
    const uint8_t *b = reinterpret_cast<const uint8_t *>(&v);
    Bytes.insert(Bytes.end(), b, b + sizeof(T));
  }

  // Appends a block of bytes.
  // p: the bytes.
  // n: number of bytes.
  void PutBytes(const void *p, size_t n) {
    const uint8_t *b = static_cast<const uint8_t *>(p);
    Bytes.insert(Bytes.end(), b, b + n);
  }

  // Appends a string as a 16-bit length followed by its characters.
  // s: at most 65535 characters.
  void PutString(const std::string &s) {
    Put<uint16_t>(static_cast<uint16_t>(s.size()));
    PutBytes(s.data(), s.size());
  }
  std::vector<uint8_t> Bytes;
};

class In {
 public:
  // Reads from a block of bytes that must outlive the reader.
  // pBegin: the first byte.
  // pEnd: one past the last byte.
  In(const uint8_t *pBegin, const uint8_t *pEnd) : m_P(pBegin), m_pEnd(pEnd) {}

  // Returns the next value of a trivially copyable type. Throws std::runtime_error when too few bytes are left.
  template <class T>
  T Get() {
    T v;
    Need(sizeof(T));
    std::memcpy(&v, m_P, sizeof(T));
    m_P += sizeof(T);
    return v;
  }

  // Reads the next bytes. Throws std::runtime_error when too few are left.
  // pDst: receives the bytes.
  // n: number of bytes.
  void GetBytes(void *pDst, size_t n) {
    Need(n);
    std::memcpy(pDst, m_P, n);
    m_P += n;
  }

  // Returns the next string, stored as PutString writes it. Throws std::runtime_error when the data ends first.
  std::string GetString() {
    std::string s(Get<uint16_t>(), '\0');
    GetBytes(s.data(), s.size());
    return s;
  }

  // Returns whether every byte has been read.
  bool AtEnd() const { return m_P == m_pEnd; }

 private:
  // Throws std::runtime_error when fewer bytes are left than asked for.
  // n: number of bytes needed.
  void Need(size_t n) {
    if (static_cast<size_t>(m_pEnd - m_P) < n) throw std::runtime_error("decode vectors: truncated file");
  }
  const uint8_t *m_P, *m_pEnd;
};

// Appends an array of doubles.
// o: the output.
// v: the values.
// n: number of values.
inline void PutDoubles(Out &o, const double *v, int n) { o.PutBytes(v, sizeof(double) * n); }

// Writes the recorded results to a file. Throws std::runtime_error when it cannot be written.
// f: the recorded results.
// Path: the file to write.
inline void Write(const File &f, const std::string &Path) {
  Out o;
  o.PutBytes(kMagic, 8);
  o.Put<uint32_t>(static_cast<uint32_t>(f.Families.size()));
  for (const FamilyRecord &r : f.Families) {
    o.PutString(r.Name);
    o.Put(r.NumCodes), o.Put(r.NumBits), o.Put(r.h), o.Put(r.WidthAtBorder), o.Put(r.TotalWidth);
    o.Put<uint8_t>(r.ReversedBorder), o.Put(r.Hash);
  }
  o.Put<uint32_t>(static_cast<uint32_t>(f.Rigs.size()));
  for (const auto &Rig : f.Rigs) {
    o.Put<uint8_t>(static_cast<uint8_t>(Rig.size()));
    for (const RigEntry &e : Rig) o.PutString(e.Family), o.Put<uint8_t>(e.Reversed), o.Put<uint8_t>(static_cast<uint8_t>(e.Bits));
  }
  o.Put<uint32_t>(static_cast<uint32_t>(f.Images.size()));
  for (const Image &Im : f.Images) {
    o.Put<uint8_t>(static_cast<uint8_t>(Im.Kind));
    o.Put<int32_t>(Im.w), o.Put<int32_t>(Im.h);
    switch (Im.Kind) {
      case ImageKind::kCrop:
        o.Put<int32_t>(Im.x0), o.Put<int32_t>(Im.y0), o.Put<int32_t>(Im.cw), o.Put<int32_t>(Im.ch);
        o.PutBytes(Im.Crop.data(), Im.Crop.size());
        break;
      case ImageKind::kFill: o.Put<uint8_t>(Im.Fill); break;
      case ImageKind::kNoise: o.Put<uint64_t>(Im.Seed); break;
      case ImageKind::kFile: o.PutString(Im.Path); break;
    }
  }
  o.Put<uint32_t>(static_cast<uint32_t>(f.Cases.size()));
  for (const Case &c : f.Cases) {
    o.Put(c.CaseCategory), o.Put(c.Kind), o.Put(c.Rig), o.Put(c.ImageIndex), o.Put<uint8_t>(c.Reversed);
    o.PutBytes(c.p, sizeof(c.p));
    const Expect &e = c.Expected;
    o.Put<uint8_t>(e.HValid);
    if (e.HValid) PutDoubles(o, e.h, 9);
    o.Put<uint8_t>(static_cast<uint8_t>(e.Detections.size()));
    for (const Det &d : e.Detections) {
      o.Put(d.Family), o.Put(d.Id), o.Put(d.Hamming), o.Put(d.Margin);
      PutDoubles(o, d.h, 9), PutDoubles(o, d.c, 2), PutDoubles(o, &d.p[0][0], 8);
    }
    o.Put<uint8_t>(e.Valid);
    if (e.Valid) PutDoubles(o, e.sh, 9), o.Put(e.Margin), o.Put(e.Code);
  }
  o.Put<uint32_t>(static_cast<uint32_t>(f.Reconcile.size()));
  for (const ReconcileSet &s : f.Reconcile) {
    o.Put<uint8_t>(static_cast<uint8_t>(s.Detections.size()));
    for (const ReconcileDet &d : s.Detections) o.Put(d.Family), o.Put(d.Id), o.Put(d.Hamming), o.Put(d.Margin), o.PutBytes(d.p, sizeof(d.p));
    o.Put<uint8_t>(static_cast<uint8_t>(s.Kept.size()));
    o.PutBytes(s.Kept.data(), s.Kept.size());
    o.PutBytes(s.Sorted.data(), s.Sorted.size());
  }
  std::ofstream OutFile(Path, std::ios::binary);
  OutFile.write(reinterpret_cast<const char *>(o.Bytes.data()), static_cast<std::streamsize>(o.Bytes.size()));
  if (!OutFile) throw std::runtime_error("cannot write " + Path);
}

// Returns the recorded results of a file. Throws std::runtime_error when it cannot be opened, is not a decode vector
// file, is truncated or has trailing bytes.
// Path: the file to read.
inline File Read(const std::string &Path) {
  std::ifstream in(Path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + Path);
  std::vector<uint8_t> Data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  In r(Data.data(), Data.data() + Data.size());
  char Magic[8];
  r.GetBytes(Magic, 8);
  if (std::memcmp(Magic, kMagic, 8) != 0) throw std::runtime_error("not a decode vector file: " + Path);
  File f;
  f.Families.resize(r.Get<uint32_t>());
  for (FamilyRecord &x : f.Families) {
    x.Name = r.GetString();
    x.NumCodes = r.Get<uint32_t>(), x.NumBits = r.Get<uint32_t>(), x.h = r.Get<uint32_t>();
    x.WidthAtBorder = r.Get<int32_t>(), x.TotalWidth = r.Get<int32_t>();
    x.ReversedBorder = r.Get<uint8_t>() != 0, x.Hash = r.Get<uint64_t>();
  }
  f.Rigs.resize(r.Get<uint32_t>());
  for (auto &Rig : f.Rigs) {
    Rig.resize(r.Get<uint8_t>());
    for (RigEntry &e : Rig) e.Family = r.GetString(), e.Reversed = r.Get<uint8_t>() != 0, e.Bits = r.Get<uint8_t>();
  }
  f.Images.resize(r.Get<uint32_t>());
  for (Image &Im : f.Images) {
    Im.Kind = static_cast<ImageKind>(r.Get<uint8_t>());
    Im.w = r.Get<int32_t>(), Im.h = r.Get<int32_t>();
    switch (Im.Kind) {
      case ImageKind::kCrop:
        Im.x0 = r.Get<int32_t>(), Im.y0 = r.Get<int32_t>(), Im.cw = r.Get<int32_t>(), Im.ch = r.Get<int32_t>();
        Im.Crop.resize(size_t(Im.cw) * Im.ch);
        r.GetBytes(Im.Crop.data(), Im.Crop.size());
        break;
      case ImageKind::kFill: Im.Fill = r.Get<uint8_t>(); break;
      case ImageKind::kNoise: Im.Seed = r.Get<uint64_t>(); break;
      case ImageKind::kFile: Im.Path = r.GetString(); break;
    }
  }
  f.Cases.resize(r.Get<uint32_t>());
  for (Case &c : f.Cases) {
    c.CaseCategory = r.Get<uint8_t>(), c.Kind = r.Get<uint8_t>(), c.Rig = r.Get<uint16_t>(), c.ImageIndex = r.Get<uint32_t>();
    c.Reversed = r.Get<uint8_t>() != 0;
    r.GetBytes(c.p, sizeof(c.p));
    Expect &e = c.Expected;
    e.HValid = r.Get<uint8_t>() != 0;
    if (e.HValid) r.GetBytes(e.h, sizeof(e.h));
    e.Detections.resize(r.Get<uint8_t>());
    for (Det &d : e.Detections) {
      d.Family = r.Get<uint8_t>(), d.Id = r.Get<int32_t>(), d.Hamming = r.Get<int32_t>(), d.Margin = r.Get<float>();
      r.GetBytes(d.h, sizeof(d.h)), r.GetBytes(d.c, sizeof(d.c)), r.GetBytes(d.p, sizeof(d.p));
    }
    e.Valid = r.Get<uint8_t>() != 0;
    if (e.Valid) r.GetBytes(e.sh, sizeof(e.sh)), e.Margin = r.Get<float>(), e.Code = r.Get<uint64_t>();
  }
  f.Reconcile.resize(r.Get<uint32_t>());
  for (ReconcileSet &s : f.Reconcile) {
    s.Detections.resize(r.Get<uint8_t>());
    for (ReconcileDet &d : s.Detections) {
      d.Family = r.Get<uint8_t>(), d.Id = r.Get<uint8_t>(), d.Hamming = r.Get<uint8_t>(), d.Margin = r.Get<float>();
      r.GetBytes(d.p, sizeof(d.p));
    }
    s.Kept.resize(r.Get<uint8_t>());
    r.GetBytes(s.Kept.data(), s.Kept.size());
    s.Sorted.resize(s.Kept.size());
    r.GetBytes(s.Sorted.data(), s.Sorted.size());
  }
  if (!r.AtEnd()) throw std::runtime_error("decode vectors: trailing bytes");
  return f;
}

// Returns the pixels of an image, tightly packed; empty if a PNG cannot be loaded.
// Im: the image.
// CorpusDir: the directory that Im.Path is relative to.
// w: receives the width in pixels.
// h: receives the height in pixels.
inline std::vector<uint8_t> Pixels(const Image &Im, const std::string &CorpusDir, int *w, int *h) {
  std::vector<uint8_t> px;
  if (Im.Kind == ImageKind::kFile) {
    int ch;
    uint8_t *pData = stbi_load((CorpusDir + "/" + Im.Path).c_str(), w, h, &ch, 1);
    if (pData) px.assign(pData, pData + size_t(*w) * *h), stbi_image_free(pData);
    return px;
  }
  *w = Im.w, *h = Im.h;
  px.assign(size_t(Im.w) * Im.h, 0);
  if (Im.Kind == ImageKind::kFill) {
    std::fill(px.begin(), px.end(), Im.Fill);
  } else if (Im.Kind == ImageKind::kNoise) {
    std::mt19937_64 Rng(Im.Seed);
    for (uint8_t &b : px) b = uint8_t(Rng());
  } else {
    for (int y = 0; y < Im.ch; ++y) std::memcpy(&px[size_t(Im.y0 + y) * Im.w + Im.x0], &Im.Crop[size_t(y) * Im.cw], Im.cw);
  }
  return px;
}

}  // namespace decode_vectors
