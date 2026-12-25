// Shared body for sort_points_local.comp / sort_points_local_u8.comp; the wrapper declares Decimated[]
// and DECIMATED_AT(i).
layout(local_size_x_id = 0, local_size_x = 256) in;
// Shared-memory slots per workgroup (one word per point), independent of the workgroup size; see
// local_sort_split_ in GpuDetector.cpp.
layout(constant_id = 3) const uint kLocalCap = 1024;
// A power of two: runs of kChunk points are ranked, then merged pairwise by binary search.
layout(constant_id = 4) const uint kChunk = 16;
layout(constant_id = 5) const uint kMode = 0;
// Largest blob that is sorted; larger ones are written unsorted (kLargeSortCap, GpuDetector.cpp).
layout(constant_id = 6) const uint kLargeCap = 1024;
// Blobs of at most this many points are sorted by ranking every key against all of them, read 4 at a
// time; 0 disables.
layout(constant_id = 7) const uint kRankAll = 0;
// Non-zero: mode 0 lists the blobs of more than one run; 0: select_blobs.comp has listed them.
layout(constant_id = 8) const uint kListLarge = 1;
// Mode 0 sorts whole blobs of more than this many points by counting.
layout(constant_id = 9) const uint kCountMin = 0xFFFFFFFFu;
#include "sort_runs.glsl"

layout(std430, binding = 0) readonly buffer SelectedBlock { MinMaxExtentsGpu Selected[]; };
layout(std430, binding = 1) readonly buffer BlobPointOffsetsBlock { uint BlobPointOffsets[]; };
layout(std430, binding = 2) readonly buffer SrcBlock { IPoint Src[]; };
layout(std430, binding = 4) writeonly buffer OutputBlock { RawLineFitPoint OutputPoints[]; };
// Incremented once per blob that exceeds kLargeCap.
layout(std430, binding = 5) buffer OversizedBlobsBlock { uint OversizedBlobs; };
// Point count read from this buffer when CountFromBuffer is set, otherwise from the push
// constant.
layout(std430, binding = 6) readonly buffer CountBufBlock { uint CountBuf; };
// Blobs of more than one run: [0..2] mode 1's dispatch, [3..5] mode 2's, [6] the count, then the blobs.
// Zeroed each frame; read-only in sort_points_large*.comp, which the validation layer's access analysis relies on.
#ifdef SORT_LARGE_ONLY
layout(std430, binding = 7) readonly buffer LargeBlobsBlock {
#else
layout(std430, binding = 7) buffer LargeBlobsBlock {
#endif
  uint LargeArgs[8];
  LargeBlob LargeBlobs[];
};
// Mode 1's sorted runs, or the counting sort's keys by bin, indexed like Output: packed keys whose low
// bits index into the run or the blob.
#ifdef SORT_LARGE_ONLY
layout(std430, binding = 8) buffer SortScratchBlock { uint ScratchKeys[]; };
#else
layout(std430, binding = 8) coherent buffer SortScratchBlock { uint ScratchKeys[]; };
// The counting sort's bins; a blob's bins start where its points do and are no more than them.
layout(std430, binding = 9) coherent buffer SortBinsBlock { uint SortBins[]; };
#endif

layout(push_constant) uniform PushConstants {
  uint NumSelectedBlobs;
  uint CountFromBuffer;
  // Clamps the device-side count, which can exceed MaxBlobs.
  uint MaxBlobs;
  int DecimatedWidth;
  int DecimatedHeight;
} Pc;

// Makes a point's line-fit record (x2, y2, W, BlobIndex), the weight W coming from the image gradient as in
// TransformLineFitPoint; see RawLineFitPoint in common.glsl.
// p: the point.
RawLineFitPoint ComputeLineFitPoint(IPoint p) {
  int ix2 = int(UnpackX(p.xy)) + 1;
  int iy2 = int(UnpackY(p.xy)) + 1;
  int ix = ix2 / 2;
  int iy = iy2 / 2;

  int W = 1;
  if (ix > 0 && ix + 1 < Pc.DecimatedWidth && iy > 0 && iy + 1 < Pc.DecimatedHeight) {
    int GradX = int(DECIMATED_AT(iy * Pc.DecimatedWidth + ix + 1)) -
                 int(DECIMATED_AT(iy * Pc.DecimatedWidth + ix - 1));
    int GradY = int(DECIMATED_AT((iy + 1) * Pc.DecimatedWidth + ix)) -
                 int(DECIMATED_AT((iy - 1) * Pc.DecimatedWidth + ix));
    W = int(sqrt(float(GradX * GradX + GradY * GradY))) + 1;
  }

  RawLineFitPoint OutPt;
  OutPt.xy2 = PackLineFitXY2(ix2, iy2);
  OutPt.WBlob = PackLineFitWBlob(W, p.BlobIndex);
  return OutPt;
}

// Packs ThetaKey (20 bits) in the high bits and the point's index within the sorted range
// (12 bits) in the low bits, so comparing packed words sorts by key. kLocalCap is at most 1 << 12.
const uint kLocalIndexBits = 12u;
const uint kLocalIndexMask = (1u << kLocalIndexBits) - 1u;
const uint kMaxThetaKey = (1u << (32u - kLocalIndexBits)) - 1u;

shared uint g_Packed[kLocalCap];
// Ping-pong partner of g_Packed for the rank-merge sort.
shared uint g_Merge[kLocalCap];
// The keys of a blob of at most kRankAll points, 4 to an entry, padded with 0xFFFFFFFF.
shared uvec4 g_Rank[kRankAll != 0u ? kRankAll / 4u : 1u];

// Reads a packed key from one of the two ping-pong arrays.
// FromMerge: whether to read g_Merge.
// i: the index.
uint SortedAt(bool FromMerge, uint i) { return FromMerge ? g_Merge[i] : g_Packed[i]; }

// Gives the packed key of one point of a blob's range: its angle key above its index in the range.
// Base: the blob's first point.
// First: the range's first point in the blob.
// Index: the point's place after First.
uint PackedKey(uint Base, uint First, uint Index) {
  return (min(Src[Base + First + Index].ThetaKey, kMaxThetaKey) << kLocalIndexBits) | Index;
}

// Places a packed key at its sorted position: mode 0, whose range is the whole blob, writes the point's
// RawLineFitPoint; mode 1 writes the key itself.
// Base: the blob's first point.
// First: the range's first point in the blob.
// Pos: the position in the range.
// Packed: the packed key.
void Emit(uint Base, uint First, uint Pos, uint Packed) {
  if (kMode == 0u) {
    OutputPoints[Base + Pos] = ComputeLineFitPoint(Src[Base + (Packed & kLocalIndexMask)]);
  } else {
    ScratchKeys[Base + First + Pos] = Packed;
  }
}

// Sorts part of a blob's points in shared memory and emits them in order. Count is at most kLocalCap,
// and the call is uniform across the workgroup.
// Base: the blob's first point.
// First: the range's first point in the blob.
// Count: the number of points in the range.
void SortRange(uint Base, uint First, uint Count) {
  uint Tid = gl_LocalInvocationID.x;
  uint Threads = gl_WorkGroupSize.x;

  if (kRankAll != 0u && Count <= kRankAll) {
    uint Padded = (Count + 3u) & ~3u;
    for (uint Idx = Tid; Idx < Padded; Idx += Threads) {
      g_Rank[Idx >> 2u][Idx & 3u] = (Idx < Count) ? PackedKey(Base, First, Idx) : 0xFFFFFFFFu;
    }
    memoryBarrierShared();
    barrier();
    for (uint Idx = Tid; Idx < Count; Idx += Threads) {
      uint v = g_Rank[Idx >> 2u][Idx & 3u];
      uvec4 Ranks = uvec4(0u);
      for (uint j = 0u; j < Padded / 4u; ++j) Ranks += uvec4(lessThan(g_Rank[j], uvec4(v)));
      Emit(Base, First, Ranks.x + Ranks.y + Ranks.z + Ranks.w, v);
    }
    return;
  }

  for (uint Idx = Tid; Idx < Count; Idx += Threads) {
    g_Packed[Idx] = PackedKey(Base, First, Idx);
  }
  memoryBarrierShared();
  barrier();

  if (Count <= kChunk) {
    for (uint Idx = Tid; Idx < Count; Idx += Threads) {
      uint v = g_Packed[Idx];
      uint Rank = 0u;
      for (uint j = 0u; j < Count; ++j) Rank += uint(g_Packed[j] < v);
      Emit(Base, First, Rank, v);
    }
    return;
  }

  // Sorts each run of kChunk points by ranking, into g_Merge.
  for (uint Idx = Tid; Idx < Count; Idx += Threads) {
    uint RunStart = Idx & ~(kChunk - 1u);
    uint RunEnd = min(RunStart + kChunk, Count);
    uint v = g_Packed[Idx];
    uint Rank = 0u;
    for (uint j = RunStart; j < RunEnd; ++j) Rank += uint(g_Packed[j] < v);
    g_Merge[RunStart + Rank] = v;
  }
  memoryBarrierShared();
  barrier();

  // Merges pairs of runs, doubling the run length each round; the last round emits.
  bool InMerge = true;
  for (uint Run = kChunk; Run < Count; Run <<= 1u) {
    const bool Last = (Run << 1u) >= Count;
    for (uint Idx = Tid; Idx < Count; Idx += Threads) {
      uint v = SortedAt(InMerge, Idx);
      uint PairStart = Idx & ~((Run << 1u) - 1u);
      bool Left = (Idx - PairStart) < Run;
      uint OwnStart = Left ? PairStart : PairStart + Run;
      uint OtherStart = Left ? PairStart + Run : PairStart;
      // The right run of the last pair can be short or empty; the left run is always full.
      uint OtherLen = OtherStart < Count ? min(Run, Count - OtherStart) : 0u;
      uint lo = 0u;
      uint hi = OtherLen;
      while (lo < hi) {
        uint Mid = (lo + hi) >> 1u;
        if (SortedAt(InMerge, OtherStart + Mid) < v) {
          lo = Mid + 1u;
        } else {
          hi = Mid;
        }
      }
      uint Pos = PairStart + (Idx - OwnStart) + lo;
      if (Last) {
        Emit(Base, First, Pos, v);
      } else if (InMerge) {
        g_Packed[Pos] = v;
      } else {
        g_Merge[Pos] = v;
      }
    }
    if (!Last) {
      memoryBarrierShared();
      barrier();
      InMerge = !InMerge;
    }
  }
}

#ifndef SORT_LARGE_ONLY
// Makes the writes to shared and buffer memory visible to the workgroup and waits for all its threads.
void Sync() {
  memoryBarrierShared();
  memoryBarrierBuffer();
  barrier();
}

// The counting sort's sums per thread and per 16 threads, for at most 1024 threads. Faster than reusing
// g_Packed and g_Merge.
shared uint g_Sums[kCountMin != 0xFFFFFFFFu ? 1024u : 1u];
shared uint g_Totals[kCountMin != 0xFFFFFFFFu ? 64u : 1u];
// Sorts a whole blob by counting its points per bin of the angle, placing their keys bin by bin and ranking each
// within its bin; equal keys keep the input order. Writes the RawLineFitPoints.
// Base: the blob's first point.
// Count: the blob's number of points.
void CountSort(uint Base, uint Count) {
  const uint Tid = gl_LocalInvocationID.x, Threads = gl_WorkGroupSize.x;
  const uint BinBits = uint(findMSB(Count)), Bins = 1u << BinBits;
  const uint BinShift = 20u - BinBits;
  for (uint b = Tid; b < Bins; b += Threads) SortBins[Base + b] = 0u;
  Sync();
  for (uint i = Tid; i < Count; i += Threads) {
    atomicAdd(SortBins[Base + (min(Src[Base + i].ThetaKey, kMaxThetaKey) >> BinShift)], 1u);
  }
  Sync();

  // Exclusive prefix sum: each thread takes consecutive bins.
  const uint PerThread = (Bins + Threads - 1u) / Threads;
  const uint FirstBin = min(Tid * PerThread, Bins), LastBin = min(FirstBin + PerThread, Bins);
  uint Sum = 0u;
  for (uint b = FirstBin; b < LastBin; ++b) Sum += SortBins[Base + b];
  g_Sums[Tid] = Sum;
  Sync();
  if ((Tid & 15u) == 0u) {
    uint Total = 0u;
    for (uint t = Tid; t < min(Tid + 16u, Threads); ++t) Total += g_Sums[t];
    g_Totals[Tid >> 4u] = Total;
  }
  Sync();
  uint at = 0u;
  for (uint g = 0u; g < Tid >> 4u; ++g) at += g_Totals[g];
  for (uint t = Tid & ~15u; t < Tid; ++t) at += g_Sums[t];
  for (uint b = FirstBin; b < LastBin; ++b) {
    uint n = SortBins[Base + b];
    SortBins[Base + b] = at;
    at += n;
  }
  Sync();

  // An entry is the key above the point's index. A 16-bit index pushes out the key's top 4 bits, which
  // all points of a bin share.
  const uint IndexBits = Count <= 4096u ? 12u : 16u;
  for (uint i = Tid; i < Count; i += Threads) {
    uint Key = min(Src[Base + i].ThetaKey, kMaxThetaKey);
    uint Pos = atomicAdd(SortBins[Base + (Key >> BinShift)], 1u);
    ScratchKeys[Base + Pos] = (Key << IndexBits) | i;
  }
  Sync();
  // A bin's entry is now its end.
  for (uint i = Tid; i < Count; i += Threads) {
    IPoint p = Src[Base + i];
    uint Key = min(p.ThetaKey, kMaxThetaKey);
    uint Bin = Key >> BinShift;
    uint v = (Key << IndexBits) | i;
    const uint Start = Bin == 0u ? 0u : SortBins[Base + Bin - 1u], End = SortBins[Base + Bin];
    uint Pos = Start;
    if (End - Start > 1u) {
      for (uint j = Start; j < End; ++j) Pos += uint(ScratchKeys[Base + j] < v);
    }
    OutputPoints[Base + Pos] = ComputeLineFitPoint(p);
  }
}
#endif

const uint kNone = 0xFFFFFFFFu;
shared uint g_LargeSlot;

// Gives the listed blob whose share of mode 1 or mode 2 holds a workgroup, or kNone. Every invocation calls it.
// Group: the workgroup's index.
// Runs: true for mode 1, false for mode 2.
uint FindLargeBlob(uint Group, bool Runs) {
  uint Tid = gl_LocalInvocationID.x;
  uint Threads = gl_WorkGroupSize.x;
  if (Tid == 0u) g_LargeSlot = kNone;
  barrier();
  uint n = LargeArgs[6];
  for (uint s = Tid; s < n; s += Threads) {
    LargeBlob e = LargeBlobs[s];
    uint Count = Selected[e.Blob].Count;
    uint First = Runs ? e.FirstRunGroup : e.FirstMergeGroup;
    uint Groups = Runs ? (Count + kLocalCap - 1u) / kLocalCap : (Count + Threads - 1u) / Threads;
    if (Group >= First && Group < First + Groups) g_LargeSlot = s;
  }
  barrier();
  return g_LargeSlot;
}

// Sorts each selected blob's points by ThetaKey and writes their RawLineFitPoints in that order; mode 0 takes a
// blob per workgroup (listing large ones), mode 1 sorts one run of a listed blob, mode 2 ranks across its runs.
void main() {
  uint Tid = gl_LocalInvocationID.x;
  uint Threads = gl_WorkGroupSize.x;

  if (kMode == 0u) {
    uint Blob = gl_WorkGroupID.x;
    if (Blob >= (Pc.CountFromBuffer != 0u ? min(CountBuf, Pc.MaxBlobs)
                                            : Pc.NumSelectedBlobs)) return;
    uint Count = Selected[Blob].Count;
    uint Base = BlobPointOffsets[Blob] - Count;

    if (Count > kLargeCap) {
      // One bump per blob.
      if (Tid == 0u) atomicAdd(OversizedBlobs, 1u);
      for (uint Idx = Tid; Idx < Count; Idx += Threads) {
        OutputPoints[Base + Idx] = ComputeLineFitPoint(Src[Base + Idx]);
      }
      return;
    }
#ifndef SORT_LARGE_ONLY
    if (Count > kCountMin) {
      CountSort(Base, Count);
      return;
    }
#endif
    if (Count > kLocalCap) {
      // Listed for modes 1 and 2 with its own share of their workgroups; the y and z group counts
      // are 1 whenever x is non-zero.
#ifndef SORT_LARGE_ONLY
      if (kListLarge != 0u && Tid == 0u) {
        LargeBlob e;
        e.Blob = Blob;
        e.FirstRunGroup = atomicAdd(LargeArgs[0], (Count + kLocalCap - 1u) / kLocalCap);
        e.FirstMergeGroup = atomicAdd(LargeArgs[3], (Count + Threads - 1u) / Threads);
        LargeBlobs[atomicAdd(LargeArgs[6], 1u)] = e;
        LargeArgs[1] = 1u;
        LargeArgs[2] = 1u;
        LargeArgs[4] = 1u;
        LargeArgs[5] = 1u;
      }
#endif
      return;
    }
    SortRange(Base, 0u, Count);
    return;
  }

  if (kMode == 1u) {
    uint Slot = FindLargeBlob(gl_WorkGroupID.x, true);
    if (Slot == kNone) return;
    LargeBlob e = LargeBlobs[Slot];
    uint Count = Selected[e.Blob].Count;
    uint Base = BlobPointOffsets[e.Blob] - Count;
    uint First = (gl_WorkGroupID.x - e.FirstRunGroup) * kLocalCap;
    SortRange(Base, First, min(kLocalCap, Count - First));
    return;
  }

  // Mode 2: a point's position is its rank in its own run plus, in every other run, the number of
  // smaller keys; earlier runs hold lower indices, so their equal keys also come first.
  uint Slot = FindLargeBlob(gl_WorkGroupID.x, false);
  if (Slot == kNone) return;
  LargeBlob e = LargeBlobs[Slot];
  uint Count = Selected[e.Blob].Count;
  uint Base = BlobPointOffsets[e.Blob] - Count;
  uint Idx = (gl_WorkGroupID.x - e.FirstMergeGroup) * Threads + Tid;
  if (Idx >= Count) return;

  uint Run = Idx / kLocalCap;
  uint v = ScratchKeys[Base + Idx];
  uint Key = v >> kLocalIndexBits;
  uint Pos = Idx - Run * kLocalCap;
  uint Runs = (Count + kLocalCap - 1u) / kLocalCap;
  for (uint r = 0u; r < Runs; ++r) {
    if (r == Run) continue;
    uint Start = r * kLocalCap;
    uint lo = 0u;
    uint hi = min(kLocalCap, Count - Start);
    while (lo < hi) {
      uint Mid = (lo + hi) >> 1u;
      uint k = ScratchKeys[Base + Start + Mid] >> kLocalIndexBits;
      if (r < Run ? k <= Key : k < Key) {
        lo = Mid + 1u;
      } else {
        hi = Mid;
      }
    }
    Pos += lo;
  }
  OutputPoints[Base + Pos] =
      ComputeLineFitPoint(Src[Base + Run * kLocalCap + (v & kLocalIndexMask)]);
}
