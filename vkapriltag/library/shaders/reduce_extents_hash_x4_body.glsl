// Each thread takes 4 consecutive boundary points and combines runs of points in the same blob before issuing
// that blob's atomics; blob_diff.comp appends a pixel's points together and they usually share a blob pair.
layout(local_size_x_id = 0, local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer CompactedBlock { uint Compacted[]; };
layout(std430, binding = 1) readonly buffer PointSlotBlock { uint PointSlot[]; };
layout(std430, binding = 2) readonly buffer SlotDenseBlock { uint SlotDense[]; };
layout(std430, binding = 3) buffer ExtentsBlock { MinMaxExtentsGpu Extents[]; };
layout(std430, binding = 5) readonly buffer CountBufBlock { uint CountBuf; };
#ifdef USE_INT64_ATOMIC
layout(std430, binding = 4) buffer ExtentsU64Block { uint64_t ExtentsU64[]; };
#endif

layout(push_constant) uniform PushConstants {
  uint Count;
  uint MaxRawBlobs;
  uint CountFromBuffer;
} Pc;

struct Acc {
  int MinX, MinY, MaxX, MaxY;
  uint Count;
  int Sum, gx, gy;
};

// Adds an accumulated run of points to one extents entry with atomics.
// s: the extents entry.
// a: the accumulated values.
void Flush(uint s, Acc a) {
  if (a.MinX < Extents[s].MinX) atomicMin(Extents[s].MinX, a.MinX);
  if (a.MinY < Extents[s].MinY) atomicMin(Extents[s].MinY, a.MinY);
  if (a.MaxX > Extents[s].MaxX) atomicMax(Extents[s].MaxX, a.MaxX);
  if (a.MaxY > Extents[s].MaxY) atomicMax(Extents[s].MaxY, a.MaxY);
#ifdef USE_INT64_ATOMIC
  // gx and gy carry the +1 bias per point, as in the one-point shader.
  atomicAdd(ExtentsU64[s * 4u + 2u], (uint64_t(uint(a.Sum)) << 32) | uint64_t(a.Count));
  atomicAdd(ExtentsU64[s * 4u + 3u], (uint64_t(uint(a.gy)) << 32) | uint64_t(uint(a.gx)));
#else
  atomicAdd(Extents[s].Count, a.Count);
  if (a.gx != 0) atomicAdd(Extents[s].GxSum, a.gx);
  if (a.gy != 0) atomicAdd(Extents[s].GySum, a.gy);
  atomicAdd(Extents[s].PxgxPlusPygySum, a.Sum);
#endif
}

// Accumulates up to four consecutive points into one copy of their blobs' extents, flushing whenever the blob changes.
// First: the first point.
// n: the number of points in all.
// Copy: the extents copy.
void ReduceFour(uint First, uint n, uint Copy) {
  uint Cur = 0xFFFFFFFFu;
  Acc a;
  for (uint k = 0u; k < 4u; ++k) {
    uint i = First + k;
    if (i >= n) break;
    uint Slot = PointSlot[i];
    if (Slot == 0xFFFFFFFFu) continue;
    uint bi = SlotDense[Slot];
    if (bi == 0u || bi > Pc.MaxRawBlobs) continue;
    uint s = ExtentsSlot(bi - 1u, Copy, Pc.MaxRawBlobs);
    QBPoint p = UnpackQBPoint(Compacted[i]);
    int x = int(p.x);
    int y = int(p.y);
#ifdef USE_INT64_ATOMIC
    int gx = p.gx + 1;
    int gy = p.gy + 1;
#else
    int gx = p.gx;
    int gy = p.gy;
#endif
    if (s != Cur) {
      if (Cur != 0xFFFFFFFFu) Flush(Cur, a);
      Cur = s;
      a.MinX = x; a.MinY = y; a.MaxX = x; a.MaxY = y;
      a.Count = 1u; a.Sum = x * p.gx + y * p.gy; a.gx = gx; a.gy = gy;
    } else {
      a.MinX = min(a.MinX, x); a.MinY = min(a.MinY, y);
      a.MaxX = max(a.MaxX, x); a.MaxY = max(a.MaxY, y);
      a.Count += 1u; a.Sum += x * p.gx + y * p.gy; a.gx += gx; a.gy += gy;
    }
  }
  if (Cur != 0xFFFFFFFFu) Flush(Cur, a);
}

// Folds every boundary point into its blob's extents, in a grid-stride loop so that indirect and smaller direct
// dispatches cover the same points. Reads Compacted[], PointSlot[] and SlotDense[].
void main() {
  const uint n = Pc.CountFromBuffer != 0u ? min(CountBuf, Pc.Count) : Pc.Count;
  const uint Copy = gl_WorkGroupID.x & (kExtentsCopies - 1u);
  const uint Stride = gl_NumWorkGroups.x * gl_WorkGroupSize.x * 4u;
  for (uint First = gl_GlobalInvocationID.x * 4u; First < n; First += Stride) {
    ReduceFour(First, n, Copy);
  }
}
