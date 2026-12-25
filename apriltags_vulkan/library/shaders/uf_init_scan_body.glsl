// Shared body for uf_init_scan.comp / uf_init_scan_u8.comp; the wrapper declares Thresholded and
// THRESHOLDED_AT(i).
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x_id = 0, local_size_x = 128) in;
layout(constant_id = 3) const uint kPieceLengths = 0u;
// Non-zero: workgroups are dispatched over the listed cells, four (one per row) of 16 threads each
// (cell_list.glsl), so the segment is the cell's 64 pixels.
layout(constant_id = 4) const uint kSparse = 0u;
// Non-zero: a workgroup is expected to be one subgroup, so the scan needs no shared memory or barrier.
layout(constant_id = 5) const uint kOneSubgroup = 0u;

layout(std430, binding = 0) writeonly buffer ParentBlock { uint Parent[]; };
// Binding 0 viewed as 4-pixel groups, for rows whose start is a multiple of 4.
layout(std430, binding = 0) writeonly buffer Parent4Block { uvec4 Parent4[]; };
layout(std430, binding = 2) writeonly buffer BlobSizeBlock { uint BlobSize[]; };

#define CELL_LIST_BINDING 3
#include "cell_list.glsl"

layout(push_constant) uniform PushConstants {
  uint Width;
  uint Height;
  // Must equal blob_diff.comp's MinBlobPixels.
  uint MinBlobPixels;
} Pc;

// The last run start of each subgroup; sized for the smallest subgroup in the largest workgroup.
shared uint g_SubgroupLast[64];

// Points each pixel at its run's start within the workgroup's row segment, by a max-scan, or at the pixel left of
// it. With kPieceLengths, writes each piece's length (a run cut at segment ends) to BlobSize[] at its first pixel,
// capped at MinBlobPixels.
void main() {
  uint SegFirst = gl_WorkGroupID.x * gl_WorkGroupSize.x * 4u;
  uint y = gl_GlobalInvocationID.y;
  if (kSparse != 0u) {
    CellOfGroup(gl_WorkGroupID.x, Pc.Width, SegFirst, y);
    if (y >= Pc.Height) return;
  }
  uint x0 = SegFirst + gl_LocalInvocationID.x * 4u;
  uint Row = y * Pc.Width;
  bool InRow = x0 < Pc.Width;
  uint XEnd = min(x0 + 4u, Pc.Width);

  // Run starts are held as x + 1, with 0 for none so far.
  // With a width that is a multiple of 4, a thread's 4 pixels are one aligned word and one uvec4.
  bool Whole = (Pc.Width & 3u) == 0u;
  uint Start[4] = uint[4](0u, 0u, 0u, 0u);
  uint v[5] = uint[5](127u, 127u, 127u, 127u, 127u);
  uint Last = 0u;
  if (InRow) {
    uint Prev = (x0 > 0u) ? uint(THRESHOLDED_AT(Row + x0 - 1u)) : 0u;
#ifdef THRESHOLDED_WORD
    uint Word = Whole ? THRESHOLDED_WORD((Row + x0) >> 2u) : 0u;
#endif
    for (uint k = 0u; k < 4u; ++k) {
      uint x = x0 + k;
      if (x >= XEnd) break;
#ifdef THRESHOLDED_WORD
      v[k] = Whole ? ((Word >> (8u * k)) & 0xFFu) : uint(THRESHOLDED_AT(Row + x));
#else
      v[k] = uint(THRESHOLDED_AT(Row + x));
#endif
      bool JoinLeft = (v[k] != 127u) && (x > 0u) && (Prev == v[k]);
      if (!JoinLeft) Last = x + 1u;
      Start[k] = Last;
      Prev = v[k];
    }
    if (x0 + 4u < Pc.Width) v[4] = uint(THRESHOLDED_AT(Row + x0 + 4u));
  }

  // Every invocation reaches the scan and the barrier.
  uint Before = subgroupExclusiveMax(Last);
  if (kOneSubgroup == 0u) {
    uint Incl = subgroupInclusiveMax(Last);
    if (gl_SubgroupInvocationID == gl_SubgroupSize - 1u) g_SubgroupLast[gl_SubgroupID] = Incl;
    memoryBarrierShared();
    barrier();
    for (uint s = 0u; s < gl_SubgroupID; ++s) Before = max(Before, g_SubgroupLast[s]);
  } else if (gl_NumSubgroups > 1u && InRow) {
    // The driver split the workgroup: finds the last run start before this thread by walking left.
    Before = 0u;
    for (uint x = x0; x > SegFirst && Before == 0u; --x) {
      uint c = uint(THRESHOLDED_AT(Row + x - 1u));
      if (c == 127u || x == 1u || uint(THRESHOLDED_AT(Row + x - 2u)) != c) Before = x;
    }
  }
  if (!InRow) return;

  // Pixel 0 of a row always starts a run, so SegLeft is used only for segments after the first.
  uint SegLeft = Row + SegFirst - 1u;
  uint SegEnd = SegFirst + gl_WorkGroupSize.x * 4u;
  for (uint k = 0u; k < 4u && kPieceLengths != 0u; ++k) {
    uint x = x0 + k;
    if (x >= XEnd) break;
    // Last pixel of a piece: the next pixel does not join it, or the segment ends.
    bool Ends = !(v[k] != 127u && v[k + 1u] == v[k]) || x + 1u == SegEnd;
    if (!Ends || v[k] == 127u) continue;
    uint First = max(Start[k], Before);
    First = (First != 0u) ? First - 1u : SegFirst;
    BlobSize[Row + First] = min(x + 1u - First, Pc.MinBlobPixels);
  }
  if (Whole) {
    uvec4 p;
    for (uint k = 0u; k < 4u; ++k) {
      uint s = max(Start[k], Before);
      p[k] = (s != 0u) ? Row + s - 1u : SegLeft;
    }
    Parent4[(Row + x0) >> 2u] = p;
    return;
  }
  for (uint k = 0u; k < 4u; ++k) {
    uint x = x0 + k;
    if (x >= XEnd) break;
    uint s = max(Start[k], Before);
    Parent[Row + x] = (s != 0u) ? Row + s - 1u : SegLeft;
  }
}
