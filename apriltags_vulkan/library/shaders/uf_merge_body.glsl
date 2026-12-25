// Shared body for uf_merge.comp / uf_merge_u8.comp; the wrapper declares Thresholded and THRESHOLDED_AT(i).
// One pass joins every component. ChangedFlag is read only to verify that with further passes.
layout(local_size_x_id = 0, local_size_x = 256) in;

layout(std430, binding = 0) buffer ParentBlock { uint Parent[]; };
layout(std430, binding = 2) buffer ChangedBlock { uint ChangedFlag; };

layout(push_constant) uniform PushConstants {
  uint Width;
  uint Height;
  // Non-zero: rows are merged in bands of BandMask + 1 (a power of two); phase 0 joins the rows
  // inside each band, phase 1 only the rows across band boundaries.
  uint BandMask;
  uint BandPhase;
} Pc;

shared uint g_WgChanged;

#include "union_find.glsl"

// How the per-pixel Merged result reaches ChangedFlag (chosen in PipelinePlan.cpp): 0 one atomicOr per workgroup,
// 1 read-guarded atomicOr per pixel without shared memory, 2 not written, for frames that never read it.
layout(constant_id = 3) const uint kMergeFlagMode = 0u;
// Non-zero: workgroups are dispatched over the listed cells, four (one per row) of 64 pixels each
// (cell_list.glsl).
layout(constant_id = 4) const uint kSparse = 0u;

#define CELL_LIST_BINDING 3
#include "cell_list.glsl"

// One hooking pass of union-find over 4-connected equal neighbours, down edges only (uf_init*.comp joined the rows),
// at the leftmost column of each run overlap. Reads Thresholded, updates Parent[] and sets ChangedFlag on a join.
void main() {
  uint x = gl_GlobalInvocationID.x;
  uint y = gl_GlobalInvocationID.y;
  if (Pc.BandMask != 0u) {
    // A row outside this phase is moved past the last row, so the bounds test below skips it.
    if (Pc.BandPhase == 0u) {
      if (((y + 1u) & Pc.BandMask) == 0u) y = Pc.Height;
    } else {
      y = y * (Pc.BandMask + 1u) + Pc.BandMask;
    }
  }

  if (kSparse != 0u) {
    uint XFirst;
    CellOfGroup(gl_WorkGroupID.x, Pc.Width, XFirst, y);
    if (y >= Pc.Height) return;
#ifdef THRESHOLDED_WORD
    x = XFirst / 4u + gl_LocalInvocationID.x;
#else
    x = XFirst + gl_LocalInvocationID.x;
#endif
  }

  if (kMergeFlagMode == 0u) {
    // Every invocation must reach both barriers, so the tests below select work rather than
    // returning early.
    if (gl_LocalInvocationID.x == 0u) g_WgChanged = 0u;
    memoryBarrierShared();
    barrier();
  }

  bool Merged = false;
#ifdef THRESHOLDED_WORD
  // Each thread covers 4 pixels of the row, read as one word per row; the width is a multiple of 4.
  uint x0 = x * 4u;
  if (x0 < Pc.Width && y + 1u < Pc.Height) {
    uint i0 = y * Pc.Width + x0;
    uint Top = THRESHOLDED_WORD(i0 >> 2u);
    uint Bottom = THRESHOLDED_WORD((i0 + Pc.Width) >> 2u);
    for (uint k = 0u; k < 4u; ++k) {
      uint v = (Top >> (8u * k)) & 0xFFu;
      if (v == 127u || ((Bottom >> (8u * k)) & 0xFFu) != v) continue;
      uint i = i0 + k;
      bool OverlapStart;
      if (k > 0u) {
        OverlapStart = ((Top >> (8u * k - 8u)) & 0xFFu) != v ||
                        ((Bottom >> (8u * k - 8u)) & 0xFFu) != v;
      } else {
        OverlapStart = (x0 == 0u) || (THRESHOLDED_AT(i - 1u) != v) ||
                        (THRESHOLDED_AT(i - 1u + Pc.Width) != v);
      }
      if (OverlapStart && DoUnion(i, i + Pc.Width)) Merged = true;
    }
  }
#else
  if (x < Pc.Width && y + 1u < Pc.Height) {
    uint i = y * Pc.Width + x;
    uint v = THRESHOLDED_AT(i);
    if (v != 127u && THRESHOLDED_AT(i + Pc.Width) == v) {
      // Leftmost column of this run overlap?
      bool OverlapStart = (x == 0u) || (THRESHOLDED_AT(i - 1u) != v) ||
                           (THRESHOLDED_AT(i - 1u + Pc.Width) != v);
      if (OverlapStart && DoUnion(i, i + Pc.Width)) Merged = true;
    }
  }
#endif

  if (kMergeFlagMode == 0u) {
    if (Merged) atomicOr(g_WgChanged, 1u);
    memoryBarrierShared();
    barrier();

    if (gl_LocalInvocationID.x == 0u && g_WgChanged != 0u) {
      atomicOr(ChangedFlag, 1u);
    }
  } else if (kMergeFlagMode == 1u && Merged && ChangedFlag == 0u) {
    atomicOr(ChangedFlag, 1u);
  }
}
