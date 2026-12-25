// Shared body for blob_diff.comp / blob_diff_u8.comp; the wrapper declares Thresholded and THRESHOLDED_AT(i).
// QBPoint.x/.y hold doubled decimated coordinates (2 * pixel + offset), not the decimated pixel index.
layout(local_size_x_id = 0, local_size_x = 16, local_size_y_id = 1, local_size_y = 16) in;
// Non-zero when Parent[] points every pixel at a run start that points at its root
// (uf_count_runs.comp) rather than at the root itself.
layout(constant_id = 3) const uint kTwoHop = 0u;
// Non-zero: workgroups of 16 x 4 threads are dispatched over the listed cells, four per cell
// (cell_list.glsl), each covering 16 pixels of the cell's 4 rows.
layout(constant_id = 4) const uint kSparse = 0u;

layout(std430, binding = 0) readonly buffer ParentBlock { uint Parent[]; };
layout(std430, binding = 1) writeonly buffer CompactedBlock { uint Compacted[]; };
layout(std430, binding = 2) buffer CounterBlock { uint Counter; };
layout(std430, binding = 3) writeonly buffer KeysBlock { uvec2 Keys[]; };
// Read only when HonourChangedFlag is set.
layout(std430, binding = 4) readonly buffer ChangedBlock { uint ChangedFlag; };
layout(std430, binding = 5) readonly buffer BlobSizeBlock { uint BlobSize[]; };

#define CELL_LIST_BINDING 7
#include "cell_list.glsl"

layout(push_constant) uniform PushConstants {
  uint Width;
  uint Height;
  uint Capacity;
  // Non-zero: return early if labelling has not converged (Parent[] then holds
  // unfinished union-find pointers).
  uint HonourChangedFlag;
  // Must equal uf_final.comp's MinBlobPixels.
  uint MinBlobPixels;
} Pc;

// Gives the threshold code of a pixel: 0 black, 1 ambiguous, 2 white.
// i: the pixel's index.
uint CodeAt(uint i) { return PackThreshCode(uint(THRESHOLDED_AT(i))); }

// Tells whether a pixel belongs to a blob large enough to matter, judged by the count of its root.
// i: the pixel's index.
// Root: receives the blob's root label.
bool Usable(uint i, out uint Root) {
  Root = Parent[i];
  if (kTwoHop != 0u) Root = Parent[Root];
  return BlobSize[Root] >= Pc.MinBlobPixels;
}

// Stores one boundary point and its (rep0, rep1) grouping key, dropping it when the output is full.
// hash_group.comp reads the key as one 8-byte access.
// Pos: the slot in the output.
// RepA: one blob's root.
// RepB: the other blob's root.
// px: the point's x.
// py: the point's y.
// gx: the gradient sign along x.
// gy: the gradient sign along y.
void Put(uint Pos, uint RepA, uint RepB, uint px, uint py, int gx, int gy) {
  if (Pos >= Pc.Capacity) return;

  Compacted[Pos] = PackQBPoint(px, py, gx, gy);

  Keys[Pos] = uvec2(min(RepA, RepB), max(RepA, RepB));
}

// Emits up to 4 boundary points (E, SE, S, SW) per interior pixel of opposite colour to its neighbour.
// Reads Thresholded, then Parent[] and BlobSize[] only next to the other colour; appends to Compacted[] and Keys[]
// with one counter step per pixel.
void main() {
  if (Pc.HonourChangedFlag != 0u && ChangedFlag != 0u) return;
  uint x = gl_GlobalInvocationID.x + 1u;
  uint y = gl_GlobalInvocationID.y + 1u;
  if (kSparse != 0u) {
    // Four workgroups per cell, each 16 pixels wide; the cell's four rows are the local y.
    uint XFirst, YRow;
    CellOfGroup(gl_WorkGroupID.x & ~3u, Pc.Width, XFirst, YRow);
    x = XFirst + (gl_WorkGroupID.x & 3u) * 16u + gl_LocalInvocationID.x;
    y = YRow + gl_LocalInvocationID.y;
  }
  if (x < 1u || y < 1u || x + 1u >= Pc.Width || y + 1u >= Pc.Height) return;

  uint Idx = x + y * Pc.Width;
  uint c0 = CodeAt(Idx);
  // Ambiguous pixel: contributes nothing.
  if (c0 == 1u) return;

// Neighbour samples; the interior-only dispatch keeps all five in range.
  uint IdxE = Idx + 1u;
  uint IdxSE = Idx + Pc.Width + 1u;
  uint IdxS = Idx + Pc.Width;
  uint IdxSW = Idx + Pc.Width - 1u;
  uint IdxW = Idx - 1u;

  uint cE = CodeAt(IdxE);
  uint CSE = CodeAt(IdxSE);
  uint cS = CodeAt(IdxS);
  uint CSW = CodeAt(IdxSW);

  // Connections E, SE, S, SW: a candidate when the pair straddles black/white.
  // With c0 in {0, 2}, c0 + cN == 2 implies cN == 2 - c0.
  bool CandE = (c0 + cE == 2u);
  bool CandSE = (c0 + CSE == 2u);
  bool CandS = (c0 + cS == 2u);
  bool CandSW = (c0 + CSW == 2u);
  if (!(CandE || CandSE || CandS || CandSW)) return;

  // Blob too small: contributes nothing.
  uint Rep0;
  if (!Usable(Idx, Rep0)) return;

  // Every candidate neighbour has code 2 - c0, and E-SE, SE-S and S-SW are 4-adjacent, so a
  // candidate next to another candidate in that chain shares its root and its blob-size test.
  uint rE = 0u, RSE = 0u, rS = 0u, RSW = 0u;
  bool WantS = CandS && Usable(IdxS, rS);
  bool WantSE = false;
  if (CandSE) {
    if (CandS) {
      RSE = rS;
      WantSE = WantS;
    } else {
      WantSE = Usable(IdxSE, RSE);
    }
  }
  bool WantE = false;
  if (CandE) {
    if (CandSE) {
      rE = RSE;
      WantE = WantSE;
    } else {
      WantE = Usable(IdxE, rE);
    }
  }
  bool WantSW = false;
  if (CandSW) {
    if (CandS) {
      RSW = rS;
      WantSW = WantS;
    } else {
      WantSW = Usable(IdxSW, RSW);
    }
  }
  // Skip SW when W and S are labelled, unambiguous and differ: W's own SE connection covers that edge.
  // W and S each share a usable blob, with SW or with this pixel, so their blob-size tests always pass.
  if (WantSW && x != 1u) {
    uint cW = CodeAt(IdxW);
    if (cW != 1u && cS != 1u && cS != cW) WantSW = false;
  }

  // Gradient signs from code comparison (codes are monotonic in threshold
  // value); only consumed where the matching Want* holds.
  int GSE = (CSE > c0) ? 1 : -1;
  int GSWx = (CSW > c0) ? -1 : 1;
  int GSWy = (CSW > c0) ? 1 : -1;

  // One counter increment per pixel, however many of its four connections are valid.
  uint Count = uint(WantE) + uint(WantSE) + uint(WantS) + uint(WantSW);
  if (Count == 0u) return;
  uint Pos = atomicAdd(Counter, Count);
  if (WantE) Put(Pos++, Rep0, rE, x * 2u + 1u, y * 2u, (cE > c0) ? 1 : -1, 0);
  if (WantSE) Put(Pos++, Rep0, RSE, x * 2u + 1u, y * 2u + 1u, GSE, GSE);
  if (WantS) Put(Pos++, Rep0, rS, x * 2u, y * 2u + 1u, 0, (cS > c0) ? 1 : -1);
  if (WantSW) Put(Pos, Rep0, RSW, x * 2u - 1u, y * 2u + 1u, GSWx, GSWy);
}
