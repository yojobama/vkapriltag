// Shared body for uf_count_runs.comp / uf_count_runs_u8.comp; the wrapper declares Thresholded and
// THRESHOLDED_AT(i), and THRESHOLDED_WORD(w) when the codes can be read 4 to a word.
// Runs after uf_init_scan.comp and uf_merge.comp. A root's BlobSize[] already holds its own piece's share, so it
// reaches MinBlobPixels exactly when the blob has that many pixels. Every pointer the merge can leave in Parent[]
// leads to a piece's first or a segment's last pixel.
layout(local_size_x_id = 0, local_size_x = 256) in;

layout(std430, binding = 0) buffer ParentBlock { uint Parent[]; };
layout(std430, binding = 2) buffer BlobSizeBlock { uint BlobSize[]; };

// Non-zero: workgroups are dispatched over the listed cells, four (one per row) of 16 threads each
// (cell_list.glsl).
layout(constant_id = 3) const uint kSparse = 0u;

#define CELL_LIST_BINDING 3
#include "cell_list.glsl"

layout(push_constant) uniform PushConstants {
  uint Width;
  uint Height;
  // Must equal blob_diff.comp's MinBlobPixels.
  uint MinBlobPixels;
  // uf_init_scan's segment length (a power of two).
  uint Segment;
} Pc;

// Points the first pixel of every piece and the last of every segment at its root, so a root is Parent[Parent[i]]
// (blob_diff.comp, kTwoHop), and adds the pieces' lengths to BlobSize[root] up to MinBlobPixels.
void main() {
  uint x0 = gl_GlobalInvocationID.x * 4u;
  uint y = gl_GlobalInvocationID.y;
  if (kSparse != 0u) {
    uint XFirst;
    CellOfGroup(gl_WorkGroupID.x, Pc.Width, XFirst, y);
    x0 = XFirst + gl_LocalInvocationID.x * 4u;
  }
  if (x0 >= Pc.Width || y >= Pc.Height) return;
  uint Row = y * Pc.Width;
  uint XEnd = min(x0 + 4u, Pc.Width);
#ifdef THRESHOLDED_WORD
  bool Whole = (Pc.Width & 3u) == 0u;
  uint Word = Whole ? THRESHOLDED_WORD((Row + x0) >> 2u) : 0u;
#endif
  uint Prev = (x0 > 0u) ? uint(THRESHOLDED_AT(Row + x0 - 1u)) : 127u;
  for (uint k = 0u; k < 4u; ++k) {
    uint x = x0 + k;
    if (x >= XEnd) break;
#ifdef THRESHOLDED_WORD
    uint v = Whole ? ((Word >> (8u * k)) & 0xFFu) : uint(THRESHOLDED_AT(Row + x));
#else
    uint v = uint(THRESHOLDED_AT(Row + x));
#endif
    bool Joins = x > 0u && Prev == v;
    Prev = v;
    if (v == 127u) continue;
    uint SegPos = x & (Pc.Segment - 1u);
    bool PieceFirst = !Joins || SegPos == 0u;
    if (!PieceFirst && SegPos != Pc.Segment - 1u) continue;

    uint i = Row + x;
    uint n = Parent[i];
    if (n == i) continue;
    uint p = Parent[n];
    while (p != n) {
      n = p;
      p = Parent[n];
    }
    Parent[i] = n;
    // A piece's first pixel is not a root here, so no other invocation writes its entry.
    if (PieceFirst && BlobSize[n] < Pc.MinBlobPixels) atomicAdd(BlobSize[n], BlobSize[i]);
  }
}
