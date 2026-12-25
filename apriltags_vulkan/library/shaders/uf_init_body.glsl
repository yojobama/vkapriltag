// Shared body for uf_init.comp / uf_init_u8.comp; the wrapper declares Thresholded and
// THRESHOLDED_AT(i).
layout(local_size_x_id = 0, local_size_x = 16, local_size_y_id = 1, local_size_y = 16) in;
layout(constant_id = 3) const uint kRun = 4;

layout(std430, binding = 0) writeonly buffer ParentBlock { uint Parent[]; };

layout(push_constant) uniform PushConstants {
  uint Width;
  uint Height;
} Pc;

// Initialises Parent[] for kRun pixels of a row: a pixel joining its left neighbour (same non-ambiguous value)
// points at its run's start in the chunk, or at the chunk's left neighbour; others are their own root.
void main() {
  uint x0 = gl_GlobalInvocationID.x * kRun;
  uint y = gl_GlobalInvocationID.y;
  if (x0 >= Pc.Width || y >= Pc.Height) return;
  uint Row = y * Pc.Width;
  uint XEnd = min(x0 + kRun, Pc.Width);

  uint Prev = (x0 > 0u) ? uint(THRESHOLDED_AT(Row + x0 - 1u)) : 0u;
  uint RunStart = Row + x0 - 1u;
  for (uint x = x0; x < XEnd; ++x) {
    uint i = Row + x;
    uint v = uint(THRESHOLDED_AT(i));
    bool JoinLeft = (v != 127u) && (x > 0u) && (Prev == v);
    if (!JoinLeft) RunStart = i;
    Parent[i] = RunStart;
    Prev = v;
  }
}
