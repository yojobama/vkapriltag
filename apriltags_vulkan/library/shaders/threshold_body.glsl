// Shared body for threshold.comp / threshold_u8.comp; the wrapper declares Decimated[],
// Thresholded, DECIMATED_AT(i) and STORE_THRESHOLDED(i, v).
layout(local_size_x_id = 0, local_size_x = 16, local_size_y_id = 1, local_size_y = 16) in;
layout(constant_id = 3) const uint kRun = 4;

layout(std430, binding = 1) readonly buffer FilteredMinMaxBlock { uint MinMaxFiltered[]; };

layout(push_constant) uniform PushConstants {
  uint DecimatedWidth;
  uint DecimatedHeight;
  uint MinWhiteBlackDiff;
  uint BlockWidth;
} Pc;

// Final adaptive threshold (InternalThreshold): writes 127 (ambiguous), 0 (black) or 255 (white) for kRun pixels
// of a row. Reads MinMaxFiltered[] and the decimated image.
void main() {
  uint x0 = gl_GlobalInvocationID.x * kRun;
  uint y = gl_GlobalInvocationID.y;
  if (x0 >= Pc.DecimatedWidth || y >= Pc.DecimatedHeight) return;
  uint XEnd = min(x0 + kRun, Pc.DecimatedWidth);
  uint Row = y * Pc.DecimatedWidth;
  // BlockWidth is the host's ceil-rounded block grid (DecimatedWidth need not be a multiple of 4).
  uint BlockRow = (y / 4u) * Pc.BlockWidth;

  uint Block = 0xffffffffu;
  uint mn = 0u, mx = 0u;
  for (uint x = x0; x < XEnd; ++x) {
    if (x / 4u != Block) {
      Block = x / 4u;
      uint Packed = MinMaxFiltered[Block + BlockRow];
      mn = Packed & 0xffu;
      mx = (Packed >> 8u) & 0xffu;
    }
    uint Result;
    if (mx - mn < Pc.MinWhiteBlackDiff) {
      Result = 127u;
    } else {
      uint Thresh = mn + (mx - mn) / 2u;
      Result = (uint(DECIMATED_AT(Row + x)) > Thresh) ? 255u : 0u;
    }
    STORE_THRESHOLDED(Row + x, Result);
  }
}
