// Shared body for uf_final.comp / uf_final_u8.comp; the wrapper declares Thresholded and
// THRESHOLDED_AT(i).
layout(local_size_x_id = 0, local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer ParentBlock { uint Parent[]; };
layout(std430, binding = 1) buffer BlobSizeBlock { uint BlobSize[]; };

layout(push_constant) uniform PushConstants {
  uint Width;
  uint Height;
  // Must equal blob_diff.comp's MinBlobPixels.
  uint MinBlobPixels;
} Pc;

// Saturating pixel count per blob, after the union find and with BlobSize[] zeroed: adds each unambiguous pixel
// to BlobSize[] of its root until MinBlobPixels, so the count is only reliable as a test against that.
void main() {
  uint i = gl_GlobalInvocationID.x;
  uint Total = Pc.Width * Pc.Height;
  if (i >= Total) return;
  if (PackThreshCode(uint(THRESHOLDED_AT(i))) == 1u) return;
  uint r = Parent[i];
  if (BlobSize[r] >= Pc.MinBlobPixels) return;
  atomicAdd(BlobSize[r], 1u);
}
