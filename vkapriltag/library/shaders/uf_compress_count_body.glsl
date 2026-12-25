// Shared body for uf_compress_count.comp / uf_compress_count_u8.comp; the wrapper declares
// Thresholded and THRESHOLDED_AT(i).
layout(local_size_x_id = 0, local_size_x = 256) in;

layout(std430, binding = 0) buffer ParentBlock { uint Parent[]; };
layout(std430, binding = 1) readonly buffer ChangedBlock { uint ChangedFlag; };
layout(std430, binding = 3) buffer BlobSizeBlock { uint BlobSize[]; };

layout(push_constant) uniform PushConstants {
  uint Width;
  uint Height;
  uint HonourChangedFlag;
  // Must equal blob_diff.comp's MinBlobPixels.
  uint MinBlobPixels;
} Pc;

// uf_compress.comp plus uf_final.comp's saturating pixel count: points Parent[i] at its root and counts the pixel
// in BlobSize[]. With HonourChangedFlag set and ChangedFlag zero the walk is skipped.
void main() {
  uint i = gl_GlobalInvocationID.x;
  uint Total = Pc.Width * Pc.Height;
  if (i >= Total) return;

  uint p = Parent[i];
  uint n = i;
  if (!(Pc.HonourChangedFlag != 0u && ChangedFlag == 0u)) {
    const uint Original = p;
    while (p != n) {
      n = p;
      p = Parent[n];
    }
    // Each thread owns Parent[i], so Original is still its current value.
    if (n != Original) Parent[i] = n;
  } else {
    n = p;
  }

  // Ambiguous (127) pixels are skipped; counting stops once a blob reaches MinBlobPixels.
  if (PackThreshCode(uint(THRESHOLDED_AT(i))) == 1u) return;
  if (BlobSize[n] >= Pc.MinBlobPixels) return;
  atomicAdd(BlobSize[n], 1u);
}
