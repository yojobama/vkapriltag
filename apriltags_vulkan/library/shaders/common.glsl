// Shared definitions for the AprilTag Vulkan compute shaders. They need only core GLSL/SPIR-V: no vendor extensions,
// no shaderInt64 / shaderFloat64.
#ifndef APRILTAG_COMMON_GLSL
#define APRILTAG_COMMON_GLSL

// Packs a pixel coordinate pair into 14 bits each (max 16383 per axis); shared by QBPoint and IPoint.
// x: the column.
// y: the row.
uint PackXY(uint x, uint y) {
  return (x & 0x3FFFu) | ((y & 0x3FFFu) << 14u);
}

// Gives the x of a pair packed by PackXY, from the low 14 bits.
// xy: the packed pair.
uint UnpackX(uint xy) { return xy & 0x3FFFu; }

// Gives the y of a pair packed by PackXY, from the next 14 bits.
// xy: the packed pair.
uint UnpackY(uint xy) { return (xy >> 14u) & 0x3FFFu; }

// Threshold codes: the thresholded buffer holds 0 (black), 127 (ambiguous) or 255 (white); the code is 0, 1 or 2.
// The mapping is monotonic, so comparisons and v0 + vN == 255 tests carry over to the codes.

// Turns a threshold value of 0, 127 or 255 into the code 0, 1 or 2, without branches.
// v: the threshold value.
uint PackThreshCode(uint v) { return (v + 1u) >> 7u; }

// A boundary candidate point (frc971::apriltag::QuadBoundaryPoint) in one uint32, gx and gy in {-1, 0, 1}.
// Layout: bits [0:13] x, [14:27] y, [28:29] gx+1, [30:31] gy+1.
struct QBPoint {
  uint x;
  uint y;
  int gx;
  int gy;
};

// Packs a boundary point into one word in QBPoint's layout.
// x: the column.
// y: the row.
// gx: the gradient sign along x.
// gy: the gradient sign along y.
uint PackQBPoint(uint x, uint y, int gx, int gy) {
  return PackXY(x, y) | (uint(gx + 1) << 28u) | (uint(gy + 1) << 30u);
}

// Unpacks a word made by PackQBPoint into its fields.
// Packed: the packed point.
QBPoint UnpackQBPoint(uint Packed) {
  QBPoint p;
  p.x = UnpackX(Packed);
  p.y = UnpackY(Packed);
  p.gx = int((Packed >> 28u) & 0x3u) - 1;
  p.gy = int((Packed >> 30u) & 0x3u) - 1;
  return p;
}

// Min/max extents and statistics of one (rep0, rep1) blob pair (frc971::apriltag::MinMaxExtents). Workgroups write
// kExtentsCopies copies of blobs below kPrivateExtentsBlobs, folded by select_blobs.comp; see ExtentsSlot.
const uint kExtentsCopies = 8u;
const uint kPrivateExtentsBlobs = 4096u;

// Gives the index in the extents buffer of one copy of a blob's accumulator. Copy 0 is at bi, and copy c > 0
// of a blob below kPrivateExtentsBlobs is at MaxRawBlobs + (c - 1) * kPrivateExtentsBlobs + bi.
// bi: the blob's index.
// Copy: the copy's number.
// MaxRawBlobs: the number of blobs copy 0 has room for.
uint ExtentsSlot(uint bi, uint Copy, uint MaxRawBlobs) {
  if (Copy == 0u || bi >= kPrivateExtentsBlobs) return bi;
  return MaxRawBlobs + (Copy - 1u) * kPrivateExtentsBlobs + bi;
}

// Field order matters: Count and PxgxPlusPygySum are adjacent at byte offset 16, forming one aligned
// 64-bit word (u64 index slot * 4 + 2) used by reduce_extents_hash_atomic64_x4.comp.
struct MinMaxExtentsGpu {
  int MinX;
  int MinY;
  int MaxX;
  int MaxY;
  uint Count;
  int PxgxPlusPygySum;
  int GxSum;
  int GySum;
};

// A selected point with its compact blob index and an angle sort key around the blob centroid
// (frc971::apriltag::IndexPoint without gx/gy and padding). x/y use QBPoint's packed encoding.
struct IPoint {
  uint BlobIndex;
  uint xy;
  uint ThetaKey;
};

// Line-fit record in two words; the host rebuilds the moments from x2, y2, W (RawLineFitPoint in Types.h).
// x2, y2 are the point's doubled decimated coordinates plus 1.
// Bounds: x2, y2 <= 16383; W <= 361 (gradient length + 1); BlobIndex < 65536.
struct RawLineFitPoint {
  uint xy2;     // x2 in bits [0:13], y2 in bits [14:27]
  uint WBlob;  // W in bits [0:9], BlobIndex in bits [10:31]
};

// Packs the doubled coordinates into the xy2 word of a RawLineFitPoint.
// x2: the doubled column.
// y2: the doubled row.
uint PackLineFitXY2(int x2, int y2) {
  return (uint(x2) & 0x3FFFu) | ((uint(y2) & 0x3FFFu) << 14u);
}

// Packs the weight and the blob index into the WBlob word of a RawLineFitPoint.
// W: the gradient weight.
// BlobIndex: the blob's index.
uint PackLineFitWBlob(int W, uint BlobIndex) {
  return (uint(W) & 0x3FFu) | (BlobIndex << 10u);
}

#endif // APRILTAG_COMMON_GLSL
