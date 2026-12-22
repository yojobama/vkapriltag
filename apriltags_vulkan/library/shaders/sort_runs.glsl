// How sort_points_local_body.glsl cuts blobs into runs, shared with select_blobs.comp, which lists the blobs
// of more than one run. The includer defines the constants kLocalCap, kShortRun, kShortRunCap
// and kShortRunBlobs.
//
// The first kShortRunBlobs selected blobs, if of at most kShortRunCap points, are cut into runs of kShortRun
// points, the others into runs of kLocalCap.
uint RunLength(uint blob, uint count) {
  return blob < kShortRunBlobs && count <= kShortRunCap ? kShortRun : kLocalCap;
}

// A blob of more than one run and the first workgroup of its share of modes 1 and 2.
struct LargeBlob {
  uint blob;
  uint first_run_group;
  uint first_merge_group;
};
