// The list of the blobs of more than one run, shared by sort_points_local_body.glsl and select_blobs.comp.

// A blob of more than kLocalCap points and the first workgroup of its share of modes 1 and 2.
struct LargeBlob {
  uint blob;
  uint first_run_group;
  uint first_merge_group;
};
