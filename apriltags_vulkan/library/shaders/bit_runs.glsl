// Bit masks: a byte per 4 pixels of a row, white bits in the low half, black in the high half, none if ambiguous.
// The union-find nodes are the runs within each word of 16 pixels, numbered 16 * place + their position in the word.
// Places number the words cell by cell, so that a cell's nodes lie together.

// Needs pc.width, pc.height, MASK_BINDING and CELL_LIST_BINDING. A workgroup takes a listed cell of 4 by 4 words,
// with 1 thread per word for each 16 threads in it.
layout(local_size_x_id = 0, local_size_x = 16) in;
layout(std430, binding = MASK_BINDING) readonly buffer Masks { uint masks[]; };
layout(std430, binding = CELL_LIST_BINDING) readonly buffer CellList { uint cell_list[]; };

// The white pixels of 16 in the low half and the black ones in the high half.
uint Planes(uint m) {
  m = (m & 0xF00FF00Fu) | ((m & 0x00F000F0u) << 4u) | ((m & 0x0F000F00u) >> 4u);
  return (m & 0xFF0000FFu) | ((m & 0x0000FF00u) << 8u) | ((m & 0x00FF0000u) >> 8u);
}

// This thread's share of a word's pixels, in both halves.
uint Share() {
  const uint width = 256u / gl_WorkGroupSize.x;
  uint bits = ((1u << width) - 1u) << ((gl_LocalInvocationID.x >> 4u) * width);
  return bits | (bits << 16u);
}

uint MaskWords() { return (pc.width + 15u) / 16u; }

// The left pixel, row and place of this thread's word; false outside the frame.
bool ThreadWord(out uint x0, out uint y, out uint place) {
  uint cells_x = (pc.width + 63u) / 64u;
  uint cell = cell_list[gl_WorkGroupID.x];
  place = cell * 16u + (gl_LocalInvocationID.x & 15u);
  x0 = (cell % cells_x) * 64u + (gl_LocalInvocationID.x & 3u) * 16u;
  y = (cell / cells_x) * 4u + ((gl_LocalInvocationID.x >> 2u) & 3u);
  return x0 < pc.width && y < pc.height;
}

// The pixels of each half of `planes` whose left neighbour in the word is not in the same half.
uint Starts(uint planes) { return planes & ~((planes & 0x7FFF7FFFu) << 1u); }

// Mali's shifts and bitwise operations cost four times an addition or a comparison, hence the carries below.

uint LowestBit(uint v) { return v & (~v + 1u); }

// The pixels of a run from its pixel `bit` on, as `plane` holds it.
uint RunFrom(uint plane, uint bit) { return plane & ~(plane + bit); }

// A pixel of either half as a pixel of the word.
uint Pixel(uint bit) { return bit > 0xFFFFu ? bit >> 16u : bit; }

// Where the runs of either colour start in a word with these planes.
uint RunStarts(uint planes) {
  uint starts = Starts(planes);
  return (starts | (starts >> 16u)) & 0xFFFFu;
}

// The position among the runs of its word of the run that holds the labelled pixel `bit`.
uint Position(uint run_starts, uint bit) { return uint(bitCount(run_starts & (bit + bit - 1u))) - 1u; }

// The places next to a word's.
uint LeftPlace(uint place) { return (place & 3u) != 0u ? place - 1u : place - 13u; }
uint RightPlace(uint place) { return (place & 3u) != 3u ? place + 1u : place + 13u; }
uint LowerPlace(uint place) { return (place & 12u) != 12u ? place + 4u : place + ((pc.width + 63u) / 64u) * 16u - 12u; }

// parent[] and blob_size[] hold the first runs of all words, then the second ones, and so on: the entries in use lie
// together.
uint Entry(uint place, uint position) {
  uint places = ((pc.width + 63u) / 64u) * ((pc.height + 3u) / 4u) * 16u;
  return place + position * places;
}
uint Slot(uint node) { return Entry(node >> 4u, node & 15u); }
