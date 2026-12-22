// Bit masks: a byte per 4 pixels of a row, white bits in the low half, black in the high half, none if ambiguous.
// The union-find nodes are the first pixels of the runs within each word of 16 pixels.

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

// The left pixel and row of this thread's word; false outside the frame.
bool ThreadWord(out uint x0, out uint y) {
  uint cells_x = (pc.width + 63u) / 64u;
  uint cell = cell_list[gl_WorkGroupID.x];
  x0 = (cell % cells_x) * 64u + (gl_LocalInvocationID.x & 3u) * 16u;
  y = (cell / cells_x) * 4u + ((gl_LocalInvocationID.x >> 2u) & 3u);
  return x0 < pc.width && y < pc.height;
}

// The first pixel of the run of `plane` (16 bits) that holds pixel `bit`.
uint RunStart(uint plane, uint bit) { return uint(findMSB(~plane & ((1u << bit) - 1u)) + 1); }

// The pixels of each half of `planes` whose left neighbour in the word is not in the same half.
uint Starts(uint planes) { return planes & ~((planes & 0x7FFF7FFFu) << 1u); }
