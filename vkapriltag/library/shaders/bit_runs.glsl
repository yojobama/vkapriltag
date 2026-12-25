// Bit masks: a byte per 4 pixels of a row, white bits in the low half, black in the high half, none if ambiguous.
// Nodes are the runs within each word of 16 pixels, numbered 16 * place + position; places number the words cell by cell.

// Needs Pc.Width, Pc.Height, MASK_BINDING and CELL_LIST_BINDING. A workgroup takes a listed cell of 4 by 4 words,
// with 1 thread per word for each 16 threads in it.
layout(local_size_x_id = 0, local_size_x = 16) in;
layout(std430, binding = MASK_BINDING) readonly buffer MasksBlock { uint Masks[]; };
layout(std430, binding = CELL_LIST_BINDING) readonly buffer CellListBlock { uint CellList[]; };

// Regroups a word of 4 mask bytes: the white pixels of 16 go in the low half, the black ones in the high half.
// m: four mask bytes, one per 4 pixels.
uint Planes(uint m) {
  m = (m & 0xF00FF00Fu) | ((m & 0x00F000F0u) << 4u) | ((m & 0x0F000F00u) >> 4u);
  return (m & 0xFF0000FFu) | ((m & 0x0000FF00u) << 8u) | ((m & 0x00FF0000u) >> 8u);
}

// Gives this thread's share of a word's pixels, so that the threads of one word
// cover all 16; the mask holds it in both halves.
uint Share() {
  const uint Width = 256u / gl_WorkGroupSize.x;
  uint Bits = ((1u << Width) - 1u) << ((gl_LocalInvocationID.x >> 4u) * Width);
  return Bits | (Bits << 16u);
}

// Gives the number of mask words in a row of the frame, each of which covers 16 pixels.
uint MaskWords() { return (Pc.Width + 15u) / 16u; }

// Finds the left pixel, row and place of this thread's word in its listed cell. Returns false outside the frame.
// x0: the word's left pixel.
// y: the word's row.
// Place: the word's place.
bool ThreadWord(out uint x0, out uint y, out uint Place) {
  uint CellsX = (Pc.Width + 63u) / 64u;
  uint Cell = CellList[gl_WorkGroupID.x];
  Place = Cell * 16u + (gl_LocalInvocationID.x & 15u);
  x0 = (Cell % CellsX) * 64u + (gl_LocalInvocationID.x & 3u) * 16u;
  y = (Cell / CellsX) * 4u + ((gl_LocalInvocationID.x >> 2u) & 3u);
  return x0 < Pc.Width && y < Pc.Height;
}

// Keeps the pixels of each half whose left neighbour in the word is not in the same half,
// which are the first pixels of the runs.
// WordPlanes: white pixels of a word in the low half, black ones in the high half.
uint Starts(uint WordPlanes) { return WordPlanes & ~((WordPlanes & 0x7FFF7FFFu) << 1u); }

// Mali's shifts and bitwise operations cost four times an addition or a comparison, hence the carries below.

// Isolates the lowest set bit of a value; gives 0 for 0.
// v: the value.
uint LowestBit(uint v) { return v & (~v + 1u); }

// Gives the pixels of a run from one of its pixels on, as far as the run goes within its half.
// Plane: the pixels of the run's colour.
// Bit: the bit of the first pixel wanted.
uint RunFrom(uint Plane, uint Bit) { return Plane & ~(Plane + Bit); }

// Folds a pixel of either half of a word's planes into a pixel of the word.
// Bit: a single bit of either half.
uint Pixel(uint Bit) { return Bit > 0xFFFFu ? Bit >> 16u : Bit; }

// Finds where the runs of either colour start in a word, as one bit per pixel.
// WordPlanes: the word's white and black pixels, as from Planes.
uint RunStarts(uint WordPlanes) {
  uint StartBits = Starts(WordPlanes);
  return (StartBits | (StartBits >> 16u)) & 0xFFFFu;
}

// Gives the position, among the runs of its word, of the run that holds a labelled pixel. The first run is 0.
// WordStarts: where the runs of the word start.
// Bit: the pixel's bit.
uint Position(uint WordStarts, uint Bit) { return uint(bitCount(WordStarts & (Bit + Bit - 1u))) - 1u; }

// Gives the place of the word to the left, crossing into the previous cell when needed.
// Place: a word's place.
uint LeftPlace(uint Place) { return (Place & 3u) != 0u ? Place - 1u : Place - 13u; }

// Gives the place of the word to the right, crossing into the next cell when needed.
// Place: a word's place.
uint RightPlace(uint Place) { return (Place & 3u) != 3u ? Place + 1u : Place + 13u; }

// Gives the place of the word in the row below, crossing into the cell below when needed.
// Place: a word's place.
uint LowerPlace(uint Place) { return (Place & 12u) != 12u ? Place + 4u : Place + ((Pc.Width + 63u) / 64u) * 16u - 12u; }

// Gives the index in Parent[] and BlobSize[] of a run. They hold the first runs of all words, then the second
// ones, and so on, so that the entries in use lie together.
// Place: the word's place.
// RunPosition: the run's position in its word.
uint Entry(uint Place, uint RunPosition) {
  uint Places = ((Pc.Width + 63u) / 64u) * ((Pc.Height + 3u) / 4u) * 16u;
  return Place + RunPosition * Places;
}

// Gives the entry of a node, which is numbered 16 * place + position.
// Node: the node's number.
uint Slot(uint Node) { return Entry(Node >> 4u, Node & 15u); }
