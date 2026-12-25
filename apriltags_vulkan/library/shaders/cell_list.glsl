// The cells listed by threshold_block_u8.comp. A cell is
// 64 x 4 decimated pixels, numbered row by row. The includer defines CELL_LIST_BINDING.
layout(std430, binding = CELL_LIST_BINDING) readonly buffer CellListBlock { uint CellList[]; };

// Gives the left pixel column of a listed cell and the row that a workgroup takes of it, with four workgroups per cell.
// Group: the workgroup's index.
// Width: the decimated image's width.
// XFirst: receives the column of the cell's left edge.
// y: receives the row.
void CellOfGroup(uint Group, uint Width, out uint XFirst, out uint y) {
  uint CellsX = (((Width + 3u) / 4u) + 15u) / 16u;
  uint Cell = CellList[Group / 4u];
  XFirst = (Cell % CellsX) * 64u;
  y = (Cell / CellsX) * 4u + (Group & 3u);
}
