// Helpers treating a subgroupBallot() uvec4 as one flat 128-bit mask (bit i in component i/32).
// Include only from shaders that declare GL_KHR_shader_subgroup_ballot.

// Gives the index of the lowest set bit of a 128-bit mask, or 128 if none is set.
// v: the mask.
uint FindLSB128(uvec4 v) {
  if (v.x != 0u) return uint(findLSB(v.x));
  if (v.y != 0u) return 32u + uint(findLSB(v.y));
  if (v.z != 0u) return 64u + uint(findLSB(v.z));
  if (v.w != 0u) return 96u + uint(findLSB(v.w));
  return 128u;
}

// Counts the set bits of a 128-bit mask.
// v: the mask.
uint PopCount128(uvec4 v) {
  return uint(bitCount(v.x)) + uint(bitCount(v.y)) + uint(bitCount(v.z)) + uint(bitCount(v.w));
}

// Tells whether a 128-bit mask has any bit set.
// v: the mask.
bool AnyBits128(uvec4 v) {
  return (v.x | v.y | v.z | v.w) != 0u;
}

// Clears in one 128-bit mask the bits set in another.
// a: the mask to keep from.
// b: the bits to clear.
uvec4 AndNot128(uvec4 a, uvec4 b) {
  return a & ~b;
}
