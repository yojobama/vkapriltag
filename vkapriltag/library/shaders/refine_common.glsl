// Shared by refine_sides.comp and refine_clip.comp. FRAME_BUFFER (tools/gpu_refine_probe) reads the frame from a
// storage buffer in place of the texture unit.
#ifdef FRAME_BUFFER
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#endif
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = 64) in;

struct QuadIn { vec2 p[4]; float Reversed; float Pad; };
struct SideOut { vec4 Line; float Used, Touching, WidthSum, WidthN; };  // the line's point is relative to the quad's centre
struct QuadOut { vec2 p[4]; float Delta, ok, Shrink, Pad; };

layout(std430, binding = 0) readonly buffer QuadsBlock { QuadIn Quads[]; };
layout(std430, binding = 1) buffer SidesBlock { SideOut Sides[]; };
layout(std430, binding = 2) writeonly buffer OutBlock { QuadOut Results[]; };
#ifndef FRAME_BUFFER
layout(binding = 3) uniform sampler2D g_Frame;  // unnormalised coordinates, linear filter
#else
layout(std430, binding = 3) readonly buffer FrameBlock { uint8_t Frame[]; };
#endif
layout(push_constant) uniform Pc { int Width, Height, Decimation, Cells, Base; };  // base: the first quad

#ifndef FRAME_BUFFER
// Reads one grey level of the frame, 0 to 255.
// p: the pixel.
int Pixel(ivec2 p) { return int(texelFetch(g_Frame, p, 0).r * 255.0 + 0.5); }
#else
int Pixel(ivec2 p) { return int(Frame[p.y * Width + p.x]); }
#endif

// Samples the frame with bilinear interpolation. Returns false outside it.
// at: the position, with pixel centres at halves.
// v: receives the grey level.
bool Sample(vec2 at, out float v) {
  const vec2 q = at - 0.5, f = floor(q);
  const ivec2 i = ivec2(f);
  v = 0;
  if (any(lessThan(i, ivec2(0))) || i.x >= Width - 1 || i.y >= Height - 1) return false;
#ifndef FRAME_BUFFER
  v = textureLod(g_Frame, at, 0.0).r * 255.0;
#else
  const vec2 w = q - f;
  const int o = i.y * Width + i.x;
  const vec4 t = vec4(int(Frame[o]), int(Frame[o + 1]), int(Frame[o + Width]), int(Frame[o + Width + 1]));
  const vec2 r = mix(t.xz, t.yw, w.x);
  v = mix(r.x, r.y, w.y);
#endif
  return true;
}

// Gives the centre of a quad, the mean of its corners.
// q: the quad.
vec2 Centre(QuadIn q) { return 0.25 * (q.p[0] + q.p[1] + q.p[2] + q.p[3]); }

// Gives the mean length of a quad's sides in pixels.
// q: the quad.
float MeanSide(QuadIn q) {
  return 0.25 * (distance(q.p[0], q.p[1]) + distance(q.p[1], q.p[2]) + distance(q.p[2], q.p[3]) + distance(q.p[3], q.p[0]));
}
