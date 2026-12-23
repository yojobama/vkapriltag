// Shared by refine_sides.comp and refine_clip.comp. FRAME_BUFFER (tools/gpu_refine_probe) reads the frame from a
// storage buffer in place of the texture unit.
#ifdef FRAME_BUFFER
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#endif
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = 64) in;

struct QuadIn { vec2 p[4]; float reversed; float pad; };
struct SideOut { vec4 line; float used, touching, width_sum, width_n; };  // the line's point is relative to the quad's centre
struct QuadOut { vec2 p[4]; float delta, ok, shrink, pad; };

layout(std430, binding = 0) readonly buffer Quads { QuadIn quads[]; };
layout(std430, binding = 1) buffer Sides { SideOut sides[]; };
layout(std430, binding = 2) writeonly buffer Out { QuadOut results[]; };
#ifndef FRAME_BUFFER
layout(binding = 3) uniform sampler2D frame;  // unnormalised coordinates, linear filter
#else
layout(std430, binding = 3) readonly buffer Frame { uint8_t frame[]; };
#endif
layout(push_constant) uniform Pc { int width, height, decimation, cells, base; };  // base: the first quad

#ifndef FRAME_BUFFER
int Pixel(ivec2 p) { return int(texelFetch(frame, p, 0).r * 255.0 + 0.5); }
#else
int Pixel(ivec2 p) { return int(frame[p.y * width + p.x]); }
#endif

bool Sample(vec2 at, out float v) {
  const vec2 q = at - 0.5, f = floor(q);
  const ivec2 i = ivec2(f);
  v = 0;
  if (any(lessThan(i, ivec2(0))) || i.x >= width - 1 || i.y >= height - 1) return false;
#ifndef FRAME_BUFFER
  v = textureLod(frame, at, 0.0).r * 255.0;
#else
  const vec2 w = q - f;
  const int o = i.y * width + i.x;
  const vec4 t = vec4(int(frame[o]), int(frame[o + 1]), int(frame[o + width]), int(frame[o + width + 1]));
  const vec2 r = mix(t.xz, t.yw, w.x);
  v = mix(r.x, r.y, w.y);
#endif
  return true;
}

vec2 Centre(QuadIn q) { return 0.25 * (q.p[0] + q.p[1] + q.p[2] + q.p[3]); }
float MeanSide(QuadIn q) {
  return 0.25 * (distance(q.p[0], q.p[1]) + distance(q.p[1], q.p[2]) + distance(q.p[2], q.p[3]) + distance(q.p[3], q.p[0]));
}
