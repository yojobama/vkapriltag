// Times corner refinement in compute shaders on recorded quads: submission, upload, buffer reads, texture unit.
//   gpu_refine_probe SPV_DIR iterations gap_us dump...
// Not part of the build. For x in {refine_sides -> pixel, refine_clip -> clip}, from library/shaders:
//   glslangValidator -V --target-env vulkan1.2 [-DFRAME_BUFFER] x.comp -o SPV_DIR/{pixel,clip}_{tex,buf}.spv
//   g++ -std=c++20 -O2 gpu_refine_probe.cpp -lvulkan
// A dump is int32 width, height, decimation, border cells; the grey frame; then per candidate 17 doubles: corners
// before and after refinement, and whether the border is reversed.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

namespace {
#define VK(x) do { const VkResult r_ = (x); if (r_ != VK_SUCCESS) { std::fprintf(stderr, "%s: %d\n", #x, r_); std::exit(1); } } while (0)

double Now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
double Median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[v.size() / 2]; }

struct QuadIn { float p[4][2], reversed, pad; };
struct QuadOut { float p[4][2], delta, ok, shrink, pad; };
struct Dump { int32_t w, h, dec, cells; std::vector<uint8_t> grey; std::vector<double> quads; size_t n; };

Dump Load(const char *path) {
  std::ifstream f(path, std::ios::binary);
  Dump d{};
  f.read(reinterpret_cast<char *>(&d), 16);
  d.grey.resize(size_t(d.w) * d.h);
  f.read(reinterpret_cast<char *>(d.grey.data()), d.grey.size());
  std::vector<char> rest((std::istreambuf_iterator<char>(f)), {});
  d.quads.resize(rest.size() / 8);
  std::memcpy(d.quads.data(), rest.data(), d.quads.size() * 8);
  d.n = d.quads.size() / 17;
  return d;
}

VkPhysicalDevice phys;
VkDevice dev;
VkPhysicalDeviceMemoryProperties mem;

struct Buf { VkBuffer b; VkDeviceMemory m; void *p; VkDeviceSize n; };
VkDeviceMemory Alloc(VkMemoryRequirements r, VkMemoryPropertyFlags want) {
  for (uint32_t t = 0; t < mem.memoryTypeCount; ++t) {
    if ((r.memoryTypeBits >> t & 1) == 0 || (mem.memoryTypes[t].propertyFlags & want) != want) continue;
    VkMemoryAllocateInfo a{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, r.size, t};
    VkDeviceMemory m;
    VK(vkAllocateMemory(dev, &a, nullptr, &m));
    return m;
  }
  std::fprintf(stderr, "no memory type\n");
  std::exit(1);
}
Buf MakeBuf(VkDeviceSize n, VkMemoryPropertyFlags want) {
  Buf b{};
  b.n = n;
  VkBufferCreateInfo c{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  c.size = n;
  c.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  VK(vkCreateBuffer(dev, &c, nullptr, &b.b));
  VkMemoryRequirements r;
  vkGetBufferMemoryRequirements(dev, b.b, &r);
  b.m = Alloc(r, want | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
  VK(vkBindBufferMemory(dev, b.b, b.m, 0));
  VK(vkMapMemory(dev, b.m, 0, VK_WHOLE_SIZE, 0, &b.p));
  return b;
}

struct Img { VkImage i; VkImageView v; void *p; VkDeviceSize pitch; };
Img MakeImg(int w, int h, bool linear) {
  Img g{};
  VkImageCreateInfo c{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  c.imageType = VK_IMAGE_TYPE_2D;
  c.format = VK_FORMAT_R8_UNORM;
  c.extent = {uint32_t(w), uint32_t(h), 1};
  c.mipLevels = c.arrayLayers = 1;
  c.samples = VK_SAMPLE_COUNT_1_BIT;
  c.tiling = linear ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL;
  c.usage = VK_IMAGE_USAGE_SAMPLED_BIT | (linear ? 0 : VK_IMAGE_USAGE_TRANSFER_DST_BIT);
  c.initialLayout = linear ? VK_IMAGE_LAYOUT_PREINITIALIZED : VK_IMAGE_LAYOUT_UNDEFINED;
  VK(vkCreateImage(dev, &c, nullptr, &g.i));
  VkMemoryRequirements r;
  vkGetImageMemoryRequirements(dev, g.i, &r);
  VkDeviceMemory m = Alloc(r, linear ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT : 0);
  VK(vkBindImageMemory(dev, g.i, m, 0));
  if (linear) {
    VkImageSubresource s{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
    VkSubresourceLayout l;
    vkGetImageSubresourceLayout(dev, g.i, &s, &l);
    char *base;
    VK(vkMapMemory(dev, m, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void **>(&base)));
    g.p = base + l.offset;
    g.pitch = l.rowPitch;
  }
  VkImageViewCreateInfo v{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  v.image = g.i;
  v.viewType = VK_IMAGE_VIEW_TYPE_2D;
  v.format = c.format;
  v.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  VK(vkCreateImageView(dev, &v, nullptr, &g.v));
  return g;
}

// RefineEdges.cpp GrowQuad.
void Grow(float q[4][2], double d) {
  double cx = 0, cy = 0, px[4], py[4], dx[4], dy[4];
  for (int k = 0; k < 4; ++k) cx += 0.25 * q[k][0], cy += 0.25 * q[k][1];
  for (int k = 0; k < 4; ++k) {
    const double ax = q[k][0], ay = q[k][1], ex = q[(k + 1) & 3][0] - ax, ey = q[(k + 1) & 3][1] - ay, len = std::hypot(ex, ey);
    double nx = ey / len, ny = -ex / len;
    if ((ax - cx) * nx + (ay - cy) * ny < 0) nx = -nx, ny = -ny;
    px[k] = ax + nx * d; py[k] = ay + ny * d; dx[k] = ex / len; dy[k] = ey / len;
  }
  for (int k = 0; k < 4; ++k) {
    const int p = (k + 3) & 3;
    const double cr = dx[p] * dy[k] - dy[p] * dx[k];
    if (std::fabs(cr) < 1e-9) return;
    const double t = ((px[k] - px[p]) * dy[k] - (py[k] - py[p]) * dx[k]) / cr;
    q[k][0] = float(px[p] + t * dx[p]);
    q[k][1] = float(py[p] + t * dy[p]);
  }
}
}  // namespace

int main(int argc, char **argv) {
  const std::string dir = argv[1];
  const int iterations = std::atoi(argv[2]), gap = std::atoi(argv[3]);
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.apiVersion = VK_API_VERSION_1_2;
  VkInstanceCreateInfo ic{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ic.pApplicationInfo = &app;
  VkInstance inst;
  VK(vkCreateInstance(&ic, nullptr, &inst));
  uint32_t one = 1;
  vkEnumeratePhysicalDevices(inst, &one, &phys);
  vkGetPhysicalDeviceMemoryProperties(phys, &mem);
  VkPhysicalDeviceProperties props;
  vkGetPhysicalDeviceProperties(phys, &props);
  VkFormatProperties fp;
  vkGetPhysicalDeviceFormatProperties(phys, VK_FORMAT_R8_UNORM, &fp);
  const bool linear_ok = (fp.linearTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;
  std::printf("R8 linear tiling filterable: %d, sub-texel bits %u\n", linear_ok, props.limits.subTexelPrecisionBits);
  float pr = 1;
  VkDeviceQueueCreateInfo qc{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, 0, 1, &pr};
  VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  f12.storageBuffer8BitAccess = VK_TRUE;
  f12.shaderInt8 = VK_TRUE;
  VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f12};
  dc.queueCreateInfoCount = 1;
  dc.pQueueCreateInfos = &qc;
  VK(vkCreateDevice(phys, &dc, nullptr, &dev));
  VkQueue queue;
  vkGetDeviceQueue(dev, 0, 0, &queue);
  VkCommandPoolCreateInfo pc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, 0};
  VkCommandPool pool;
  VK(vkCreateCommandPool(dev, &pc, nullptr, &pool));
  VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cmd;
  VK(vkAllocateCommandBuffers(dev, &ca, &cmd));
  VkEventCreateInfo ec{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
  VkEvent event;
  VK(vkCreateEvent(dev, &ec, nullptr, &event));
  VkFenceCreateInfo fc{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VkFence fence;
  VK(vkCreateFence(dev, &fc, nullptr, &fence));
  VkQueryPoolCreateInfo qp{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qp.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qp.queryCount = 4;
  VkQueryPool stamps;
  VK(vkCreateQueryPool(dev, &qp, nullptr, &stamps));
  VkSamplerCreateInfo sc{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  sc.magFilter = sc.minFilter = VK_FILTER_LINEAR;
  sc.addressModeU = sc.addressModeV = sc.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sc.unnormalizedCoordinates = VK_TRUE;
  VkSampler sampler;
  VK(vkCreateSampler(dev, &sc, nullptr, &sampler));

  // Pipelines: [texture][pass].
  VkDescriptorSetLayout set_layout[2];
  VkPipelineLayout layout[2];
  VkPipeline pipe[2][2];
  VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 400}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 100}};
  VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 100, 2, sizes};
  VkDescriptorPool dpool;
  VK(vkCreateDescriptorPool(dev, &dp, nullptr, &dpool));
  for (int tex = 0; tex < 2; ++tex) {
    VkDescriptorSetLayoutBinding b[4];
    for (uint32_t k = 0; k < 4; ++k) {
      b[k] = {k, k == 3 && tex ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo lc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 4, b};
    VK(vkCreateDescriptorSetLayout(dev, &lc, nullptr, &set_layout[tex]));
    VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, 20};
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &set_layout[tex], 1, &push};
    VK(vkCreatePipelineLayout(dev, &pl, nullptr, &layout[tex]));
    for (int pass = 0; pass < 2; ++pass) {
      std::ifstream f(dir + (pass ? "/clip" : "/pixel") + (tex ? "_tex.spv" : "_buf.spv"), std::ios::binary);
      std::vector<char> code((std::istreambuf_iterator<char>(f)), {});
      VkShaderModuleCreateInfo mc{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code.size(), reinterpret_cast<uint32_t *>(code.data())};
      VkShaderModule mod;
      VK(vkCreateShaderModule(dev, &mc, nullptr, &mod));
      VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
      cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr};
      cp.layout = layout[tex];
      VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cp, nullptr, &pipe[tex][pass]));
    }
  }

  const VkMemoryPropertyFlags coherent = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  for (int a = 4; a < argc; ++a) {
    const Dump d = Load(argv[a]);
    if (d.n == 0) continue;
    std::vector<QuadIn> in(d.n);
    for (size_t i = 0; i < d.n; ++i) {
      for (int k = 0; k < 8; ++k) in[i].p[k / 2][k % 2] = float(d.quads[i * 17 + k]);
      in[i].reversed = float(d.quads[i * 17 + 16]);
    }
    Buf quads = MakeBuf(d.n * sizeof(QuadIn), coherent), sides = MakeBuf(d.n * 4 * 32, coherent);
    Buf out = MakeBuf(d.n * sizeof(QuadOut), VK_MEMORY_PROPERTY_HOST_CACHED_BIT), frame = MakeBuf(d.grey.size(), coherent);
    Img optimal = MakeImg(d.w, d.h, false), linear = linear_ok ? MakeImg(d.w, d.h, true) : Img{};
    std::vector<double> up;
    for (int k = 0; k < 15; ++k) {
      const double t = Now();
      std::memcpy(frame.p, d.grey.data(), d.grey.size());
      up.push_back(Now() - t);
    }
    std::vector<double> up_linear;
    if (linear_ok) {
      for (int k = 0; k < 15; ++k) {
        const double t = Now();
        for (int y = 0; y < d.h; ++y) std::memcpy(static_cast<char *>(linear.p) + y * linear.pitch, d.grey.data() + size_t(y) * d.w, d.w);
        up_linear.push_back(Now() - t);
      }
    }
    std::printf("\n%s: %dx%d d%d, %zu quads; upload buffer %.0f us, linear image %.0f us\n", argv[a], d.w, d.h, d.dec, d.n, Median(up), Median(up_linear));
    VkDescriptorSet sets[3];
    for (int v = 0; v < 3; ++v) {
      const int tex = v != 0;
      if (v == 2 && !linear_ok) continue;
      VkDescriptorSetAllocateInfo sa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1, &set_layout[tex]};
      VK(vkAllocateDescriptorSets(dev, &sa, &sets[v]));
      VkDescriptorBufferInfo bi[4] = {{quads.b, 0, VK_WHOLE_SIZE}, {sides.b, 0, VK_WHOLE_SIZE}, {out.b, 0, VK_WHOLE_SIZE}, {frame.b, 0, VK_WHOLE_SIZE}};
      VkDescriptorImageInfo ii{sampler, v == 2 ? linear.v : optimal.v, v == 2 ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
      VkWriteDescriptorSet w[4];
      for (uint32_t k = 0; k < 4; ++k) {
        w[k] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets[v], k, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[k], nullptr};
        if (k == 3 && tex) w[k].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, w[k].pImageInfo = &ii;
      }
      vkUpdateDescriptorSets(dev, 4, w, 0, nullptr);
    }
    bool linear_fresh = true;
    const char *names[4] = {"buffer", "optimal image + copy", "linear image", "empty submission"};
    for (int v = 0; v < 4; ++v) {
      if (v == 2 && !linear_ok) continue;
      std::vector<double> total, record, prep, pass1, pass2;
      std::vector<QuadOut> got(d.n);
      for (int it = 0; it < iterations + 3; ++it) {
        if (gap > 0) std::this_thread::sleep_for(std::chrono::microseconds(gap));
        const double t0 = Now();
        std::memcpy(quads.p, in.data(), in.size() * sizeof(QuadIn));
        vkResetEvent(dev, event);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        VK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdResetQueryPool(cmd, stamps, 0, 4);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, stamps, 0);
        auto barrier = [&](VkPipelineStageFlags src, VkAccessFlags sa, VkPipelineStageFlags dst, VkAccessFlags da, VkImage image, VkImageLayout from, VkImageLayout to) {
          VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, sa, da};
          VkImageMemoryBarrier i{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, sa, da, from, to, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
          vkCmdPipelineBarrier(cmd, src, dst, 0, image ? 0 : 1, &m, 0, nullptr, image ? 1 : 0, &i);
        };
        const VkPipelineStageFlagBits cs = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, tr = VK_PIPELINE_STAGE_TRANSFER_BIT;
        if (v == 1) {
          barrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0, tr, VK_ACCESS_TRANSFER_WRITE_BIT, optimal.i, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
          VkBufferImageCopy c{};
          c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
          c.imageExtent = {uint32_t(d.w), uint32_t(d.h), 1};
          vkCmdCopyBufferToImage(cmd, frame.b, optimal.i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
          barrier(tr, VK_ACCESS_TRANSFER_WRITE_BIT, cs, VK_ACCESS_SHADER_READ_BIT, optimal.i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        } else if (v == 2 && linear_fresh) {
          barrier(VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_WRITE_BIT, cs, VK_ACCESS_SHADER_READ_BIT, linear.i, VK_IMAGE_LAYOUT_PREINITIALIZED, VK_IMAGE_LAYOUT_GENERAL);
          linear_fresh = false;
        }
        vkCmdWriteTimestamp(cmd, v == 1 ? tr : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, stamps, 1);
        if (v < 3) {
          const int tex = v != 0;
          const int32_t push[5] = {d.w, d.h, d.dec, d.cells, 0};
          vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout[tex], 0, 1, &sets[v], 0, nullptr);
          vkCmdPushConstants(cmd, layout[tex], VK_SHADER_STAGE_COMPUTE_BIT, 0, 20, push);
          vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[tex][0]);
          vkCmdDispatch(cmd, uint32_t(d.n * 4), 1, 1);
          barrier(cs, VK_ACCESS_SHADER_WRITE_BIT, cs, VK_ACCESS_SHADER_READ_BIT, VK_NULL_HANDLE, {}, {});
          vkCmdWriteTimestamp(cmd, cs, stamps, 2);
          vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[tex][1]);
          vkCmdDispatch(cmd, uint32_t(d.n), 1, 1);
          vkCmdWriteTimestamp(cmd, cs, stamps, 3);
        }
        barrier(cs | tr, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT | tr, VK_ACCESS_HOST_READ_BIT, VK_NULL_HANDLE, {}, {});
        vkCmdSetEvent(cmd, event, tr);
        VK(vkEndCommandBuffer(cmd));
        const double t1 = Now();
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK(vkQueueSubmit(queue, 1, &si, fence));
        while (vkGetEventStatus(dev, event) != VK_EVENT_SET) {}
        VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, out.m, 0, VK_WHOLE_SIZE};
        vkInvalidateMappedMemoryRanges(dev, 1, &r);
        std::memcpy(got.data(), out.p, got.size() * sizeof(QuadOut));
        const double t2 = Now();
        VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        vkResetFences(dev, 1, &fence);
        if (it < 3) continue;
        total.push_back(t2 - t0);
        record.push_back(t1 - t0);
        if (v < 3) {
          uint64_t s[4];
          vkGetQueryPoolResults(dev, stamps, 0, 4, sizeof(s), s, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
          const double p = props.limits.timestampPeriod / 1000.0;
          prep.push_back((s[1] - s[0]) * p);
          pass1.push_back((s[2] - s[1]) * p);
          pass2.push_back((s[3] - s[2]) * p);
        }
      }
      std::printf("  %-21s total %7.1f us (record %.1f), gpu: copy %.1f, sides %.1f, clip %.1f", names[v], Median(total), Median(record), Median(prep), Median(pass1), Median(pass2));
      if (v < 3) {
        std::vector<double> move;
        int ok = 0, clipped = 0;
        for (size_t i = 0; i < d.n; ++i) {
          if (got[i].ok == 0) continue;
          ++ok;
          if (got[i].delta != 0) Grow(got[i].p, got[i].delta), ++clipped;
          double m = 0;
          for (int k = 0; k < 4; ++k) m = std::max(m, std::hypot(got[i].p[k][0] - d.quads[i * 17 + 8 + 2 * k], got[i].p[k][1] - d.quads[i * 17 + 9 + 2 * k]));
          move.push_back(m);
        }
        std::sort(move.begin(), move.end());
        if (!move.empty()) std::printf("; done %d (clipped %d), off by median %.4f p95 %.4f max %.3f px", ok, clipped, Median(move), move[move.size() * 95 / 100], move.back());
      }
      std::printf("\n");
    }
  }
}
