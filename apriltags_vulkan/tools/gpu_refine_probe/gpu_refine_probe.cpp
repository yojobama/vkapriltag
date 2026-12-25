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
// Ends the program with a message if a Vulkan call does not return VK_SUCCESS.
// x: the call.
#define VK(x) do { const VkResult r_ = (x); if (r_ != VK_SUCCESS) { std::fprintf(stderr, "%s: %d\n", #x, r_); std::exit(1); } } while (0)

// Returns the steady clock's time in microseconds.
double Now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Returns the middle element of the sorted values (the upper one of two), or 0 if there are none.
// v: the values, in any order.
double Median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[v.size() / 2]; }

struct QuadIn { float p[4][2], Reversed, Pad; };
struct QuadOut { float p[4][2], Delta, ok, Shrink, Pad; };
struct Dump { int32_t w, h, Dec, Cells; std::vector<uint8_t> Grey; std::vector<double> Quads; size_t n; };

// Returns the contents of a dump file, in the layout described at the top of the file.
// pPath: the file to read.
Dump Load(const char *pPath) {
  std::ifstream f(pPath, std::ios::binary);
  Dump d{};
  f.read(reinterpret_cast<char *>(&d), 16);
  d.Grey.resize(size_t(d.w) * d.h);
  f.read(reinterpret_cast<char *>(d.Grey.data()), d.Grey.size());
  std::vector<char> Rest((std::istreambuf_iterator<char>(f)), {});
  d.Quads.resize(Rest.size() / 8);
  std::memcpy(d.Quads.data(), Rest.data(), d.Quads.size() * 8);
  d.n = d.Quads.size() / 17;
  return d;
}

VkPhysicalDevice g_Phys;
VkDevice g_Dev;
VkPhysicalDeviceMemoryProperties g_Mem;

struct Buf { VkBuffer b; VkDeviceMemory m; void *p; VkDeviceSize n; };

// Allocates memory of the first type that the resource allows and that has the wanted properties; ends the program if
// there is none.
// r: the resource's memory requirements.
// Want: the property flags needed.
VkDeviceMemory Alloc(VkMemoryRequirements r, VkMemoryPropertyFlags Want) {
  for (uint32_t t = 0; t < g_Mem.memoryTypeCount; ++t) {
    if ((r.memoryTypeBits >> t & 1) == 0 || (g_Mem.memoryTypes[t].propertyFlags & Want) != Want) continue;
    VkMemoryAllocateInfo a{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, r.size, t};
    VkDeviceMemory m;
    VK(vkAllocateMemory(g_Dev, &a, nullptr, &m));
    return m;
  }
  std::fprintf(stderr, "no memory type\n");
  std::exit(1);
}

// Returns a new host-visible, mapped buffer usable as a storage buffer and transfer source.
// n: the size in bytes.
// Want: further memory property flags.
Buf MakeBuf(VkDeviceSize n, VkMemoryPropertyFlags Want) {
  Buf b{};
  b.n = n;
  VkBufferCreateInfo c{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  c.size = n;
  c.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  VK(vkCreateBuffer(g_Dev, &c, nullptr, &b.b));
  VkMemoryRequirements r;
  vkGetBufferMemoryRequirements(g_Dev, b.b, &r);
  b.m = Alloc(r, Want | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
  VK(vkBindBufferMemory(g_Dev, b.b, b.m, 0));
  VK(vkMapMemory(g_Dev, b.m, 0, VK_WHOLE_SIZE, 0, &b.p));
  return b;
}

struct Img { VkImage i; VkImageView v; void *p; VkDeviceSize Pitch; };

// Returns a new R8 sampled image with its view. A linear one is host-visible and mapped (p, Pitch); an optimal one
// can be copied into and is not mapped.
// w: the width in pixels.
// h: the height in pixels.
// Linear: whether to use linear tiling.
Img MakeImg(int w, int h, bool Linear) {
  Img g{};
  VkImageCreateInfo c{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  c.imageType = VK_IMAGE_TYPE_2D;
  c.format = VK_FORMAT_R8_UNORM;
  c.extent = {uint32_t(w), uint32_t(h), 1};
  c.mipLevels = c.arrayLayers = 1;
  c.samples = VK_SAMPLE_COUNT_1_BIT;
  c.tiling = Linear ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL;
  c.usage = VK_IMAGE_USAGE_SAMPLED_BIT | (Linear ? 0 : VK_IMAGE_USAGE_TRANSFER_DST_BIT);
  c.initialLayout = Linear ? VK_IMAGE_LAYOUT_PREINITIALIZED : VK_IMAGE_LAYOUT_UNDEFINED;
  VK(vkCreateImage(g_Dev, &c, nullptr, &g.i));
  VkMemoryRequirements r;
  vkGetImageMemoryRequirements(g_Dev, g.i, &r);
  VkDeviceMemory m = Alloc(r, Linear ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT : 0);
  VK(vkBindImageMemory(g_Dev, g.i, m, 0));
  if (Linear) {
    VkImageSubresource s{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
    VkSubresourceLayout l;
    vkGetImageSubresourceLayout(g_Dev, g.i, &s, &l);
    char *pBase;
    VK(vkMapMemory(g_Dev, m, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void **>(&pBase)));
    g.p = pBase + l.offset;
    g.Pitch = l.rowPitch;
  }
  VkImageViewCreateInfo v{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  v.image = g.i;
  v.viewType = VK_IMAGE_VIEW_TYPE_2D;
  v.format = c.format;
  v.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  VK(vkCreateImageView(g_Dev, &v, nullptr, &g.v));
  return g;
}

// Moves each side of a quad outwards, as GrowQuad in RefineEdges.cpp does. Stops early if two adjacent sides are
// parallel.
// q: the four corners in pixels, changed in place.
// d: the distance in pixels.
void Grow(float q[4][2], double d) {
  double cx = 0, cy = 0, px[4], py[4], dx[4], dy[4];
  for (int k = 0; k < 4; ++k) cx += 0.25 * q[k][0], cy += 0.25 * q[k][1];
  for (int k = 0; k < 4; ++k) {
    const double ax = q[k][0], ay = q[k][1], ex = q[(k + 1) & 3][0] - ax, ey = q[(k + 1) & 3][1] - ay, Len = std::hypot(ex, ey);
    double nx = ey / Len, ny = -ex / Len;
    if ((ax - cx) * nx + (ay - cy) * ny < 0) nx = -nx, ny = -ny;
    px[k] = ax + nx * d; py[k] = ay + ny * d; dx[k] = ex / Len; dy[k] = ey / Len;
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

// Times the refinement passes for each image source and each dump, and prints the results.
// Argc: the number of command line arguments.
// pArgv: SPV_DIR, iterations, gap_us and the dump files, as described at the top of the file.
int main(int Argc, char **pArgv) {
  const std::string Dir = pArgv[1];
  const int Iterations = std::atoi(pArgv[2]), Gap = std::atoi(pArgv[3]);
  VkApplicationInfo App{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  App.apiVersion = VK_API_VERSION_1_2;
  VkInstanceCreateInfo ic{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ic.pApplicationInfo = &App;
  VkInstance Inst;
  VK(vkCreateInstance(&ic, nullptr, &Inst));
  uint32_t One = 1;
  vkEnumeratePhysicalDevices(Inst, &One, &g_Phys);
  vkGetPhysicalDeviceMemoryProperties(g_Phys, &g_Mem);
  VkPhysicalDeviceProperties Props;
  vkGetPhysicalDeviceProperties(g_Phys, &Props);
  VkFormatProperties fp;
  vkGetPhysicalDeviceFormatProperties(g_Phys, VK_FORMAT_R8_UNORM, &fp);
  const bool LinearOk = (fp.linearTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;
  std::printf("R8 linear tiling filterable: %d, sub-texel bits %u\n", LinearOk, Props.limits.subTexelPrecisionBits);
  float pr = 1;
  VkDeviceQueueCreateInfo qc{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, 0, 1, &pr};
  VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  f12.storageBuffer8BitAccess = VK_TRUE;
  f12.shaderInt8 = VK_TRUE;
  VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f12};
  dc.queueCreateInfoCount = 1;
  dc.pQueueCreateInfos = &qc;
  VK(vkCreateDevice(g_Phys, &dc, nullptr, &g_Dev));
  VkQueue Queue;
  vkGetDeviceQueue(g_Dev, 0, 0, &Queue);
  VkCommandPoolCreateInfo pc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, 0};
  VkCommandPool Pool;
  VK(vkCreateCommandPool(g_Dev, &pc, nullptr, &Pool));
  VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, Pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer Cmd;
  VK(vkAllocateCommandBuffers(g_Dev, &ca, &Cmd));
  VkEventCreateInfo ec{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
  VkEvent Event;
  VK(vkCreateEvent(g_Dev, &ec, nullptr, &Event));
  VkFenceCreateInfo fc{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VkFence Fence;
  VK(vkCreateFence(g_Dev, &fc, nullptr, &Fence));
  VkQueryPoolCreateInfo qp{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qp.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qp.queryCount = 4;
  VkQueryPool Stamps;
  VK(vkCreateQueryPool(g_Dev, &qp, nullptr, &Stamps));
  VkSamplerCreateInfo sc{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  sc.magFilter = sc.minFilter = VK_FILTER_LINEAR;
  sc.addressModeU = sc.addressModeV = sc.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sc.unnormalizedCoordinates = VK_TRUE;
  VkSampler Sampler;
  VK(vkCreateSampler(g_Dev, &sc, nullptr, &Sampler));

  // Pipelines: [texture][pass].
  VkDescriptorSetLayout pSetLayout[2];
  VkPipelineLayout pLayout[2];
  VkPipeline pPipe[2][2];
  VkDescriptorPoolSize Sizes[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 400}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 100}};
  VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 100, 2, Sizes};
  VkDescriptorPool Dpool;
  VK(vkCreateDescriptorPool(g_Dev, &dp, nullptr, &Dpool));
  for (int Tex = 0; Tex < 2; ++Tex) {
    VkDescriptorSetLayoutBinding b[4];
    for (uint32_t k = 0; k < 4; ++k) {
      b[k] = {k, k == 3 && Tex ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo lc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 4, b};
    VK(vkCreateDescriptorSetLayout(g_Dev, &lc, nullptr, &pSetLayout[Tex]));
    VkPushConstantRange Push{VK_SHADER_STAGE_COMPUTE_BIT, 0, 20};
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &pSetLayout[Tex], 1, &Push};
    VK(vkCreatePipelineLayout(g_Dev, &pl, nullptr, &pLayout[Tex]));
    for (int Pass = 0; Pass < 2; ++Pass) {
      std::ifstream f(Dir + (Pass ? "/clip" : "/pixel") + (Tex ? "_tex.spv" : "_buf.spv"), std::ios::binary);
      std::vector<char> Code((std::istreambuf_iterator<char>(f)), {});
      VkShaderModuleCreateInfo mc{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, Code.size(), reinterpret_cast<uint32_t *>(Code.data())};
      VkShaderModule Mod;
      VK(vkCreateShaderModule(g_Dev, &mc, nullptr, &Mod));
      VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
      cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, Mod, "main", nullptr};
      cp.layout = pLayout[Tex];
      VK(vkCreateComputePipelines(g_Dev, VK_NULL_HANDLE, 1, &cp, nullptr, &pPipe[Tex][Pass]));
    }
  }

  const VkMemoryPropertyFlags Coherent = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  for (int a = 4; a < Argc; ++a) {
    const Dump d = Load(pArgv[a]);
    if (d.n == 0) continue;
    std::vector<QuadIn> in(d.n);
    for (size_t i = 0; i < d.n; ++i) {
      for (int k = 0; k < 8; ++k) in[i].p[k / 2][k % 2] = float(d.Quads[i * 17 + k]);
      in[i].Reversed = float(d.Quads[i * 17 + 16]);
    }
    Buf Quads = MakeBuf(d.n * sizeof(QuadIn), Coherent), Sides = MakeBuf(d.n * 4 * 32, Coherent);
    Buf Out = MakeBuf(d.n * sizeof(QuadOut), VK_MEMORY_PROPERTY_HOST_CACHED_BIT), Frame = MakeBuf(d.Grey.size(), Coherent);
    Img Optimal = MakeImg(d.w, d.h, false), Linear = LinearOk ? MakeImg(d.w, d.h, true) : Img{};
    std::vector<double> up;
    for (int k = 0; k < 15; ++k) {
      const double t = Now();
      std::memcpy(Frame.p, d.Grey.data(), d.Grey.size());
      up.push_back(Now() - t);
    }
    std::vector<double> UpLinear;
    if (LinearOk) {
      for (int k = 0; k < 15; ++k) {
        const double t = Now();
        for (int y = 0; y < d.h; ++y) std::memcpy(static_cast<char *>(Linear.p) + y * Linear.Pitch, d.Grey.data() + size_t(y) * d.w, d.w);
        UpLinear.push_back(Now() - t);
      }
    }
    std::printf("\n%s: %dx%d d%d, %zu quads; upload buffer %.0f us, linear image %.0f us\n", pArgv[a], d.w, d.h, d.Dec, d.n, Median(up), Median(UpLinear));
    VkDescriptorSet pSets[3];
    for (int v = 0; v < 3; ++v) {
      const int Tex = v != 0;
      if (v == 2 && !LinearOk) continue;
      VkDescriptorSetAllocateInfo sa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, Dpool, 1, &pSetLayout[Tex]};
      VK(vkAllocateDescriptorSets(g_Dev, &sa, &pSets[v]));
      VkDescriptorBufferInfo bi[4] = {{Quads.b, 0, VK_WHOLE_SIZE}, {Sides.b, 0, VK_WHOLE_SIZE}, {Out.b, 0, VK_WHOLE_SIZE}, {Frame.b, 0, VK_WHOLE_SIZE}};
      VkDescriptorImageInfo ii{Sampler, v == 2 ? Linear.v : Optimal.v, v == 2 ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
      VkWriteDescriptorSet w[4];
      for (uint32_t k = 0; k < 4; ++k) {
        w[k] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pSets[v], k, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[k], nullptr};
        if (k == 3 && Tex) w[k].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, w[k].pImageInfo = &ii;
      }
      vkUpdateDescriptorSets(g_Dev, 4, w, 0, nullptr);
    }
    bool LinearFresh = true;
    const char *pNames[4] = {"buffer", "optimal image + copy", "linear image", "empty submission"};
    for (int v = 0; v < 4; ++v) {
      if (v == 2 && !LinearOk) continue;
      std::vector<double> Total, Record, Prep, Pass1, Pass2;
      std::vector<QuadOut> Got(d.n);
      for (int it = 0; it < Iterations + 3; ++it) {
        if (Gap > 0) std::this_thread::sleep_for(std::chrono::microseconds(Gap));
        const double t0 = Now();
        std::memcpy(Quads.p, in.data(), in.size() * sizeof(QuadIn));
        vkResetEvent(g_Dev, Event);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        VK(vkBeginCommandBuffer(Cmd, &bi));
        vkCmdResetQueryPool(Cmd, Stamps, 0, 4);
        vkCmdWriteTimestamp(Cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, Stamps, 0);
        auto Barrier = [&](VkPipelineStageFlags Src, VkAccessFlags sa, VkPipelineStageFlags Dst, VkAccessFlags da, VkImage Image, VkImageLayout From, VkImageLayout to) {
          VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, sa, da};
          VkImageMemoryBarrier i{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, sa, da, From, to, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, Image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
          vkCmdPipelineBarrier(Cmd, Src, Dst, 0, Image ? 0 : 1, &m, 0, nullptr, Image ? 1 : 0, &i);
        };
        const VkPipelineStageFlagBits cs = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, tr = VK_PIPELINE_STAGE_TRANSFER_BIT;
        if (v == 1) {
          Barrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0, tr, VK_ACCESS_TRANSFER_WRITE_BIT, Optimal.i, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
          VkBufferImageCopy c{};
          c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
          c.imageExtent = {uint32_t(d.w), uint32_t(d.h), 1};
          vkCmdCopyBufferToImage(Cmd, Frame.b, Optimal.i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
          Barrier(tr, VK_ACCESS_TRANSFER_WRITE_BIT, cs, VK_ACCESS_SHADER_READ_BIT, Optimal.i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        } else if (v == 2 && LinearFresh) {
          Barrier(VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_WRITE_BIT, cs, VK_ACCESS_SHADER_READ_BIT, Linear.i, VK_IMAGE_LAYOUT_PREINITIALIZED, VK_IMAGE_LAYOUT_GENERAL);
          LinearFresh = false;
        }
        vkCmdWriteTimestamp(Cmd, v == 1 ? tr : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, Stamps, 1);
        if (v < 3) {
          const int Tex = v != 0;
          const int32_t Push[5] = {d.w, d.h, d.Dec, d.Cells, 0};
          vkCmdBindDescriptorSets(Cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pLayout[Tex], 0, 1, &pSets[v], 0, nullptr);
          vkCmdPushConstants(Cmd, pLayout[Tex], VK_SHADER_STAGE_COMPUTE_BIT, 0, 20, Push);
          vkCmdBindPipeline(Cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pPipe[Tex][0]);
          vkCmdDispatch(Cmd, uint32_t(d.n * 4), 1, 1);
          Barrier(cs, VK_ACCESS_SHADER_WRITE_BIT, cs, VK_ACCESS_SHADER_READ_BIT, VK_NULL_HANDLE, {}, {});
          vkCmdWriteTimestamp(Cmd, cs, Stamps, 2);
          vkCmdBindPipeline(Cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pPipe[Tex][1]);
          vkCmdDispatch(Cmd, uint32_t(d.n), 1, 1);
          vkCmdWriteTimestamp(Cmd, cs, Stamps, 3);
        }
        Barrier(cs | tr, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT | tr, VK_ACCESS_HOST_READ_BIT, VK_NULL_HANDLE, {}, {});
        vkCmdSetEvent(Cmd, Event, tr);
        VK(vkEndCommandBuffer(Cmd));
        const double t1 = Now();
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &Cmd;
        VK(vkQueueSubmit(Queue, 1, &si, Fence));
        while (vkGetEventStatus(g_Dev, Event) != VK_EVENT_SET) {}
        VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, Out.m, 0, VK_WHOLE_SIZE};
        vkInvalidateMappedMemoryRanges(g_Dev, 1, &r);
        std::memcpy(Got.data(), Out.p, Got.size() * sizeof(QuadOut));
        const double t2 = Now();
        VK(vkWaitForFences(g_Dev, 1, &Fence, VK_TRUE, UINT64_MAX));
        vkResetFences(g_Dev, 1, &Fence);
        if (it < 3) continue;
        Total.push_back(t2 - t0);
        Record.push_back(t1 - t0);
        if (v < 3) {
          uint64_t s[4];
          vkGetQueryPoolResults(g_Dev, Stamps, 0, 4, sizeof(s), s, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
          const double p = Props.limits.timestampPeriod / 1000.0;
          Prep.push_back((s[1] - s[0]) * p);
          Pass1.push_back((s[2] - s[1]) * p);
          Pass2.push_back((s[3] - s[2]) * p);
        }
      }
      std::printf("  %-21s total %7.1f us (record %.1f), gpu: copy %.1f, sides %.1f, clip %.1f", pNames[v], Median(Total), Median(Record), Median(Prep), Median(Pass1), Median(Pass2));
      if (v < 3) {
        std::vector<double> Move;
        int ok = 0, Clipped = 0;
        for (size_t i = 0; i < d.n; ++i) {
          if (Got[i].ok == 0) continue;
          ++ok;
          if (Got[i].Delta != 0) Grow(Got[i].p, Got[i].Delta), ++Clipped;
          double m = 0;
          for (int k = 0; k < 4; ++k) m = std::max(m, std::hypot(Got[i].p[k][0] - d.Quads[i * 17 + 8 + 2 * k], Got[i].p[k][1] - d.Quads[i * 17 + 9 + 2 * k]));
          Move.push_back(m);
        }
        std::sort(Move.begin(), Move.end());
        if (!Move.empty()) std::printf("; done %d (clipped %d), off by median %.4f p95 %.4f max %.3f px", ok, Clipped, Median(Move), Move[Move.size() * 95 / 100], Move.back());
      }
      std::printf("\n");
    }
  }
}
