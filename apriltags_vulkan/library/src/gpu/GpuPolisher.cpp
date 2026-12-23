#include "vkapriltag/gpu/GpuPolisher.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>

#include "vkapriltag/common/Errors.h"
#include "vkapriltag/common/Options.h"
#include "vkapriltag/common/WorkerPool.h"
#include "vkapriltag/vk/EmbeddedShaders.h"

namespace apriltag_vulkan {

namespace {

constexpr VkBufferUsageFlags kStorage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

vk::ShaderSource PolishShader() {
  if (const vk::EmbeddedShader *embedded = vk::FindEmbeddedShader("polish")) {
    return vk::ShaderSource(embedded->code, embedded->bytes, "polish");
  }
  return vk::ShaderSource(std::string(SHADER_DIR) + "/polish.comp.spv");
}

// The shader holds the sums of eight subgroups; larger workgroups finish a tag sooner.
vk::WorkgroupSize PolishWorkgroup(const vk::DeviceCaps &caps) {
  return {caps.subgroup_size >= 16 && caps.max_workgroup_invocations >= 128 ? 128u : 64u, 1, 1};
}

}  // namespace

std::shared_ptr<GpuPolisher> GpuPolisher::Create(const vk::Context &ctx, const vk::Lane &lane) {
  const Options env = Options::FromEnvironment();
  if (!env.Bool("APRILTAG_VK_GPU_POLISH", false)) return nullptr;
  const vk::DeviceCaps &caps = ctx.caps();
  if (!caps.unified_memory || !caps.has_subgroup_arithmetic || !caps.has_subgroup_ballot || !caps.has_subgroup_shuffle || caps.subgroup_size < 16) return nullptr;
  std::shared_ptr<GpuPolisher> polisher(new GpuPolisher(ctx, lane));
  const auto usable = [](const vk::Buffer &b) { return b.host_visible() && b.coherent(); };
  const bool ok = polisher->lane_ != nullptr && usable(polisher->tasks_) && usable(polisher->order_) && usable(polisher->pixels_) &&
                  usable(polisher->results_);
  return ok ? polisher : nullptr;
}

GpuPolisher::GpuPolisher(const vk::Context &ctx, const vk::Lane &lane)
    : lane_(ctx.CreateSiblingLane(lane)),
      tasks_(ctx, kMaxTags * sizeof(PolishTask::Gpu), kStorage, vk::MemoryKind::DeviceLocalMapped),
      order_(ctx, kMaxTags * sizeof(uint32_t), kStorage, vk::MemoryKind::DeviceLocalMapped),
      pixels_(ctx, kMaxPixels, kStorage, vk::MemoryKind::DeviceLocalMapped),
      points_(ctx, kMaxPoints * 16, kStorage, vk::MemoryKind::DeviceLocal),
      rows_(ctx, kMaxPoints * 32, kStorage, vk::MemoryKind::DeviceLocal),
      results_(ctx, kMaxTags * sizeof(PolishFit), kStorage, vk::MemoryKind::DeviceLocalMapped),
      pipeline_(ctx, PolishShader(), {tasks_.get(), order_.get(), pixels_.get(), points_.get(), rows_.get(), results_.get()},
                sizeof(uint32_t), PolishWorkgroup(ctx.caps())),
      slots_(kMaxTags) {
  const Options env = Options::FromEnvironment();
  min_tags_ = static_cast<size_t>(std::max(0, env.Int("APRILTAG_VK_GPU_POLISH_TAGS", 16)));
  batch_option_ = static_cast<uint32_t>(std::max(0, env.Int("APRILTAG_VK_GPU_POLISH_BATCH", 0)));
  quota_option_ = static_cast<uint32_t>(std::max(0, env.Int("APRILTAG_VK_GPU_POLISH_QUOTA", 0)));
  for (auto &flag : flags_) flag = std::make_unique<vk::CompletionFlag>(ctx);
}

GpuPolisher::~GpuPolisher() {
  if (lane_ != nullptr) lane_->WaitIdle();
}

bool GpuPolisher::Begin() {
  if (last_tags_ < min_tags_) return false;
  lane_->WaitIdle();
  next_slot_ = next_pixel_ = next_point_ = 0;
  ready_ = sent_ = settled_ = batches_ = 0;
  taken_ = 0;
  quota_ = quota_option_ != 0 ? quota_option_ : static_cast<uint32_t>(share_ * static_cast<float>(last_tags_) + 0.5f);
  // Two batches, so that the GPU starts early; every further one wakes the driver's threads.
  batch_ = batch_option_ != 0 ? batch_option_ : std::max(24u, (quota_ + 1) / 2);
  return true;
}

bool GpuPolisher::Add(const Image *im, Detection *det) {
  if (taken_.load(std::memory_order_relaxed) >= quota_ || taken_.fetch_add(1, std::memory_order_relaxed) >= quota_) return false;
  uint32_t slot = 0;
  const bool filled = Fill(im, det, &slot);
  std::lock_guard<std::mutex> lock(mutex_);
  if (filled) static_cast<uint32_t *>(order_.mapped())[ready_++] = slot;
  ++settled_;
  const uint32_t waiting = ready_ - sent_;
  if (waiting > 0 && batches_ < kMaxBatches && (settled_ == quota_ || (waiting >= batch_ && batches_ + 1 < kMaxBatches))) Submit(ready_);
  return filled;
}

bool GpuPolisher::Fill(const Image *im, Detection *det, uint32_t *slot) {
  PolishTask task;
  if (!PreparePolish(im, det, &task)) return false;
  PolishTask::Gpu &g = task.gpu;
  g.stride = static_cast<uint32_t>(g.columns + 3) & ~3u;
  const uint32_t bytes = g.stride * static_cast<uint32_t>(g.rows);
  // Per kind of point; most tags use about a ninth of their box in all. Multiples of 16 keep a tag's rows together.
  g.capacity = static_cast<uint32_t>(g.columns) * static_cast<uint32_t>(g.rows) / static_cast<uint32_t>(g.thin) / 10 / 16 * 16 + 128;
  *slot = next_slot_.fetch_add(1);
  if (*slot >= kMaxTags) return false;
  g.pixels = next_pixel_.fetch_add(bytes);
  if (g.pixels + bytes > kMaxPixels) return false;
  g.points = next_point_.fetch_add(3 * g.capacity);
  if (g.points + 3 * g.capacity > kMaxPoints) return false;
  uint8_t *to = static_cast<uint8_t *>(pixels_.mapped()) + g.pixels;
  for (int y = 0; y < g.rows; ++y) {
    std::memcpy(to + static_cast<size_t>(y) * g.stride, im->data + static_cast<size_t>(g.y0 + y) * im->stride + g.x0, static_cast<size_t>(g.columns));
  }
  std::memcpy(static_cast<uint8_t *>(tasks_.mapped()) + *slot * sizeof(g), &g, sizeof(g));
  // Stays 0 if the GPU does not run the fit.
  std::memset(static_cast<PolishFit *>(results_.mapped()) + *slot, 0, sizeof(PolishFit));
  slots_[*slot].task = task;
  slots_[*slot].det = det;
  return true;
}

void GpuPolisher::Submit(uint32_t end) {
  vk::CompletionFlag &flag = *flags_[batches_];
  VkCommandBuffer cmd = lane_->BeginCommands();
  flag.Arm();
  pipeline_.DispatchRaw(cmd, end - sent_, 1, 1, &sent_);
  flag.RecordSet(cmd);
  lane_->Submit(cmd);
  batch_end_[batches_++] = end;
  sent_ = end;
}

void GpuPolisher::End(const Image *im, WorkerPool *pool) {
  if (ready_ > sent_) Submit(ready_);
  const auto *order = static_cast<const uint32_t *>(order_.mapped());
  const auto *fits = static_cast<const PolishFit *>(results_.mapped());
  uint32_t begin = 0;
  const auto t0 = std::chrono::steady_clock::now();
  auto last_done = t0;
  for (uint32_t b = 0; b < batches_; ++b) {
    if (!flags_[b]->Wait(std::chrono::milliseconds(5))) lane_->WaitIdle();
    last_done = std::chrono::steady_clock::now();
    pool->ParallelFor(batch_end_[b] - begin, [&](size_t i, unsigned) {
      const uint32_t index = order[begin + i];
      const Slot &slot = slots_[index];
      const PolishFit fit = fits[index];
      if (FinishPolish(slot.task, fit, slot.det) == PolishOutcome::kUnsuited) PolishDetection(im, slot.det);
    });
    begin = batch_end_[b];
  }
  if (batches_ == 0) return;
  // The GPU should finish shortly after the CPU: too early and it could have done more, late and the CPU waited.
  const double waited_ms = std::chrono::duration<double, std::milli>(last_done - t0).count();
  if (waited_ms < 0.1) share_ = std::min(1.0f, share_ + 0.04f);
  else if (waited_ms > 0.4) share_ = std::max(0.1f, share_ - 0.04f);
}

}  // namespace apriltag_vulkan
