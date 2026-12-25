#include "vkapriltag/Detector.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <iterator>
#include <utility>

#include "vkapriltag/FramePipeline.h"
#include "vkapriltag/PoseEstimator.h"
#include "vkapriltag/TagDecoder.h"
#include "vkapriltag/TrackingDetector.h"
#include "vkapriltag/common/Errors.h"
#include "vkapriltag/gpu/GpuDetector.h"
#include "vkapriltag/gpu/GpuPolisher.h"
#include "vkapriltag/gpu/GpuRefiner.h"
#include "vkapriltag/gpu/MultiLevelDetector.h"
#include "vkapriltag/gpu/QuadDecode.h"
#include "vkapriltag/vk/Context.h"

namespace apriltag_vulkan {

namespace {

using Clock = std::chrono::steady_clock;

double Ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

// Reports every internal failure as an Error.
template <typename F>
auto Guard(F &&f) -> decltype(f()) {
  try {
    return f();
  } catch (const Error &) {
    throw;
  } catch (const std::invalid_argument &e) {
    throw Error(ErrorCode::kInvalidArgument, e.what());
  } catch (const DeviceError &e) {
    throw Error(ErrorCode::kDevice, e.what());
  } catch (const UnsupportedError &e) {
    throw Error(ErrorCode::kUnsupported, e.what());
  } catch (const std::exception &e) {
    throw Error(ErrorCode::kRuntime, e.what());
  }
}

[[noreturn]] void Fail(ErrorCode code, const std::string &message) { throw Error(code, message); }

}  // namespace

struct Device::Impl {
  std::unique_ptr<vk::Context> context;
};

Device::Device() : impl_(std::make_unique<Impl>()) {}
Device::~Device() = default;

std::shared_ptr<Device> Device::Create(const DeviceOptions &options) {
  return Guard([&] {
    vk::ContextOptions co;
    co.device_index = options.device_index;
    co.allow_cpu_device = options.allow_cpu_device;
    co.expected_streams = std::max(1u, options.expected_streams);
    co.verbose = options.verbose;
    std::shared_ptr<Device> device(new Device());
    device->impl_->context = std::make_unique<vk::Context>(co);
    return device;
  });
}

std::string Device::Describe() const { return impl_->context->DescribeDevice(); }

struct Detector::Impl {
  DetectorOptions options;
  std::shared_ptr<Device> device;
  std::vector<const Family *> families;
  DetectorConfig config;
  std::shared_ptr<WorkerPool> pool;
  // Greyscale copies of frames; declared before the stages, whose destructors may still read them.
  std::vector<std::vector<uint8_t>> copies;
  const uint8_t *last_copy = nullptr;
  std::vector<const uint8_t *> yuyv_frames;  // keys of the imported YUYV frames
  std::unique_ptr<vk::Lane> lane, lane_second;
  std::unique_ptr<GpuDetector> gpu, gpu_second;
  std::unique_ptr<QuadDecode> quad;
  std::unique_ptr<TagDecoder> decoder;
  std::unique_ptr<FramePipeline> pipeline;
  std::unique_ptr<TrackingDetector> tracker;
  std::unique_ptr<MultiLevelDetector> multi;
  std::unique_ptr<PoseEstimator> pose;
  Result result;

  explicit Impl(const DetectorOptions &o, std::shared_ptr<Device> d) : options(o), device(std::move(d)) {
    if (options.width == 0 || options.height == 0) Fail(ErrorCode::kInvalidArgument, "width and height must be set");
    if (options.decimation == 0) Fail(ErrorCode::kInvalidArgument, "decimation must be at least 1");
    if (options.families.empty() || options.families.size() > 8) {
      Fail(ErrorCode::kInvalidArgument, "between 1 and 8 families are needed");
    }
    if (!std::isfinite(options.probe_margin) || options.probe_margin < 0.0f) {
      Fail(ErrorCode::kInvalidArgument, "probe_margin must be finite and not negative");
    }
    if (!std::isfinite(options.tag_size) || options.tag_size < 0.0) {
      Fail(ErrorCode::kInvalidArgument, "tag_size must be finite and not negative");
    }
    if (options.min_white_black_diff > 255) Fail(ErrorCode::kInvalidArgument, "min_white_black_diff must be at most 255");
    if (options.mode == Mode::kPipelined && options.pipeline_depth != 1 && options.pipeline_depth != 2) {
      Fail(ErrorCode::kInvalidArgument, "pipeline_depth must be 1 or 2");
    }
    if (!options.levels.empty() && options.mode != Mode::kSync) {
      Fail(ErrorCode::kUnsupported, "levels need mode kSync");
    }
    for (const std::string &name : options.families) {
      const Family *f = Family::ByName(name);
      if (f == nullptr) Fail(ErrorCode::kInvalidArgument, "unknown tag family " + name);
      families.push_back(f);
    }
    for (const Family *f : families) {
      if (f->width_at_border != families[0]->width_at_border || f->reversed_border != families[0]->reversed_border) {
        Fail(ErrorCode::kUnsupported, "families in one detector must share their border width and polarity");
      }
    }
    const bool shared_device = device != nullptr;
    if (!device) device = Device::Create();
    vk::Context &ctx = device->impl().context ? *device->impl().context : throw Error(ErrorCode::kDevice, "no device");

    config.width = options.width;
    config.height = options.height;
    config.decimation = options.decimation;
    config.tag_width = static_cast<uint32_t>(families[0]->width_at_border);
    config.reversed_border = families[0]->reversed_border;
    config.normal_border = !families[0]->reversed_border;
    config.small_tag_rescue = options.small_tag_rescue;
    config.hull_quad = options.hull_quad;
    config.min_white_black_diff = options.min_white_black_diff;
    config.min_cluster_pixels = options.min_cluster_pixels;
    config.min_tag_pixels = options.min_tag_pixels;
    config.probe_margin = options.probe_margin;
    config.cpu_threads = options.cpu_threads;
    config.cpu_big_cores = options.pin_to_big_cores;
    config.gpu_refine = options.gpu_refine;
    config.gpu_polish = options.gpu_polish;
    config.cpu_threshold = options.cpu_threshold;
    if (options.poll_for_completion != Toggle::kAuto) config.poll_for_completion = options.poll_for_completion == Toggle::kOn;

    TagDecoderConfig decoder_config;
    decoder_config.families = families;
    decoder_config.refine_edges = options.refine_edges;

    vk::Lane *lane_ptr = &ctx.default_lane();
    if (shared_device || options.stream > 0) {
      // Detectors on a shared device never share a lane; streams beyond the queue count wrap onto the queues.
      lane = ctx.CreateLane(ctx.StreamSlot(options.stream));
      lane_ptr = lane.get();
    }

    pool = MakeWorkerPool(config);
    uint32_t decimation = options.decimation;
    if (!options.levels.empty()) {
      std::vector<LevelSpec> specs;
      decimation = 1;
      for (const Level &l : options.levels) {
        LevelSpec spec;
        spec.decimation = l.decimation;
        spec.box = l.box;
        spec.min_tag_pixels = l.min_tag_pixels != 0 ? l.min_tag_pixels : options.min_tag_pixels;
        spec.max_tag_pixels = l.max_tag_pixels;
        specs.push_back(spec);
        decimation = std::max(decimation, l.decimation);
      }
      multi = std::make_unique<MultiLevelDetector>(ctx, config, specs, lane_ptr);
    }

    if (options.mode == Mode::kTracking) {
      TrackingConfig tracking;
      tracking.enabled = true;
      tracking.async = options.tracking_async;
      tracker = std::make_unique<TrackingDetector>(ctx, decoder_config, config, tracking, lane_ptr);
      if (options.polish) tracker->SetPolish(true);
    } else {
      decoder = std::make_unique<TagDecoder>(decoder_config, decimation, options.cpu_threads, options.probe_margin,
                                             config.PoolOptions(), false, options.small_tag_rescue, pool);
      if (options.polish) decoder->SetPolish(true);
      if (!multi) {
        gpu = std::make_unique<GpuDetector>(ctx, *lane_ptr, config);
        quad = std::make_unique<QuadDecode>(config, pool);
        // A pipeline runs its stages at once, so there the pool is not free while a frame is decimated.
        if (options.mode != Mode::kPipelined) gpu->SetDecimationPool(pool);
        if (options.mode == Mode::kSync) {
          auto refiner = GpuRefiner::Create(ctx, *lane_ptr, config);
          gpu->SetRefiner(refiner);
          decoder->SetGpuRefiner(refiner);
          if (decoder->polish()) decoder->SetGpuPolisher(GpuPolisher::Create(ctx, *lane_ptr, config));
        }
        if (options.mode == Mode::kPipelined) {
          if (options.pipeline_depth == 2) {
            // A lane is used by one thread at a time, so the second detector gets its own lane on the same queue.
            lane_second = ctx.CreateSiblingLane(*lane_ptr);
            if (!lane_second) Fail(ErrorCode::kUnsupported, "pipeline_depth 2 needs a second lane");
            gpu_second = std::make_unique<GpuDetector>(ctx, *lane_second, config);
            pipeline = std::make_unique<FramePipeline>(*gpu, *gpu_second, *quad, *decoder);
          } else {
            pipeline = std::make_unique<FramePipeline>(*gpu, *quad, *decoder);
          }
        }
      }
    }
    if (options.tag_size > 0.0) {
      pose = std::make_unique<PoseEstimator>(options.intrinsics, options.tag_size, options.cpu_threads,
                                             PoseEstimator::kDefaultConvergenceTol, pool);
    }
  }

  GpuDetector &AnyGpu() {
    if (gpu) return *gpu;
    if (tracker) return tracker->gpu();
    Fail(ErrorCode::kUnsupported, "frames cannot be imported in multi-level mode");
  }

  void CheckImport(const uint8_t *key, size_t bytes, size_t bytes_per_pixel) const {
    if (key == nullptr) Fail(ErrorCode::kInvalidArgument, "the frame is null");
    if (bytes < bytes_per_pixel * options.width * options.height) {
      Fail(ErrorCode::kInvalidArgument, "the imported buffer is smaller than the frame");
    }
  }

  void Publish(const DetectionList &list, Clock::time_point start) {
    result.detections.assign(list.begin(), list.end());
    result.ready = true;
    result.poses.clear();
    const auto t_pose = Clock::now();
    if (pose && !result.detections.empty()) pose->EstimateAll(result.detections, result.poses);
    const auto end = Clock::now();
    result.timing.pose_ms = pose ? Ms(t_pose, end) : 0.0;
    result.timing.total_ms = Ms(start, end);
  }

  // Publishes the frame the pipeline just finished, or an empty result when there is none.
  void PublishPipelined(const DetectionList *list, Clock::time_point start) {
    result.timing.gpu_ms = pipeline->last_profile().total_ms;
    result.timing.submits = pipeline->last_profile().submits;
    result.timing.candidates = static_cast<uint32_t>(pipeline->last_quads().size());
    if (list != nullptr) {
      Publish(*list, start);
      return;
    }
    result.ready = false;
    result.detections.clear();
    result.poses.clear();
    result.timing = Timing();
    result.timing.total_ms = Ms(start, Clock::now());
  }

  // A width * height buffer that no frame in flight reads.
  uint8_t *AcquireCopy() {
    const auto busy = [&](const uint8_t *p) {
      return pipeline ? pipeline->InUse(p) : tracker != nullptr && p == last_copy;
    };
    auto it = std::find_if(copies.begin(), copies.end(), [&](const auto &c) { return !busy(c.data()); });
    if (it == copies.end()) {
      copies.emplace_back(static_cast<size_t>(options.width) * options.height);
      it = std::prev(copies.end());
    }
    last_copy = it->data();
    return it->data();
  }

  // Whether a stage goes on reading the caller's frame after Detect() has returned.
  bool KeepsFrame() const { return pipeline || (tracker && tracker->async() && !tracker->tracking().async_copy); }

  const Result &Run(const uint8_t *grey, size_t stride, bool copy) {
    const auto start = Clock::now();
    result.timing = Timing();
    const size_t width = options.width;
    const bool yuyv = std::find(yuyv_frames.begin(), yuyv_frames.end(), grey) != yuyv_frames.end();
    if (yuyv && stride != 0) Fail(ErrorCode::kInvalidArgument, "an imported YUYV frame has no stride");
    if (stride == 0) stride = width;
    if (stride < width) Fail(ErrorCode::kInvalidArgument, "the stride is smaller than the width");
    copy = copy && KeepsFrame();
    const uint8_t *frame = grey;   // what the GPU reads
    const uint8_t *decode = grey;  // what the CPU reads
    if (yuyv) {
      uint8_t *luma = AcquireCopy();
      const size_t pixels = width * options.height;
      for (size_t i = 0; i < pixels; ++i) luma[i] = grey[2 * i];
      decode = luma;
      if (copy) frame = luma;
    } else if (stride != width || copy) {
      uint8_t *packed = AcquireCopy();
      for (uint32_t y = 0; y < options.height; ++y) std::memcpy(packed + y * width, grey + y * stride, width);
      frame = decode = packed;
    }

    if (tracker) {
      Publish(tracker->Detect(frame), start);
    } else if (pipeline) {
      PublishPipelined(pipeline->Push(frame, options.width, options.height, config.reversed_border, decode), start);
    } else if (multi) {
      const auto t0 = Clock::now();
      const std::vector<DetectedQuad> quads = multi->Detect(frame);
      const auto t1 = Clock::now();
      result.timing.gpu_ms = multi->last_gpu_ms();
      result.timing.quad_ms = Ms(t0, t1) - result.timing.gpu_ms;
      result.timing.candidates = static_cast<uint32_t>(quads.size());
      const DetectionList &list = decoder->Decode(quads, frame, options.width, options.height, config.reversed_border);
      result.timing.decode_ms = Ms(t1, Clock::now());
      Publish(list, start);
    } else {
      gpu->Detect(frame);
      const auto t1 = Clock::now();
      result.timing.gpu_ms = gpu->last_profile().total_ms;
      result.timing.submits = gpu->last_profile().submits;
      const std::vector<DetectedQuad> quads = quad->Decode(gpu->last_line_fit_points);
      const auto t2 = Clock::now();
      result.timing.quad_ms = Ms(t1, t2);
      result.timing.candidates = static_cast<uint32_t>(quads.size());
      const DetectionList &list = decoder->Decode(quads, decode, options.width, options.height, config.reversed_border);
      result.timing.decode_ms = Ms(t2, Clock::now());
      Publish(list, start);
    }
    return result;
  }
};

Detector::Detector(const DetectorOptions &options) : Detector(options, nullptr) {}

Detector::Detector(const DetectorOptions &options, std::shared_ptr<Device> device)
    : impl_(Guard([&] { return std::make_unique<Impl>(options, std::move(device)); })) {}

Detector::~Detector() = default;

const Result &Detector::Detect(const uint8_t *grey, size_t stride) {
  if (grey == nullptr) throw Error(ErrorCode::kInvalidArgument, "the frame is null");
  return Guard([&]() -> const Result & { return impl_->Run(grey, stride, false); });
}

const Result &Detector::DetectCopy(const uint8_t *grey, size_t stride) {
  if (grey == nullptr) throw Error(ErrorCode::kInvalidArgument, "the frame is null");
  return Guard([&]() -> const Result & { return impl_->Run(grey, stride, true); });
}

const Result &Detector::Flush() {
  return Guard([&]() -> const Result & {
    if (impl_->pipeline) {
      const auto start = Clock::now();
      impl_->result.timing = Timing();
      impl_->PublishPipelined(impl_->pipeline->Flush(), start);
    }
    return impl_->result;
  });
}

void Detector::ImportHostFrame(const uint8_t *ptr, size_t bytes) {
  Guard([&] {
    impl_->CheckImport(ptr, bytes, 1);
    impl_->AnyGpu().ImportHostFrame(ptr, bytes);
    if (impl_->gpu_second) impl_->gpu_second->ImportHostFrame(ptr, bytes);
  });
}

void Detector::ImportDmaBufFrame(const uint8_t *key, int dmabuf_fd, size_t bytes, bool yuyv) {
  Guard([&] {
    impl_->CheckImport(key, bytes, yuyv ? 2 : 1);
    if (yuyv && impl_->tracker) Fail(ErrorCode::kUnsupported, "YUYV frames cannot be imported in mode kTracking");
    impl_->AnyGpu().ImportDmaBufFrame(key, dmabuf_fd, bytes, yuyv);
    if (impl_->gpu_second) impl_->gpu_second->ImportDmaBufFrame(key, dmabuf_fd, bytes, yuyv);
    if (yuyv) impl_->yuyv_frames.push_back(key);
  });
}

void Detector::Reset() {
  if (impl_->tracker) impl_->tracker->Reset();
}

uint32_t Detector::width() const { return impl_->options.width; }
uint32_t Detector::height() const { return impl_->options.height; }

std::string Detector::Describe() const {
  std::string s = impl_->device->Describe();
  if (impl_->gpu) s += "; " + impl_->gpu->DescribeSizing();
  return s;
}

}  // namespace apriltag_vulkan
