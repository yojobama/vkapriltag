#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>

#include "vkapriltag/vk/ComputePipeline.h"
#include "vkapriltag/vk/Context.h"

namespace vkat {

// Keeps a GPU that drops to a low-power state after a few milliseconds idle awake for the next
// frame, with one-thread dispatches on a lane of its own. Two modes, usable together:
//  - periodic: one dispatch every `Interval` while frames are arriving (it stops after
//    kActiveWindow without a Touch());
//  - predictive: learns the frame period from Touch() and NoteFrame() calls and submits a short
//    burst `Lead` before the next frame is due, only while the cadence is regular.
// Prewarm() submits a burst at once. Nothing runs while idle.
class KeepAlive {
 public:
  struct Options {
    std::chrono::microseconds Interval{0};
    std::chrono::microseconds Lead{0};
    unsigned Burst = 3;
    uint32_t Groups = 1;
    std::chrono::microseconds BurstGap{300};
  };

  // `pLane` is a lane of its own on the detector's queue; `Pipeline` binds one scratch buffer.
  KeepAlive(std::unique_ptr<vk::Lane> pLane, const vk::ComputePipeline &Pipeline,
            const Options &KeepAliveSettings);
  ~KeepAlive();

  KeepAlive(const KeepAlive &) = delete;
  KeepAlive &operator=(const KeepAlive &) = delete;

  // A frame that uses the GPU is starting; `ExpectNext` arms the predictive burst for the next one.
  void Touch(bool ExpectNext = true);
  // A frame arrived that does not use the GPU (cadence only).
  void NoteFrame();
  // The frame after the last one noted will use the GPU: arms the predictive burst.
  void ExpectGpuFrame();
  // Submits a burst now.
  void Prewarm();

 private:
  using Clock = std::chrono::steady_clock;
  static constexpr std::chrono::milliseconds kActiveWindow{100};
  static constexpr size_t kIntervals = 6;

  void Run();
  void RecordArrivalLocked(Clock::time_point Now);
  // Expected time of the next frame, or a zero time point when the cadence is not regular.
  Clock::time_point NextFrameLocked() const;
  // Waits until `Deadline` (or forever if it is the maximum) or a signal; the lock is held on return.
  void Wait(std::unique_lock<std::mutex> &Lock, Clock::time_point Deadline);
  void Signal();

  std::unique_ptr<vk::Lane> m_pLane;
  const vk::ComputePipeline &m_Pipeline;
  Options m_Options;
  std::atomic<int64_t> m_LastTouchNs{0};
  std::atomic<bool> m_Active{false};

  std::mutex m_Mutex;
  std::condition_variable m_Cv;
  bool m_Stop = false;
  bool m_Kick = false;
  bool m_Armed = false;
  Clock::time_point m_LastArrival{};
  std::array<int64_t, kIntervals> m_IntervalsNs{};
  size_t m_IntervalCount = 0;
  size_t m_IntervalHead = 0;

#ifdef _WIN32
  void *m_pTimer = nullptr;
  void *m_pEvent = nullptr;
#endif
  std::thread m_Thread;
};

}  // namespace vkat
