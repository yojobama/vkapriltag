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

  // Starts the thread that submits the dispatches.
  // pLane: a lane of its own on the detector's queue.
  // Pipeline: the dispatched pipeline, which binds one scratch buffer; it must outlive this object.
  // KeepAliveSettings: periods, burst size and workgroup count.
  KeepAlive(std::unique_ptr<vk::Lane> pLane, const vk::ComputePipeline &Pipeline,
            const Options &KeepAliveSettings);

  // Stops and joins the thread.
  ~KeepAlive();

  KeepAlive(const KeepAlive &) = delete;
  KeepAlive &operator=(const KeepAlive &) = delete;

  // Records that a frame which uses the GPU is starting.
  // ExpectNext: arms the predictive burst for the next frame.
  void Touch(bool ExpectNext = true);

  // Records the arrival of a frame that does not use the GPU, for the cadence only.
  void NoteFrame();

  // Arms the predictive burst: the frame after the last one noted will use the GPU.
  void ExpectGpuFrame();

  // Asks the thread to submit a burst now.
  void Prewarm();

 private:
  using Clock = std::chrono::steady_clock;
  static constexpr std::chrono::milliseconds kActiveWindow{100};
  static constexpr size_t kIntervals = 6;

  // The thread's loop: submits the periodic dispatches and the bursts until the object is destroyed.
  void Run();

  // Adds a frame's arrival to the interval history; a long gap clears it. m_Mutex must be held.
  // Now: the arrival time.
  void RecordArrivalLocked(Clock::time_point Now);

  // Returns the expected time of the next frame, or a zero time point when the cadence is not regular. m_Mutex must be
  // held.
  Clock::time_point NextFrameLocked() const;

  // Waits until a deadline or a signal, or returns at once when stopping; the lock is held on return.
  // Lock: the held lock on m_Mutex, released while waiting.
  // Deadline: the time to wake at; the maximum time point waits for a signal only.
  void Wait(std::unique_lock<std::mutex> &Lock, Clock::time_point Deadline);

  // Wakes the thread.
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
