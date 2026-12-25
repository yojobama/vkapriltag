#include "vkapriltag/gpu/KeepAlive.h"

#include <algorithm>
#include <cstdlib>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace vkat {

namespace {
constexpr auto kForever = std::chrono::steady_clock::time_point::max();
constexpr std::chrono::nanoseconds kMinPeriod = std::chrono::milliseconds(2);
constexpr std::chrono::nanoseconds kMaxPeriod = std::chrono::milliseconds(200);
constexpr std::chrono::nanoseconds kMaxGap = std::chrono::milliseconds(500);
}  // namespace

KeepAlive::KeepAlive(std::unique_ptr<vk::Lane> pLane, const vk::ComputePipeline &Pipeline,
                     const Options &KeepAliveSettings)
    : m_pLane(std::move(pLane)), m_Pipeline(Pipeline), m_Options(KeepAliveSettings) {
#ifdef _WIN32
  // A high-resolution timer wakes on time whatever the system timer tick is (about 15.6 ms by default).
  m_pTimer = CreateWaitableTimerExW(nullptr, nullptr, 0x00000002 /* CREATE_WAITABLE_TIMER_HIGH_RESOLUTION */,
                                    TIMER_ALL_ACCESS);
  if (m_pTimer == nullptr) m_pTimer = CreateWaitableTimerExW(nullptr, nullptr, 0, TIMER_ALL_ACCESS);
  m_pEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
#endif
  m_Thread = std::thread([this] { Run(); });
}

KeepAlive::~KeepAlive() {
  {
    std::lock_guard<std::mutex> Lock(m_Mutex);
    m_Stop = true;
  }
  Signal();
  m_Thread.join();
#ifdef _WIN32
  if (m_pTimer != nullptr) CloseHandle(m_pTimer);
  if (m_pEvent != nullptr) CloseHandle(m_pEvent);
#endif
}

void KeepAlive::Signal() {
#ifdef _WIN32
  if (m_pEvent != nullptr) {
    SetEvent(m_pEvent);
    return;
  }
#endif
  m_Cv.notify_one();
}

void KeepAlive::Wait(std::unique_lock<std::mutex> &Lock, Clock::time_point Deadline) {
  if (m_Stop) return;
#ifdef _WIN32
  if (m_pEvent != nullptr) {
    HANDLE pHandles[2] = {m_pEvent, m_pTimer};
    DWORD Count = 1;
    if (Deadline != kForever) {
      const auto Due = Deadline - Clock::now();
      if (Due.count() <= 0) return;
      if (m_pTimer != nullptr) {
        LARGE_INTEGER Relative;
        Relative.QuadPart = -std::max<int64_t>(
            1, std::chrono::duration_cast<std::chrono::nanoseconds>(Due).count() / 100);
        SetWaitableTimer(m_pTimer, &Relative, 0, nullptr, nullptr, FALSE);
        Count = 2;
      }
    }
    Lock.unlock();
    WaitForMultipleObjects(Count, pHandles, FALSE, (Count == 1 && Deadline != kForever) ? 1 : INFINITE);
    Lock.lock();
    return;
  }
#endif
  if (Deadline == kForever) {
    m_Cv.wait(Lock);
  } else {
    m_Cv.wait_until(Lock, Deadline);
  }
}

void KeepAlive::RecordArrivalLocked(Clock::time_point Now) {
  if (m_LastArrival.time_since_epoch().count() != 0) {
    const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(Now - m_LastArrival);
    if (dt > kMaxGap) {
      m_IntervalCount = 0;
    } else {
      m_IntervalsNs[m_IntervalHead] = dt.count();
      m_IntervalHead = (m_IntervalHead + 1) % kIntervals;
      m_IntervalCount = std::min(m_IntervalCount + 1, kIntervals);
    }
  }
  m_LastArrival = Now;
}

KeepAlive::Clock::time_point KeepAlive::NextFrameLocked() const {
  if (m_IntervalCount < 4) return Clock::time_point{};
  std::array<int64_t, kIntervals> Sorted = m_IntervalsNs;
  std::sort(Sorted.begin(), Sorted.begin() + m_IntervalCount);
  const int64_t Median = Sorted[m_IntervalCount / 2];
  if (Median < kMinPeriod.count() || Median > kMaxPeriod.count()) return Clock::time_point{};
  for (size_t i = 0; i < m_IntervalCount; ++i) {
    if (std::abs(m_IntervalsNs[i] - Median) * 4 > Median) return Clock::time_point{};
  }
  return m_LastArrival + std::chrono::nanoseconds(Median);
}

void KeepAlive::Touch(bool ExpectNext) {
  const Clock::time_point Now = Clock::now();
  m_LastTouchNs.store(Now.time_since_epoch().count(), std::memory_order_relaxed);
  if (m_Options.Lead.count() == 0) {
    if (!m_Active.load(std::memory_order_acquire)) {
      {
        std::lock_guard<std::mutex> Lock(m_Mutex);
        m_Active.store(true, std::memory_order_release);
      }
      Signal();
    }
    return;
  }
  bool ShouldSignal = false;
  {
    std::lock_guard<std::mutex> Lock(m_Mutex);
    RecordArrivalLocked(Now);
    if (ExpectNext && NextFrameLocked().time_since_epoch().count() != 0) {
      m_Armed = true;
      ShouldSignal = true;
    }
    if (!m_Active.exchange(true, std::memory_order_acq_rel)) ShouldSignal = m_Options.Interval.count() > 0 || ShouldSignal;
  }
  if (ShouldSignal) Signal();
}

void KeepAlive::NoteFrame() {
  if (m_Options.Lead.count() == 0) return;
  std::lock_guard<std::mutex> Lock(m_Mutex);
  RecordArrivalLocked(Clock::now());
}

void KeepAlive::ExpectGpuFrame() {
  if (m_Options.Lead.count() == 0) return;
  {
    std::lock_guard<std::mutex> Lock(m_Mutex);
    m_Armed = true;
  }
  Signal();
}

void KeepAlive::Prewarm() {
  {
    std::lock_guard<std::mutex> Lock(m_Mutex);
    m_Kick = true;
  }
  Signal();
}

void KeepAlive::Run() {
  VkCommandBuffer Cmd = m_pLane->BeginPersistentCommands();
  m_Pipeline.DispatchRaw(Cmd, std::max(1u, m_Options.Groups), 1, 1, nullptr, vk::BarrierKind::kNone);
  m_pLane->EndCommands(Cmd);

  auto Submit = [&] {
    try {
      m_pLane->SubmitPersistentAndWait(Cmd);
    } catch (...) {
      // The device is failing; the next frame reports it.
    }
  };

  const auto Interval = std::chrono::duration_cast<Clock::duration>(m_Options.Interval);
  const auto Lead = std::chrono::duration_cast<Clock::duration>(m_Options.Lead);
  const auto BurstGap = std::chrono::duration_cast<Clock::duration>(m_Options.BurstGap);
  Clock::time_point LastPeriodic = Clock::now();

  std::unique_lock<std::mutex> Lock(m_Mutex);
  while (!m_Stop) {
    const Clock::time_point Now = Clock::now();
    bool Burst = m_Kick;
    m_Kick = false;
    bool Periodic = false;
    Clock::time_point Deadline = kForever;

    if (Interval.count() > 0 && m_Active.load(std::memory_order_acquire)) {
      const Clock::duration Since(Now.time_since_epoch().count() -
                                  m_LastTouchNs.load(std::memory_order_relaxed));
      if (Since > kActiveWindow) {
        m_Active.store(false, std::memory_order_release);
      } else {
        const Clock::time_point Due = LastPeriodic + Interval;
        if (Due <= Now) {
          Periodic = true;
        } else {
          Deadline = Due;
        }
      }
    }
    if (Lead.count() > 0 && m_Armed) {
      const Clock::time_point Next = NextFrameLocked();
      if (Next.time_since_epoch().count() == 0 || Now >= Next || Next - m_LastArrival <= Lead + std::chrono::microseconds(500)) {
        m_Armed = false;
      } else if (Next - Lead <= Now) {
        Burst = true;
        m_Armed = false;
      } else {
        Deadline = std::min(Deadline, Next - Lead);
      }
    }

    if (Burst) {
      for (unsigned i = 0; i < std::max(1u, m_Options.Burst) && !m_Stop; ++i) {
        Lock.unlock();
        Submit();
        Lock.lock();
        if (i + 1 < m_Options.Burst) {
          const Clock::time_point Until = Clock::now() + BurstGap;
          while (!m_Stop && Clock::now() < Until) Wait(Lock, Until);
        }
      }
      LastPeriodic = Clock::now();
      continue;
    }
    if (Periodic) {
      Lock.unlock();
      Submit();
      Lock.lock();
      LastPeriodic = Clock::now();
      continue;
    }
    Wait(Lock, Deadline);
    if (Interval.count() > 0 && Deadline == kForever) LastPeriodic = Clock::now();
  }
  Lock.unlock();
  try {
    m_pLane->WaitIdle();
  } catch (...) {
  }
  m_pLane->FreePersistentCommands(Cmd);
}

}  // namespace vkat
