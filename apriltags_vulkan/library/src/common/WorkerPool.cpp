#include "vkapriltag/common/WorkerPool.h"


#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

#include "vkapriltag/common/Profiler.h"

namespace vkat {

namespace {

// Returns the indices of the cores with the highest cpu_capacity when capacities differ; empty otherwise, and on
// systems other than Linux.
std::vector<int> BigCpus() {
  std::vector<int> Big;
#if defined(__linux__)
  std::vector<long> Capacity;
  for (int Cpu = 0; Cpu < 1024; ++Cpu) {
    char Path[96];
    std::snprintf(Path, sizeof(Path), "/sys/devices/system/cpu/cpu%d/cpu_capacity", Cpu);
    std::FILE *f = std::fopen(Path, "r");
    if (f == nullptr) break;
    long Value = 0;
    const bool ok = std::fscanf(f, "%ld", &Value) == 1;
    std::fclose(f);
    if (!ok) return {};
    Capacity.push_back(Value);
  }
  if (Capacity.empty()) return {};
  const long Top = *std::max_element(Capacity.begin(), Capacity.end());
  if (Top == *std::min_element(Capacity.begin(), Capacity.end())) return {};
  for (size_t i = 0; i < Capacity.size(); ++i) {
    if (Capacity[i] == Top) Big.push_back(static_cast<int>(i));
  }
#endif
  return Big;
}

// Restricts the calling thread to some CPU cores. Does nothing on systems other than Linux.
// Cpus: the core numbers; an empty list leaves the thread where it is.
void PinThread(const std::vector<int> &Cpus) {
#if defined(__linux__)
  if (Cpus.empty()) return;
  cpu_set_t Set;
  CPU_ZERO(&Set);
  for (int Cpu : Cpus) CPU_SET(Cpu, &Set);
  pthread_setaffinity_np(pthread_self(), sizeof(Set), &Set);
#else
  (void)Cpus;
#endif
}

// The pool whose task this thread is running, so that a nested ParallelFor fails loudly.
thread_local const WorkerPool *g_pRunningPool = nullptr;

struct RunningScope {
  // Marks the calling thread as running a task of a pool.
  // pPool: the pool.
  explicit RunningScope(const WorkerPool *pPool) : pPrevious(std::exchange(g_pRunningPool, pPool)) {}

  // Restores the pool that was marked before.
  ~RunningScope() { g_pRunningPool = pPrevious; }
  const WorkerPool *pPrevious;
};

}  // namespace

WorkerPool::WorkerPool(unsigned Threads, const char *pName, const WorkerPoolOptions &Options)
    : m_Name(pName), m_Options(Options) {
  const unsigned Hardware = std::thread::hardware_concurrency();
  if (m_Options.BigCores) m_BigCpus = BigCpus();
  unsigned Total = Threads;
  if (Total == 0) Total = m_BigCpus.empty() ? Hardware : static_cast<unsigned>(m_BigCpus.size());
  Total = std::clamp(Total, 1u, std::max(4u * Hardware, 16u));

  // Slot 0 is the calling thread; workers get 1, 2, ... (see WorkerPool.h).
  try {
    m_Workers.reserve(Total - 1);
    for (unsigned i = 0; i + 1 < Total; ++i) {
      const unsigned Slot = i + 1;
      m_Workers.emplace_back([this, Slot] { WorkerMain(Slot); });
    }
  } catch (...) {
    StopWorkers();
    throw;
  }
}

WorkerPool::~WorkerPool() {
  StopWorkers();
}

void WorkerPool::StopWorkers() {
  m_Stop.store(true, std::memory_order_release);
  m_Generation.fetch_add(1, std::memory_order_release);  // wake every worker so it can observe m_Stop
  m_Generation.notify_all();
  for (auto &t : m_Workers) {
    if (t.joinable()) t.join();
  }
}

void WorkerPool::DrainBatch(unsigned Slot) {
  // m_Fn and m_Count stay stable until every participant has left this function.
  const std::function<void(size_t, unsigned)> *fn = m_Fn;
  if (fn == nullptr) return;
  const size_t Count = m_Count;
  const RunningScope Running(this);

  // arg = items this thread claimed; a thread that claims none shows how late it woke.
  prof::Scope Drain("pool.drain");
  int64_t Claimed = 0;
  for (;;) {
    const size_t i = m_Next.fetch_add(1, std::memory_order_relaxed);
    if (i >= Count) break;
    try {
      (*fn)(i, Slot);
    } catch (...) {
      std::lock_guard<std::mutex> Lock(m_ErrorMutex);
      if (!m_Error) m_Error = std::current_exception();
      m_Next.store(Count, std::memory_order_relaxed);  // skips the rest of the batch
    }
    ++Claimed;
  }
  Drain.SetArg(Claimed);
}

void WorkerPool::WorkerMain(unsigned Slot) {
  prof::SetThreadName((m_Name + " " + std::to_string(Slot)).c_str());
  PinThread(m_BigCpus);
  int32_t Seen = 0;
  for (;;) {
    m_Generation.wait(Seen, std::memory_order_acquire);
    Seen = m_Generation.load(std::memory_order_acquire);
    if (m_Stop.load(std::memory_order_acquire)) return;

    // A batch with few items admits only as many workers as it has items to spare; the rest go back to sleep.
    if (m_Tickets.fetch_sub(1, std::memory_order_acq_rel) <= 0) continue;

    DrainBatch(Slot);

    if (m_Outstanding.fetch_sub(1, std::memory_order_acq_rel) == 1) m_Outstanding.notify_one();
  }
}

void WorkerPool::ParallelFor(size_t Count, const std::function<void(size_t, unsigned)> &fn) {
  if (Count == 0) return;
  if (g_pRunningPool == this) throw std::logic_error("WorkerPool::ParallelFor called from one of its own tasks");
  if (!m_CallMutex.try_lock()) {
    m_Contended.fetch_add(1, std::memory_order_relaxed);
    m_CallMutex.lock();
  }
  const std::lock_guard<std::mutex> CallLock(m_CallMutex, std::adopt_lock);

  // A single item (or a single-threaded pool) runs inline on the calling thread as slot 0.
  if (m_Workers.empty() || Count == 1) {
    const RunningScope Running(this);
    for (size_t i = 0; i < Count; ++i) fn(i, 0);
    return;
  }

  // No worker is inside a batch here, so none reads these until it takes a ticket.
  const size_t Helpers = std::min(m_Workers.size(), Count - 1);
  m_Fn = &fn;
  m_Count = Count;
  m_Next.store(0, std::memory_order_relaxed);
  m_Outstanding.store(static_cast<int32_t>(Helpers), std::memory_order_relaxed);
  m_Tickets.store(static_cast<int32_t>(Helpers), std::memory_order_release);  // publishes the batch
  m_Generation.fetch_add(1, std::memory_order_release);
  if (Helpers == m_Workers.size()) {
    m_Generation.notify_all();
  } else {
    for (size_t i = 0; i < Helpers; ++i) m_Generation.notify_one();
  }

  // The calling thread also drains the batch, as slot 0.
  DrainBatch(0);

  // Every item is claimed: places that no worker has taken yet are withdrawn, so the wait below is only for workers
  // that are running items and never for one that has yet to wake.
  const int32_t Unclaimed = m_Tickets.exchange(0, std::memory_order_acq_rel);
  if (Unclaimed > 0) m_Outstanding.fetch_sub(Unclaimed, std::memory_order_acq_rel);

  std::exception_ptr Error;
  {
    // The tail of the batch: time the caller idles while a worker finishes its last item.
    VKA_PROF_SCOPE("pool.join_wait");
    for (int32_t Left; (Left = m_Outstanding.load(std::memory_order_acquire)) != 0;) {
      m_Outstanding.wait(Left, std::memory_order_acquire);
    }
    // Every participant has returned from DrainBatch().
    m_Fn = nullptr;
    m_Count = 0;
    Error = std::exchange(m_Error, nullptr);
  }
  if (Error) std::rethrow_exception(Error);
}

}  // namespace vkat
