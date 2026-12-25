#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <string>
#include <mutex>
#include <thread>
#include <vector>

namespace vkat {

// Optional behaviours of WorkerPool (no effect where core capacities are equal).
struct WorkerPoolOptions {
  // On CPUs whose cores differ in capacity, pins workers to the highest-capacity cores and sizes
  // the default thread count to their number.
  bool BigCores = true;
};

// Persistent worker pool for the CPU tail; work is handed out by an atomic index. The stages of one
// pipeline may share a pool (std::shared_ptr) when they run one after another; stages that run
// concurrently on different threads need pools of their own.
class WorkerPool {
 public:
  // Starts the workers of a pool.
  // Threads: total parallelism including the calling thread (1 runs inline; 0 selects hardware_concurrency, or the
  // number of big cores when pinning applies), capped at 4 x hardware_concurrency (at least 16).
  // pName: labels the worker threads in profiler traces ("<name> <slot>"); it is copied.
  // Options: the optional behaviours.
  explicit WorkerPool(unsigned Threads = 0, const char *pName = "cpu-worker",
                      const WorkerPoolOptions &Options = WorkerPoolOptions());

  // Stops and joins the workers.
  ~WorkerPool();

  WorkerPool(const WorkerPool &) = delete;
  WorkerPool &operator=(const WorkerPool &) = delete;

  // Invokes fn(i, Slot) once for each i in [0, Count) and returns when all have completed. Calls from different threads
  // run one after another (see GetContendedCalls()); a call from inside one of this pool's own tasks throws
  // std::logic_error. If fn throws, the remaining items are skipped and the first exception is rethrown here once every
  // thread has left the batch.
  // Count: number of items; 0 does nothing.
  // fn: the task; must be safe to call concurrently for distinct i. Slot, in [0, GetThreads()), is fixed per thread (0
  // is the caller), so per-thread scratch can be indexed by it instead of using thread_local.
  void ParallelFor(size_t Count, const std::function<void(size_t, unsigned)> &fn);

  // Returns the total parallelism including the calling thread.
  unsigned GetThreads() const { return 1 + static_cast<unsigned>(m_Workers.size()); }

  // Returns the number of calls that had to wait for another thread inside ParallelFor; non-zero means a pool meant for
  // one thread at a time is shared by two.
  uint64_t GetContendedCalls() const { return m_Contended.load(std::memory_order_relaxed); }

 private:
  // Runs a worker thread: sleeps between batches and drains those it gets a ticket for.
  // Slot: the worker's slot, from 1.
  void WorkerMain(unsigned Slot);

  // Tells the workers to exit and joins them.
  void StopWorkers();

  // Claims and runs indices until the batch is exhausted; used by the workers and the calling thread.
  // Slot: the slot of the thread running this, passed to the task.
  void DrainBatch(unsigned Slot);

  std::string m_Name;
  std::vector<std::thread> m_Workers;

  std::mutex m_CallMutex;  // held for a whole ParallelFor
  std::atomic<uint64_t> m_Contended{0};
  const std::function<void(size_t, unsigned)> *m_Fn = nullptr;
  size_t m_Count = 0;
  std::atomic<bool> m_Stop{false};
  // Written while a batch runs, so each has a cache line of its own, away from what the workers only read.
  alignas(64) std::atomic<size_t> m_Next{0};
  alignas(64) std::atomic<int32_t> m_Outstanding{0};  // workers still inside the current batch; the caller sleeps on it
  alignas(64) std::atomic<int32_t> m_Tickets{0};      // workers that may still join the current batch
  alignas(64) std::atomic<int32_t> m_Generation{0};   // counts batches; idle workers sleep on it
  WorkerPoolOptions m_Options;
  std::vector<int> m_BigCpus;  // empty unless pinning applies
  std::mutex m_ErrorMutex;
  std::exception_ptr m_Error;  // the batch's first exception
};

}  // namespace vkat
