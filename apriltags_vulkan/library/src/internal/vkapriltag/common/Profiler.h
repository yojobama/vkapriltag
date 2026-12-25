#pragma once

#include <atomic>
#include <cstdint>
#include <string>

// CPU tracing with GPU timestamp spans on the same timeline; off by default.
// Summary(), WriteTrace() and Reset() must not run while instrumented work is running.
#ifndef VKAPRILTAG_PROFILING
#define VKAPRILTAG_PROFILING 1
#endif

namespace vkat::prof {

using Ns = int64_t;  // nanoseconds on steady_clock's timeline

namespace detail {
extern std::atomic<bool> g_Enabled;

// Appends a span to the calling thread's buffer, whether or not recording is on.
// pName: the span name; the pointer is kept, so the string must outlive the profiler.
// t0: start time, ns.
// t1: end time, ns.
// Arg: integer shown as args.v in the trace.
void Record(const char *pName, Ns t0, Ns t1, int64_t Arg);
}  // namespace detail

#if VKAPRILTAG_PROFILING
// Returns true while events are being recorded; always false when built without profiling.
inline bool Enabled() { return detail::g_Enabled.load(std::memory_order_relaxed); }
#else
constexpr bool Enabled() { return false; }
#endif

// Returns the current steady_clock time in nanoseconds.
Ns NowNs();

// Turns recording on or off. Events already recorded are kept.
// on: true to record; ignored when built without profiling.
void Enable(bool on);

// Enables recording when APRILTAG_VK_TRACE is set to a non-empty path and returns whether it did; the path is then
// available from EnvTracePath() for the caller to pass to WriteTrace().
bool EnableFromEnv();

// Returns the path EnableFromEnv() read, or an empty string.
const std::string &EnvTracePath();

// Names the calling thread in the trace.
// pName: the name; the string is copied.
void SetThreadName(const char *pName);

// Returns the id, for Complete(), of a named virtual track (for example "GPU") for spans that did not run on a host
// thread; the same name gives the same id.
// pName: the track name; the string is copied.
uint32_t Track(const char *pName);

// Records a span with explicit timestamps on a virtual track. Does nothing while recording is off.
// TraceTrack: an id returned by Track(); an unknown id is ignored.
// pName: the span name; must outlive the profiler (a string literal or a static table).
// t0: start time, ns.
// t1: end time, ns.
// Arg: integer shown as args.v in the trace.
void Complete(uint32_t TraceTrack, const char *pName, Ns t0, Ns t1, int64_t Arg = 0);

// As Complete(), on the calling thread's track; for phases the caller has already timed.
// pName: the span name; must outlive the profiler.
// t0: start time, ns.
// t1: end time, ns.
// Arg: integer shown as args.v in the trace.
inline void CompleteHere(const char *pName, Ns t0, Ns t1, int64_t Arg = 0) {
  if (Enabled()) detail::Record(pName, t0, t1, Arg);
}

// Discards every recorded event and the drop count; thread and track names are kept.
void Reset();

// Returns the number of recorded events.
uint64_t EventCount();

// Returns the number of events discarded because a thread's buffer reached its cap (kMaxEventsPerThread).
uint64_t DroppedEvents();

// Returns a table with one row per span name (and per virtual track), sorted by total time: count, total, mean, p50,
// p99 and max.
std::string Summary();

// Writes the events as Chrome Trace Event JSON ("traceEvents" with complete events). Returns false if the file cannot
// be written.
// Path: the file to create or overwrite.
bool WriteTrace(const std::string &Path);

// Records [construction, destruction) under `pName` on the calling thread; SetArg() attaches one
// integer.
class Scope {
 public:
  // Starts timing a span on the calling thread; does nothing while recording is off.
  // pName: the span name; must outlive the profiler.
  explicit Scope(const char *pName) {
    if (Enabled()) {
      m_pName = pName;
      m_T0 = NowNs();
    }
  }

  // Records the span from construction to now, if recording was on at construction.
  ~Scope() {
    if (m_pName != nullptr) detail::Record(m_pName, m_T0, NowNs(), m_Arg);
  }
  Scope(const Scope &) = delete;
  Scope &operator=(const Scope &) = delete;

  // Attaches one integer to the span.
  // Arg: integer shown as args.v in the trace.
  void SetArg(int64_t Arg) { m_Arg = Arg; }

 private:
  const char *m_pName = nullptr;  // null while disabled
  Ns m_T0 = 0;
  int64_t m_Arg = 0;
};

}  // namespace vkat::prof

// Pastes two tokens together.
// a: the first token.
// b: the second token.
#define VKA_PROF_CAT2(a, b) a##b

// Pastes two tokens together after expanding them.
// a: the first token.
// b: the second token.
#define VKA_PROF_CAT(a, b) VKA_PROF_CAT2(a, b)

// Records the rest of the enclosing block as a span.
// name: the span name; must outlive the profiler.
#define VKA_PROF_SCOPE(name) \
  ::vkat::prof::Scope VKA_PROF_CAT(vka_prof_scope_, __LINE__)(name)
