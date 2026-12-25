#include "vkapriltag/common/Profiler.h"

#include "vkapriltag/common/Options.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <vector>

namespace vkat::prof {

namespace detail {
std::atomic<bool> g_Enabled{false};
}  // namespace detail

namespace {

// Per-thread cap on recorded events (8 MiB at 32 bytes each).
constexpr size_t kMaxEventsPerThread = size_t{1} << 18;

struct Event {
  const char *pName;
  Ns t0;
  Ns t1;
  int64_t Arg;
};

// Written by one thread (or, for virtual tracks, under Registry::Mutex), read only when the
// instrumented work is quiescent.
struct Buffer {
  uint32_t Tid = 0;
  std::string Name;
  std::vector<Event> Events;
  uint64_t Dropped = 0;

  // Appends an event, or counts it as dropped when the buffer is at its cap.
  // e: the event.
  void Push(const Event &e) {
    if (Events.size() >= kMaxEventsPerThread) {
      ++Dropped;
      return;
    }
    if (Events.capacity() == 0) Events.reserve(1 << 12);
    Events.push_back(e);
  }
};

// Intentionally leaked: worker threads may record while static destructors run.
struct Registry {
  std::mutex Mutex;
  std::vector<std::unique_ptr<Buffer>> pBuffers;
  std::map<std::string, Buffer *> Tracks;
  uint32_t NextTid = 1;
  std::string TracePathFromEnv;
};

// Returns the process-wide registry, which is never destroyed.
Registry &Reg() {
  static Registry *r = new Registry;
  return *r;
}

// Creates a buffer with a new track id, adds it to the registry and returns it.
// Name: the track name; empty gives "thread <id>".
Buffer *NewBuffer(const std::string &Name) {
  Registry &r = Reg();
  std::lock_guard<std::mutex> Lock(r.Mutex);
  auto b = std::make_unique<Buffer>();
  b->Tid = r.NextTid++;
  b->Name = Name.empty() ? "thread " + std::to_string(b->Tid) : Name;
  Buffer *pRaw = b.get();
  r.pBuffers.push_back(std::move(b));
  return pRaw;
}

// Returns the calling thread's buffer, creating it on first use.
Buffer *ThreadBuffer() {
  thread_local Buffer *g_pBuffer = nullptr;
  if (g_pBuffer == nullptr) g_pBuffer = NewBuffer("");
  return g_pBuffer;
}

// Returns the trace origin in ns, fixed at the first call.
Ns Epoch() {
  static const Ns s_Epoch = std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::steady_clock::now().time_since_epoch())
                              .count();
  return s_Epoch;
}

// Returns the text ready for a JSON string: quotes and backslashes escaped, control characters replaced by spaces.
// s: the text.
std::string JsonEscape(const std::string &s) {
  std::string Out;
  for (char c : s) {
    if (c == '"' || c == '\\') {
      Out += '\\';
      Out += c;
    } else if (static_cast<unsigned char>(c) < 0x20) {
      Out += ' ';
    } else {
      Out += c;
    }
  }
  return Out;
}

}  // namespace

Ns NowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

namespace detail {
void Record(const char *pName, Ns t0, Ns t1, int64_t Arg) {
  ThreadBuffer()->Push({pName, t0, t1, Arg});
}
}  // namespace detail

void Enable(bool on) {
  Epoch();  // pin the trace origin before the first event
  detail::g_Enabled.store(on && VKAPRILTAG_PROFILING, std::memory_order_relaxed);
}

bool EnableFromEnv() {
  const std::optional<std::string> Path = Options::Current().String("APRILTAG_VK_TRACE");
  if (!Path || Path->empty()) return false;
  Reg().TracePathFromEnv = *Path;
  Enable(true);
  return Enabled();
}

const std::string &EnvTracePath() { return Reg().TracePathFromEnv; }

void SetThreadName(const char *pName) {
  Buffer *b = ThreadBuffer();
  std::lock_guard<std::mutex> Lock(Reg().Mutex);
  b->Name = pName;
}

uint32_t Track(const char *pName) {
  Registry &r = Reg();
  {
    std::lock_guard<std::mutex> Lock(r.Mutex);
    auto it = r.Tracks.find(pName);
    if (it != r.Tracks.end()) return it->second->Tid;
  }
  Buffer *b = NewBuffer(pName);
  std::lock_guard<std::mutex> Lock(r.Mutex);
  auto [it, Inserted] = r.Tracks.emplace(pName, b);
  return it->second->Tid;
}

void Complete(uint32_t TraceTrack, const char *pName, Ns t0, Ns t1, int64_t Arg) {
  if (!Enabled()) return;
  Registry &r = Reg();
  std::lock_guard<std::mutex> Lock(r.Mutex);
  for (auto &b : r.pBuffers) {
    if (b->Tid == TraceTrack) {
      b->Push({pName, t0, t1, Arg});
      return;
    }
  }
}

void Reset() {
  Registry &r = Reg();
  std::lock_guard<std::mutex> Lock(r.Mutex);
  for (auto &b : r.pBuffers) {
    b->Events.clear();
    b->Dropped = 0;
  }
}

uint64_t EventCount() {
  Registry &r = Reg();
  std::lock_guard<std::mutex> Lock(r.Mutex);
  uint64_t n = 0;
  for (auto &b : r.pBuffers) n += b->Events.size();
  return n;
}

uint64_t DroppedEvents() {
  Registry &r = Reg();
  std::lock_guard<std::mutex> Lock(r.Mutex);
  uint64_t n = 0;
  for (auto &b : r.pBuffers) n += b->Dropped;
  return n;
}

std::string Summary() {
  Registry &r = Reg();
  std::lock_guard<std::mutex> Lock(r.Mutex);

  // Spans on virtual tracks are reported per track; host threads are merged.
  std::map<std::string, std::vector<double>> DurationsUs;
  for (auto &b : r.pBuffers) {
    const bool VirtualTrack = r.Tracks.count(b->Name) != 0;
    for (const Event &e : b->Events) {
      std::string Key = e.pName;
      if (VirtualTrack) Key += " [" + b->Name + "]";
      DurationsUs[Key].push_back(double(e.t1 - e.t0) / 1.0e3);
    }
  }

  struct Row {
    std::string Name;
    size_t n;
    double Total, Mean, p50, p99, Max;
  };
  std::vector<Row> Rows;
  for (auto &[Name, d] : DurationsUs) {
    std::sort(d.begin(), d.end());
    double Total = 0;
    for (double v : d) Total += v;
    auto Pct = [&](double p) {
      return d[std::min(d.size() - 1, static_cast<size_t>(p * double(d.size())))];
    };
    Rows.push_back({Name, d.size(), Total, Total / double(d.size()), Pct(0.5), Pct(0.99), d.back()});
  }
  std::sort(Rows.begin(), Rows.end(), [](const Row &a, const Row &b) { return a.Total > b.Total; });

  std::ostringstream os;
  char Line[256];
  std::snprintf(Line, sizeof Line, "%-28s %8s %12s %10s %10s %10s %10s\n", "span", "count",
                "total ms", "mean us", "p50 us", "p99 us", "max us");
  os << Line;
  for (const Row &OneRow : Rows) {
    std::snprintf(Line, sizeof Line, "%-28s %8zu %12.3f %10.2f %10.2f %10.2f %10.2f\n",
                  OneRow.Name.c_str(), OneRow.n, OneRow.Total / 1.0e3, OneRow.Mean, OneRow.p50, OneRow.p99, OneRow.Max);
    os << Line;
  }
  uint64_t Dropped = 0;
  for (auto &b : r.pBuffers) Dropped += b->Dropped;
  if (Dropped > 0) os << "(" << Dropped << " events dropped: per-thread buffer full)\n";
  return os.str();
}

bool WriteTrace(const std::string &Path) {
  Registry &r = Reg();
  std::lock_guard<std::mutex> Lock(r.Mutex);

  std::FILE *f = std::fopen(Path.c_str(), "wb");
  if (f == nullptr) return false;

  const Ns Origin = Epoch();
  std::fputs("{\"displayTimeUnit\":\"ms\",\"traceEvents\":[\n", f);
  bool First = true;
  auto Sep = [&] {
    if (!First) std::fputs(",\n", f);
    First = false;
  };

  for (auto &b : r.pBuffers) {
    if (b->Events.empty()) continue;
    Sep();
    std::fprintf(f,
                 "{\"ph\":\"M\",\"name\":\"thread_name\",\"pid\":1,\"tid\":%u,"
                 "\"args\":{\"name\":\"%s\"}}",
                 b->Tid, JsonEscape(b->Name).c_str());
    // Virtual tracks sort after host threads.
    Sep();
    std::fprintf(f,
                 "{\"ph\":\"M\",\"name\":\"thread_sort_index\",\"pid\":1,\"tid\":%u,"
                 "\"args\":{\"sort_index\":%u}}",
                 b->Tid, r.Tracks.count(b->Name) ? 1000 + b->Tid : b->Tid);
    for (const Event &e : b->Events) {
      Sep();
      std::fprintf(f,
                   "{\"ph\":\"X\",\"name\":\"%s\",\"pid\":1,\"tid\":%u,\"ts\":%.3f,\"dur\":%.3f,"
                   "\"args\":{\"v\":%lld}}",
                   JsonEscape(e.pName).c_str(), b->Tid, double(e.t0 - Origin) / 1.0e3,
                   double(e.t1 - e.t0) / 1.0e3, static_cast<long long>(e.Arg));
    }
  }
  std::fputs("\n]}\n", f);
  return std::fclose(f) == 0;
}

}  // namespace vkat::prof
