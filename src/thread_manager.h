#ifndef BENCHMARK_THREAD_MANAGER_H
#define BENCHMARK_THREAD_MANAGER_H

#include <atomic>

#include "benchmark/counter.h"
#include "benchmark/managers.h"
#include "benchmark/statistics.h"
#include "benchmark/types.h"
#include "mutex.h"

namespace benchmark {
namespace internal {

class ThreadManager {
 public:
  explicit ThreadManager(int num_threads) : start_stop_barrier_(num_threads) {}

  Mutex& GetBenchmarkMutex() const RETURN_CAPABILITY(benchmark_mutex_) {
    return benchmark_mutex_;
  }

  bool StartStopBarrier() { return start_stop_barrier_.wait(); }

  void NotifyThreadComplete() { start_stop_barrier_.removeThread(); }

  struct Result {
    IterationCount iterations = 0;
    double real_time_used = 0;
    double cpu_time_used = 0;
    double manual_time_used = 0;
    OptionalComplexityN complexity_n;
    std::string report_label_;
    std::string skip_message_;
    internal::Skipped skipped_ = internal::NotSkipped;
    UserCounters counters;
    MemoryManager::Result memory_result;
    size_t code_alignment_range = 0;
    size_t code_alignment_step = 0;
    size_t code_alignment_layouts = 0;
    int64_t code_alignment_offset = -1;
    uint64_t code_alignment_seed = 0;
    bool code_alignment_offset_conflict = false;
  };
  GUARDED_BY(GetBenchmarkMutex()) Result results;

  uint64_t GetOrInitCodeAlignmentSeed(uint64_t initial_seed,
                                      uint64_t (*make_seed)()) {
    if (initial_seed != 0) {
      return initial_seed;
    }
    MutexLock l(benchmark_mutex_);
    if (shared_code_alignment_seed_ == 0) {
      shared_code_alignment_seed_ = make_seed();
    }
    return shared_code_alignment_seed_;
  }

 private:
  mutable Mutex benchmark_mutex_;
  Barrier start_stop_barrier_;
  GUARDED_BY(benchmark_mutex_) uint64_t shared_code_alignment_seed_ = 0;
};

}  // namespace internal
}  // namespace benchmark

#endif  // BENCHMARK_THREAD_MANAGER_H
