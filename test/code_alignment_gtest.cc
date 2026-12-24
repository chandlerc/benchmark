#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "../src/code_alignment.h"
#include "../src/commandlineflags.h"
#include "benchmark/benchmark.h"
#include "gtest/gtest.h"

namespace benchmark {
BM_DECLARE_int32(benchmark_code_alignment_layouts);
BM_DECLARE_int32(benchmark_code_alignment_offset);
BM_DECLARE_int32(benchmark_code_alignment_seed);
BM_DECLARE_bool(benchmark_dry_run);
BM_DECLARE_bool(benchmark_enable_random_interleaving);
}  // namespace benchmark

namespace {

using benchmark::BenchmarkReporter;
using benchmark::internal::BitReverse;
using benchmark::internal::ChooseAlignedIterations;
using benchmark::internal::ComputeCalibrationCodeAlignmentLayouts;
using benchmark::internal::ComputeTargetCodeAlignmentLayouts;
using benchmark::internal::FillCoveringCodeAlignmentLayouts;
using benchmark::internal::FloorPowerOfTwo;

class CapturingReporter : public BenchmarkReporter {
 public:
  bool ReportContext(const Context&) override { return true; }
  void ReportRuns(const std::vector<Run>& report) override {
    runs.insert(runs.end(), report.begin(), report.end());
  }
  std::vector<Run> runs;
};

struct ScopedAlignmentFlags {
  ScopedAlignmentFlags()
      : orig_layouts(benchmark::FLAGS_benchmark_code_alignment_layouts),
        orig_offset(benchmark::FLAGS_benchmark_code_alignment_offset),
        orig_seed(benchmark::FLAGS_benchmark_code_alignment_seed),
        orig_dry_run(benchmark::FLAGS_benchmark_dry_run),
        orig_interleave(
            benchmark::FLAGS_benchmark_enable_random_interleaving) {}

  ~ScopedAlignmentFlags() {
    benchmark::FLAGS_benchmark_code_alignment_layouts = orig_layouts;
    benchmark::FLAGS_benchmark_code_alignment_offset = orig_offset;
    benchmark::FLAGS_benchmark_code_alignment_seed = orig_seed;
    benchmark::FLAGS_benchmark_dry_run = orig_dry_run;
    benchmark::FLAGS_benchmark_enable_random_interleaving = orig_interleave;
  }

  int32_t orig_layouts;
  int32_t orig_offset;
  int32_t orig_seed;
  bool orig_dry_run;
  bool orig_interleave;
};

TEST(CodeAlignmentMathTest, BitReverseAndFloorPowerOfTwo) {
  EXPECT_EQ(BitReverse(0, 4), 0u);
  EXPECT_EQ(BitReverse(1, 4), 8u);
  EXPECT_EQ(BitReverse(2, 4), 4u);
  EXPECT_EQ(BitReverse(3, 4), 12u);
  EXPECT_EQ(BitReverse(15, 4), 15u);

  EXPECT_EQ(FloorPowerOfTwo(0), 1u);
  EXPECT_EQ(FloorPowerOfTwo(1), 1u);
  EXPECT_EQ(FloorPowerOfTwo(2), 2u);
  EXPECT_EQ(FloorPowerOfTwo(3), 2u);
  EXPECT_EQ(FloorPowerOfTwo(15), 8u);
  EXPECT_EQ(FloorPowerOfTwo(16), 16u);
  EXPECT_EQ(FloorPowerOfTwo(63), 32u);
  EXPECT_EQ(FloorPowerOfTwo(64), 64u);
  EXPECT_EQ(FloorPowerOfTwo(65), 64u);
}

TEST(CodeAlignmentMathTest, FullSweepVisitsEveryLayoutExactlyOnce) {
  for (size_t num_layouts : {size_t{16}, size_t{64}}) {
    std::vector<size_t> seq1(num_layouts);
    std::vector<size_t> seq2(num_layouts);
    FillCoveringCodeAlignmentLayouts(num_layouts, num_layouts, 0, 0, 0, 12345,
                                     seq1.data());
    FillCoveringCodeAlignmentLayouts(num_layouts, num_layouts, num_layouts, 1,
                                     0, 12345, seq2.data());

    std::set<size_t> seen1(seq1.begin(), seq1.end());
    std::set<size_t> seen2(seq2.begin(), seq2.end());
    EXPECT_EQ(seen1.size(), num_layouts);
    EXPECT_EQ(seen2.size(), num_layouts);
    EXPECT_EQ(*seen1.begin(), 0u);
    EXPECT_EQ(*seen1.rbegin(), num_layouts - 1);
    EXPECT_NE(seq1, seq2);
  }
}

TEST(CodeAlignmentMathTest, PartialCoveringSubsetsAreEvenlyStratified) {
  constexpr size_t kNumLayouts = 64;
  for (size_t k : {size_t{2}, size_t{4}, size_t{8}, size_t{16}, size_t{32}}) {
    std::vector<size_t> subset(k);
    FillCoveringCodeAlignmentLayouts(kNumLayouts, k, 0, 0, 0, 98765,
                                     subset.data());
    std::sort(subset.begin(), subset.end());
    const size_t expected_stride = kNumLayouts / k;
    for (size_t i = 1; i < k; ++i) {
      EXPECT_EQ(subset[i] - subset[i - 1], expected_stride)
          << "k=" << k << " i=" << i;
    }
  }
}

TEST(CodeAlignmentMathTest, EpochAdvancementCoversAllLayoutsDisjointly) {
  constexpr size_t kNumLayouts = 64;
  constexpr size_t kPerRep = 16;
  std::set<size_t> all_seen;
  for (size_t rep = 0; rep < kNumLayouts / kPerRep; ++rep) {
    std::vector<size_t> subset(kPerRep);
    FillCoveringCodeAlignmentLayouts(kNumLayouts, kPerRep, rep * kPerRep, rep,
                                     0, 424242, subset.data());
    for (size_t idx : subset) {
      EXPECT_TRUE(all_seen.insert(idx).second)
          << "Duplicate layout " << idx << " on rep " << rep;
    }
  }
  EXPECT_EQ(all_seen.size(), kNumLayouts);
}

TEST(CodeAlignmentMathTest, NonDividingEpochAdvanceRemainsDuplicateFree) {
  // Even when a caller advances by a non-power-of-two count (e.g., batched
  // truncation running 10 of 16), wrapping across 16 must produce no duplicates
  // within a call and visit every layout within +/-1 across multiple calls.
  constexpr size_t kNumLayouts = 16;
  constexpr size_t kCount = 10;
  std::vector<size_t> visit_counts(kNumLayouts, 0);
  for (size_t rep = 0; rep < 8; ++rep) {
    std::vector<size_t> subset(kCount);
    FillCoveringCodeAlignmentLayouts(kNumLayouts, kCount, rep * kCount, rep, 0,
                                     54321, subset.data());
    std::set<size_t> unique_in_call(subset.begin(), subset.end());
    EXPECT_EQ(unique_in_call.size(), kCount);
    for (size_t idx : subset) {
      ++visit_counts[idx];
    }
  }
  // 8 * 10 = 80 = 5 * 16 -> exact 5 visits per layout!
  for (size_t idx = 0; idx < kNumLayouts; ++idx) {
    EXPECT_EQ(visit_counts[idx], 5u) << "idx=" << idx;
  }
}

TEST(CodeAlignmentMathTest, UnshuffledPrefixOrderIsStratified) {
  constexpr size_t kNumLayouts = 16;
  std::vector<size_t> full(kNumLayouts);
  FillCoveringCodeAlignmentLayouts(kNumLayouts, kNumLayouts, 0, 0, 0, 11111,
                                   full.data(), /*shuffle_order=*/false);
  // First 4 elements must be 1 per 4-layout stratum (stride 4).
  std::vector<size_t> prefix4(full.begin(), full.begin() + 4);
  std::sort(prefix4.begin(), prefix4.end());
  for (size_t i = 1; i < 4; ++i) {
    EXPECT_EQ(prefix4[i] - prefix4[i - 1], 4u);
  }
}

TEST(CodeAlignmentMathTest, DistinctThreadsAndSwappedIndicesDoNotCollide) {
  constexpr size_t kNumLayouts = 16;
  std::vector<size_t> t0(kNumLayouts);
  std::vector<size_t> t1(kNumLayouts);
  std::vector<size_t> t2(kNumLayouts);
  FillCoveringCodeAlignmentLayouts(kNumLayouts, kNumLayouts, 0, 0, 0, 7777,
                                   t0.data());
  FillCoveringCodeAlignmentLayouts(kNumLayouts, kNumLayouts, 0, 0, 1, 7777,
                                   t1.data());
  FillCoveringCodeAlignmentLayouts(kNumLayouts, kNumLayouts, 0, 0, 2, 7777,
                                   t2.data());
  EXPECT_NE(t0, t1);
  EXPECT_NE(t1, t2);
  EXPECT_NE(t0, t2);

  // Swapped (repetition_index, thread_id) must NOT produce identical shuffles.
  std::vector<size_t> rep1_t2(kNumLayouts);
  std::vector<size_t> rep2_t1(kNumLayouts);
  FillCoveringCodeAlignmentLayouts(kNumLayouts, kNumLayouts, 0, 1, 2, 7777,
                                   rep1_t2.data());
  FillCoveringCodeAlignmentLayouts(kNumLayouts, kNumLayouts, 0, 2, 1, 7777,
                                   rep2_t1.data());
  EXPECT_NE(rep1_t2, rep2_t1);

  // Equal (seed, thread_id) values across different seeds must not cancel out.
  std::vector<size_t> eq1(kNumLayouts);
  std::vector<size_t> eq2(kNumLayouts);
  FillCoveringCodeAlignmentLayouts(kNumLayouts, kNumLayouts, 0, 3, 3, 3,
                                   eq1.data());
  FillCoveringCodeAlignmentLayouts(kNumLayouts, kNumLayouts, 0, 4, 4, 4,
                                   eq2.data());
  EXPECT_NE(eq1, eq2);
}

TEST(CodeAlignmentMathTest, AdaptiveTargetLayoutSizingAndNaNHandling) {
  // Fast microbenchmark gets full coverage on both x86-64 (16) and AArch64 (64).
  EXPECT_EQ(ComputeTargetCodeAlignmentLayouts(0.5, 5e-9, 16, 0, -1), 16u);
  EXPECT_EQ(ComputeTargetCodeAlignmentLayouts(0.5, 5e-9, 64, 0, -1), 64u);
  EXPECT_EQ(ComputeTargetCodeAlignmentLayouts(0.1, 5e-9, 16, 0, -1), 16u);
  EXPECT_EQ(ComputeTargetCodeAlignmentLayouts(0.1, 5e-9, 64, 0, -1), 64u);

  // Small time budget (20 ms, 1 ms floor -> max 20 -> pow2 16) falls back on 64.
  EXPECT_EQ(ComputeTargetCodeAlignmentLayouts(0.02, 5e-9, 64, 0, -1), 16u);
  EXPECT_EQ(ComputeTargetCodeAlignmentLayouts(0.005, 5e-9, 64, 0, -1), 4u);

  // Heavy batch (80 ms in 0.5 s -> 1.4*0.5/0.08 = 8.75 -> pow2 8).
  EXPECT_EQ(ComputeTargetCodeAlignmentLayouts(0.5, 0.08, 64, 0, -1), 8u);

  // Slow iteration (400 ms in 0.5 s -> ceil(0.5/0.4) = 2 -> pow2 2).
  EXPECT_EQ(ComputeTargetCodeAlignmentLayouts(0.5, 0.4, 64, 0, -1), 2u);

  // Very slow iteration (>= 0.5 s) -> 1.
  EXPECT_EQ(ComputeTargetCodeAlignmentLayouts(0.5, 0.6, 64, 0, -1), 1u);

  // NaN and non-positive inputs safely fall back to 1 (no UB).
  const double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(ComputeTargetCodeAlignmentLayouts(nan, 5e-9, 64, 0, -1), 1u);
  EXPECT_EQ(ComputeTargetCodeAlignmentLayouts(0.5, nan, 64, 0, -1), 1u);
  EXPECT_EQ(ComputeTargetCodeAlignmentLayouts(0.0, 5e-9, 64, 0, -1), 1u);
  EXPECT_EQ(ComputeTargetCodeAlignmentLayouts(-1.0, 5e-9, 64, 0, -1), 1u);

  // Explicit CLI overrides (power-of-two normalized and clamped to num_layouts).
  EXPECT_EQ(ComputeTargetCodeAlignmentLayouts(0.5, 5e-9, 64, 0, 32), 1u);
  EXPECT_EQ(ComputeTargetCodeAlignmentLayouts(0.5, 5e-9, 64, 8, -1), 8u);
  EXPECT_EQ(ComputeTargetCodeAlignmentLayouts(0.5, 5e-9, 16, 128, -1), 16u);
}

TEST(CodeAlignmentMathTest, CalibrationSubsetAndChooseAlignedIterations) {
  EXPECT_EQ(ComputeCalibrationCodeAlignmentLayouts(64, 1, 1), 1u);
  EXPECT_EQ(ComputeCalibrationCodeAlignmentLayouts(64, 4, 1), 4u);
  EXPECT_EQ(ComputeCalibrationCodeAlignmentLayouts(64, 100, 1), 8u);
  EXPECT_EQ(ComputeCalibrationCodeAlignmentLayouts(16, 1000, 256), 2u);

  // 80 ms batch in 0.5 s budget: min_req = 7, predicted (1.4x) = 9, K = 8 ->
  // prefers 8 (0.64 s, 1 batch/layout) instead of rounding up to 16 (1.28 s).
  EXPECT_EQ(ChooseAlignedIterations(9, 7, 1, 8, 1, 1000000), 8);

  // When floor_mult < min_req, rounds up to ensure min_time is met.
  EXPECT_EQ(ChooseAlignedIterations(100, 97, 10, 16, 1, 1000000), 112);

  // Already aligned.
  EXPECT_EQ(ChooseAlignedIterations(112, 80, 10, 16, 1, 1000000), 112);

  // Respects max_iters without overflow.
  EXPECT_EQ(ChooseAlignedIterations(999, 995, 10, 16, 1, 1000), 999);
}

class CodeAlignmentIntegrationTest : public testing::Test {
 protected:
  void SetUp() override { benchmark::ClearRegisteredBenchmarks(); }
  void TearDown() override { benchmark::ClearRegisteredBenchmarks(); }
  ScopedAlignmentFlags flags_guard_;
};

#if BENCHMARK_ENABLE_CODE_ALIGNMENT

TEST_F(CodeAlignmentIntegrationTest, FastBenchmarkCoversAllLayouts) {
  std::atomic<int> setup_count{0};
  std::atomic<int> loop_calls{0};
  benchmark::RegisterBenchmark(
      "BM_FastAligned",
      [&](benchmark::State& state) {
        ++setup_count;
        int acc = 0;
        benchmark::RunWithCodeAlignment<256, 16>(state, [&]() {
          ++loop_calls;
          for (auto _ : state) {
            benchmark::DoNotOptimize(acc += 1);
          }
        });
        state.SetBytesProcessed(state.iterations() * 8);
      })
      ->MinTime(0.05);

  CapturingReporter cap;
  benchmark::RunSpecifiedBenchmarks(&cap, "^BM_FastAligned(/|$)");

  ASSERT_EQ(cap.runs.size(), 1u);
  EXPECT_EQ(cap.runs[0].skipped, benchmark::internal::NotSkipped);
  EXPECT_EQ(cap.runs[0].code_alignment_layouts, 16);
  EXPECT_EQ(cap.runs[0].code_alignment_offset,
            BenchmarkReporter::Run::no_code_alignment);
  EXPECT_GT(cap.runs[0].counters.count("bytes_per_second"), 0u);
  // Setup ran once per DoNIterations call, while the final pass invoked the
  // loop callable 16 times without repeating setup.
  EXPECT_GT(setup_count.load(), 0);
  EXPECT_GT(loop_calls.load(), setup_count.load());

  std::ostringstream json_out;
  benchmark::JSONReporter json_reporter;
  json_reporter.SetOutputStream(&json_out);
  benchmark::RunSpecifiedBenchmarks(&json_reporter, "^BM_FastAligned(/|$)");
  EXPECT_NE(json_out.str().find("\"code_alignment_layouts\": 16"),
            std::string::npos)
      << json_out.str();
  EXPECT_EQ(json_out.str().find("\"code_alignment_offset\""),
            std::string::npos)
      << json_out.str();
}

TEST_F(CodeAlignmentIntegrationTest, ColdFirstIterationStillReachesFullCoverage) {
  // Simulate a 40 ms cold stall on the very first iteration (well above 5% of
  // 0.05 s min_time), followed by fast steady-state iterations. The runner
  // must recompute K_target after the stall clears and still cover all 16.
  std::atomic<bool> first_iter{true};
  benchmark::RegisterBenchmark(
      "BM_ColdStartAligned",
      [&](benchmark::State& state) {
        int acc = 0;
        benchmark::RunWithCodeAlignment<256, 16>(state, [&]() {
          for (auto _ : state) {
            if (first_iter.exchange(false)) {
              const auto start = std::chrono::steady_clock::now();
              while (std::chrono::steady_clock::now() - start <
                     std::chrono::milliseconds(40)) {
                benchmark::DoNotOptimize(acc += 1);
              }
            }
            benchmark::DoNotOptimize(acc += 1);
          }
        });
      })
      ->MinTime(0.05);

  CapturingReporter cap;
  benchmark::RunSpecifiedBenchmarks(&cap, "^BM_ColdStartAligned(/|$)");

  ASSERT_EQ(cap.runs.size(), 1u);
  EXPECT_EQ(cap.runs[0].skipped, benchmark::internal::NotSkipped);
  EXPECT_EQ(cap.runs[0].code_alignment_layouts, 16);
}

TEST_F(CodeAlignmentIntegrationTest, TightBudgetFallsBackToCoveringSubset) {
  // With 64 layouts (step 4) and 5 ms budget (1 ms floor -> K=4), a fast
  // benchmark should run K=4 layouts per repetition.
  benchmark::RegisterBenchmark(
      "BM_TightBudget64",
      [](benchmark::State& state) {
        int acc = 0;
        benchmark::RunWithCodeAlignment<256, 4>(state, [&]() {
          for (auto _ : state) {
            benchmark::DoNotOptimize(acc += 1);
          }
        });
      })
      ->MinTime(0.005)
      ->Repetitions(4);

  CapturingReporter cap;
  benchmark::RunSpecifiedBenchmarks(&cap, "^BM_TightBudget64(/|$)");

  int iteration_runs = 0;
  for (const auto& run : cap.runs) {
    if (run.run_type == BenchmarkReporter::Run::RT_Iteration) {
      ++iteration_runs;
      EXPECT_EQ(run.skipped, benchmark::internal::NotSkipped);
      EXPECT_EQ(run.code_alignment_layouts, 4);
    }
  }
  EXPECT_EQ(iteration_runs, 4);
}

TEST_F(CodeAlignmentIntegrationTest, ExplicitBatchedIterationsCoverAllLayouts) {
  // N >= L * B: dynamic partitioning must cover ALL L=16 layouts without
  // truncating or overshooting beyond ceil(N / B) * B.
  struct Case {
    const char* name;
    int64_t iters;
    int64_t batch;
    int64_t expected_iters;
    int64_t expected_layouts;
  };
  const Case cases[] = {
      {"BM_Batch80_4", 80, 4, 80, 16},
      {"BM_Batch2000_100", 2000, 100, 2000, 16},
      {"BM_Batch1616_100", 1616, 100, 1700, 16},
      {"BM_Batch1536_64", 24 * 64, 64, 24 * 64, 16},
      {"BM_Batch1000_256", 1000, 256, 1024, 4},
  };
  for (const Case& c : cases) {
    benchmark::RegisterBenchmark(
        c.name,
        [c](benchmark::State& state) {
          int acc = 0;
          benchmark::RunWithCodeAlignment<256, 16>(state, [&]() {
            while (state.KeepRunningBatch(c.batch)) {
              benchmark::DoNotOptimize(acc += 1);
            }
          });
        })
        ->Iterations(c.iters)
        ->Repetitions(2);

    CapturingReporter cap;
    benchmark::RunSpecifiedBenchmarks(&cap,
                                      std::string("^") + c.name + "(/|$)");
    int iter_runs = 0;
    for (const auto& run : cap.runs) {
      if (run.run_type == BenchmarkReporter::Run::RT_Iteration) {
        ++iter_runs;
        EXPECT_EQ(run.skipped, benchmark::internal::NotSkipped) << c.name;
        EXPECT_EQ(run.iterations, c.expected_iters) << c.name;
        EXPECT_EQ(run.code_alignment_layouts, c.expected_layouts) << c.name;
      }
    }
    EXPECT_EQ(iter_runs, 2) << c.name;
  }
}

TEST_F(CodeAlignmentIntegrationTest, KeepRunningBatchTimedRepetitionsAgree) {
  constexpr int64_t kBatch = 64;
  benchmark::RegisterBenchmark(
      "BM_BatchedTimed",
      [](benchmark::State& state) {
        int acc = 0;
        benchmark::RunWithCodeAlignment<256, 16>(state, [&]() {
          while (state.KeepRunningBatch(kBatch)) {
            benchmark::DoNotOptimize(acc += 1);
          }
        });
      })
      ->MinTime(0.03)
      ->Repetitions(3);

  CapturingReporter cap;
  benchmark::RunSpecifiedBenchmarks(&cap, "^BM_BatchedTimed(/|$)");

  int64_t first_iters = -1;
  int iter_runs = 0;
  for (const auto& run : cap.runs) {
    if (run.run_type == BenchmarkReporter::Run::RT_Iteration) {
      ++iter_runs;
      EXPECT_EQ(run.skipped, benchmark::internal::NotSkipped);
      EXPECT_EQ(run.code_alignment_layouts, 16);
      if (first_iters < 0) {
        first_iters = run.iterations;
      } else {
        EXPECT_EQ(run.iterations, first_iters);
      }
    }
  }
  EXPECT_EQ(iter_runs, 3);
}

TEST_F(CodeAlignmentIntegrationTest, ForcedLayoutsWorkEvenOnSlowIterations) {
  // With explicit --benchmark_code_alignment_layouts=4, even an iteration
  // exceeding 5x min_time must still execute all 4 forced layouts.
  benchmark::FLAGS_benchmark_code_alignment_layouts = 4;
  benchmark::RegisterBenchmark(
      "BM_SlowForcedLayouts",
      [](benchmark::State& state) {
        benchmark::RunWithCodeAlignment<256, 16>(state, [&]() {
          for (auto _ : state) {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
          }
        });
      })
      ->MinTime(0.002)
      ->UseRealTime();

  CapturingReporter cap;
  benchmark::RunSpecifiedBenchmarks(&cap, "^BM_SlowForcedLayouts(/|$)");

  ASSERT_EQ(cap.runs.size(), 1u);
  EXPECT_EQ(cap.runs[0].skipped, benchmark::internal::NotSkipped);
  EXPECT_EQ(cap.runs[0].code_alignment_layouts, 4);
  EXPECT_EQ(cap.runs[0].iterations, 4);
}

TEST_F(CodeAlignmentIntegrationTest, KeepRunningAndPauseTimingWorkAcrossSegments) {
  benchmark::RegisterBenchmark(
      "BM_KeepRunningPause",
      [](benchmark::State& state) {
        int acc = 0;
        benchmark::RunWithCodeAlignment<256, 16>(state, [&]() {
          while (state.KeepRunning()) {
            state.PauseTiming();
            benchmark::DoNotOptimize(acc += 1);
            state.ResumeTiming();
          }
        });
        state.SetItemsProcessed(state.iterations());
      })
      ->Iterations(64);

  CapturingReporter cap;
  benchmark::RunSpecifiedBenchmarks(&cap, "^BM_KeepRunningPause(/|$)");

  ASSERT_EQ(cap.runs.size(), 1u);
  EXPECT_EQ(cap.runs[0].skipped, benchmark::internal::NotSkipped);
  EXPECT_EQ(cap.runs[0].iterations, 64);
  EXPECT_EQ(cap.runs[0].code_alignment_layouts, 16);
  EXPECT_GT(cap.runs[0].counters.count("items_per_second"), 0u);
}

TEST_F(CodeAlignmentIntegrationTest, ManualTimeAndWarmUpWorkWithAlignment) {
  benchmark::RegisterBenchmark(
      "BM_ManualAligned",
      [](benchmark::State& state) {
        benchmark::RunWithCodeAlignment<256, 16>(state, [&]() {
          for (auto _ : state) {
            state.SetIterationTime(0.08);
          }
        });
      })
      ->MinTime(0.5)
      ->UseManualTime();

  CapturingReporter cap;
  benchmark::RunSpecifiedBenchmarks(&cap, "^BM_ManualAligned(/|$)");
  ASSERT_EQ(cap.runs.size(), 1u);
  EXPECT_EQ(cap.runs[0].skipped, benchmark::internal::NotSkipped);
  // 80 ms manual iteration in 0.5 s budget -> K=8 layouts, 8 iterations (0.64s)
  // rather than rounding up to 16 (1.28s).
  EXPECT_EQ(cap.runs[0].code_alignment_layouts, 8);
  EXPECT_EQ(cap.runs[0].iterations, 8);

  // Warmup path with MinWarmUpTime.
  benchmark::RegisterBenchmark(
      "BM_WarmUpAligned",
      [](benchmark::State& state) {
        int acc = 0;
        benchmark::RunWithCodeAlignment<256, 16>(state, [&]() {
          for (auto _ : state) {
            benchmark::DoNotOptimize(acc += 1);
          }
        });
      })
      ->MinWarmUpTime(0.01)
      ->MinTime(0.04);

  CapturingReporter cap_warm;
  benchmark::RunSpecifiedBenchmarks(&cap_warm, "^BM_WarmUpAligned(/|$)");
  ASSERT_EQ(cap_warm.runs.size(), 1u);
  EXPECT_EQ(cap_warm.runs[0].skipped, benchmark::internal::NotSkipped);
  EXPECT_EQ(cap_warm.runs[0].code_alignment_layouts, 16);
}

TEST_F(CodeAlignmentIntegrationTest, MultiThreadedIndependentExecution) {
  benchmark::RegisterBenchmark(
      "BM_ThreadedAligned",
      [](benchmark::State& state) {
        int acc = 0;
        benchmark::RunWithCodeAlignment<256, 16>(state, [&]() {
          for (auto _ : state) {
            benchmark::DoNotOptimize(acc += 1);
          }
        });
      })
      ->Iterations(64)
      ->Threads(4);

  CapturingReporter cap;
  benchmark::RunSpecifiedBenchmarks(&cap, "^BM_ThreadedAligned(/|$)");

  ASSERT_EQ(cap.runs.size(), 1u);
  EXPECT_EQ(cap.runs[0].skipped, benchmark::internal::NotSkipped);
  EXPECT_EQ(cap.runs[0].iterations, 64 * 4);
  EXPECT_EQ(cap.runs[0].code_alignment_layouts, 16);
}

TEST_F(CodeAlignmentIntegrationTest, MultiThreadedEarlySkipDoesNotDeadlock) {
  benchmark::RegisterBenchmark(
      "BM_ThreadedEarlySkip",
      [](benchmark::State& state) {
        int acc = 0;
        benchmark::RunWithCodeAlignment<256, 16>(state, [&]() {
          for (auto _ : state) {
            if (state.thread_index() == 0) {
              state.SkipWithError("thread 0 aborted");
              break;
            }
            benchmark::DoNotOptimize(acc += 1);
          }
        });
      })
      ->Iterations(64)
      ->Threads(4);

  CapturingReporter cap;
  benchmark::RunSpecifiedBenchmarks(&cap, "^BM_ThreadedEarlySkip(/|$)");

  ASSERT_EQ(cap.runs.size(), 1u);
  EXPECT_EQ(cap.runs[0].skipped, benchmark::internal::SkippedWithError);
}

TEST_F(CodeAlignmentIntegrationTest,
       MultiThreadedPreLoopSkipSynchronizesBeforeTeardown) {
  // Thread 0 skips during setup and falls through to RunWithCodeAlignment,
  // then tears down shared state after RunWithCodeAlignment. Other threads
  // must NEVER observe destroyed state while running.
  std::atomic<bool> torn_down{false};
  std::atomic<int> saw_torn_down{0};
  benchmark::RegisterBenchmark(
      "BM_ThreadedPreLoopSkip",
      [&](benchmark::State& state) {
        if (state.thread_index() == 0) {
          state.SkipWithError("setup failed");
        }
        int acc = 0;
        benchmark::RunWithCodeAlignment<256, 16>(state, [&]() {
          for (auto _ : state) {
            if (torn_down.load(std::memory_order_acquire)) {
              ++saw_torn_down;
            }
            benchmark::DoNotOptimize(acc += 1);
          }
        });
        if (state.thread_index() == 0) {
          torn_down.store(true, std::memory_order_release);
        }
      })
      ->Iterations(256)
      ->Threads(4);

  CapturingReporter cap;
  benchmark::RunSpecifiedBenchmarks(&cap, "^BM_ThreadedPreLoopSkip(/|$)");

  ASSERT_EQ(cap.runs.size(), 1u);
  EXPECT_EQ(cap.runs[0].skipped, benchmark::internal::SkippedWithError);
  EXPECT_EQ(saw_torn_down.load(), 0);
}

TEST_F(CodeAlignmentIntegrationTest, MisuseDoubleCallOrAfterPlainLoopFails) {
  benchmark::RegisterBenchmark("BM_DoubleCall", [](benchmark::State& state) {
    int acc = 0;
    benchmark::RunWithCodeAlignment<256, 16>(state, [&]() {
      for (auto _ : state) {
        benchmark::DoNotOptimize(acc += 1);
      }
    });
    benchmark::RunWithCodeAlignment<256, 16>(state, [&]() {
      benchmark::DoNotOptimize(acc += 1);
    });
  })->Iterations(16);

  benchmark::RegisterBenchmark("BM_AfterPlainLoop", [](benchmark::State& state) {
    int acc = 0;
    for (auto _ : state) {
      benchmark::DoNotOptimize(acc += 1);
    }
    benchmark::RunWithCodeAlignment<256, 16>(state, [&]() {
      for (auto _ : state) {
        benchmark::DoNotOptimize(acc += 1);
      }
    });
  })->Iterations(16);

  CapturingReporter cap;
  benchmark::RunSpecifiedBenchmarks(&cap, "^(BM_DoubleCall|BM_AfterPlainLoop)(/|$)");

  ASSERT_EQ(cap.runs.size(), 2u);
  EXPECT_EQ(cap.runs[0].skipped, benchmark::internal::SkippedWithError);
  EXPECT_EQ(cap.runs[1].skipped, benchmark::internal::SkippedWithError);
}

TEST_F(CodeAlignmentIntegrationTest, MemoryAndProfilerManagersIntegrateCleanly) {
  struct OrderingMemoryManager : benchmark::MemoryManager {
    bool active = false;
    int start_calls = 0;
    int stop_calls = 0;
    int post_loop_dtor_while_active = 0;
    void Start() override {
      active = true;
      ++start_calls;
    }
    void Stop(Result& result) override {
      active = false;
      ++stop_calls;
      result.num_allocs = 7;
    }
  } mem_mgr;

  struct CountingProfilerManager : benchmark::ProfilerManager {
    int starts = 0;
    int stops = 0;
    void AfterSetupStart() override { ++starts; }
    void BeforeTeardownStop() override { ++stops; }
  } prof_mgr;

  struct DtorProbe {
    OrderingMemoryManager* mgr;
    ~DtorProbe() {
      if (mgr->active) {
        ++mgr->post_loop_dtor_while_active;
      }
    }
  };

  benchmark::RegisterMemoryManager(&mem_mgr);
  benchmark::RegisterProfilerManager(&prof_mgr);

  benchmark::RegisterCodeAlignedBenchmark<256, 16>(
      "BM_ManagersAligned",
      [&](benchmark::State& state) {
        DtorProbe probe{&mem_mgr};
        int acc = 0;
        for (auto _ : state) {
          benchmark::DoNotOptimize(acc += 1);
        }
      })
      ->Iterations(32);

  CapturingReporter cap;
  benchmark::RunSpecifiedBenchmarks(&cap, "^BM_ManagersAligned(/|$)");

  benchmark::RegisterMemoryManager(nullptr);
  benchmark::RegisterProfilerManager(nullptr);

  ASSERT_EQ(cap.runs.size(), 1u);
  EXPECT_EQ(cap.runs[0].skipped, benchmark::internal::NotSkipped);
  EXPECT_EQ(mem_mgr.start_calls, 1);
  EXPECT_EQ(mem_mgr.stop_calls, 1);
  // Post-loop local destructor inside the callable must run AFTER Stop().
  EXPECT_EQ(mem_mgr.post_loop_dtor_while_active, 0);
  EXPECT_EQ(cap.runs[0].memory_result.num_allocs, 7);
  EXPECT_EQ(prof_mgr.starts, 1);
  EXPECT_EQ(prof_mgr.stops, 1);
}

TEST_F(CodeAlignmentIntegrationTest, PinnedOffsetAndSeededSingleLayoutMode) {
  benchmark::RegisterBenchmark("BM_Pinned", [](benchmark::State& state) {
    int acc = 0;
    benchmark::RunWithCodeAlignment<256, 16>(state, [&]() {
      for (auto _ : state) {
        benchmark::DoNotOptimize(acc += 1);
      }
    });
  })->Iterations(32);

  benchmark::FLAGS_benchmark_code_alignment_offset = 48;
  {
    std::ostringstream json_out;
    benchmark::JSONReporter json_reporter;
    json_reporter.SetOutputStream(&json_out);
    benchmark::RunSpecifiedBenchmarks(&json_reporter, "^BM_Pinned(/|$)");
    EXPECT_NE(json_out.str().find("\"code_alignment_layouts\": 1"),
              std::string::npos)
        << json_out.str();
    EXPECT_NE(json_out.str().find("\"code_alignment_offset\": 48"),
              std::string::npos)
        << json_out.str();
  }

  // Unaligned offset (not a multiple of step=16) must fail loudly.
  benchmark::FLAGS_benchmark_code_alignment_offset = 12;
  {
    CapturingReporter cap;
    benchmark::RunSpecifiedBenchmarks(&cap, "^BM_Pinned(/|$)");
    ASSERT_EQ(cap.runs.size(), 1u);
    EXPECT_EQ(cap.runs[0].skipped, benchmark::internal::SkippedWithError);
  }

  // Out-of-range offset (>= 256) must fail loudly.
  benchmark::FLAGS_benchmark_code_alignment_offset = 256;
  {
    CapturingReporter cap;
    benchmark::RunSpecifiedBenchmarks(&cap, "^BM_Pinned(/|$)");
    ASSERT_EQ(cap.runs.size(), 1u);
    EXPECT_EQ(cap.runs[0].skipped, benchmark::internal::SkippedWithError);
  }

  // Deterministic seeded 1-layout-per-rep diagnostic mode covers all 16
  // distinct offsets across 16 repetitions and reproduces identically.
  benchmark::FLAGS_benchmark_code_alignment_offset = -1;
  benchmark::FLAGS_benchmark_code_alignment_layouts = 1;
  benchmark::FLAGS_benchmark_code_alignment_seed = 12345;
  benchmark::ClearRegisteredBenchmarks();
  benchmark::RegisterBenchmark("BM_Seeded16", [](benchmark::State& state) {
    int acc = 0;
    benchmark::RunWithCodeAlignment<256, 16>(state, [&]() {
      for (auto _ : state) {
        benchmark::DoNotOptimize(acc += 1);
      }
    });
  })
      ->Iterations(16)
      ->Repetitions(16);

  auto collect_offsets = []() {
    CapturingReporter cap;
    benchmark::RunSpecifiedBenchmarks(&cap, "^BM_Seeded16(/|$)");
    std::vector<int64_t> offsets;
    for (const auto& run : cap.runs) {
      if (run.run_type == BenchmarkReporter::Run::RT_Iteration) {
        EXPECT_EQ(run.code_alignment_layouts, 1);
        offsets.push_back(run.code_alignment_offset);
      }
    }
    return offsets;
  };
  const std::vector<int64_t> run1 = collect_offsets();
  const std::vector<int64_t> run2 = collect_offsets();
  EXPECT_EQ(run1.size(), 16u);
  EXPECT_EQ(run1, run2);
  std::set<int64_t> unique_offsets(run1.begin(), run1.end());
  EXPECT_EQ(unique_offsets.size(), 16u);
}

TEST_F(CodeAlignmentIntegrationTest, DryRunAndRandomInterleaving) {
  benchmark::RegisterCodeAlignedBenchmark<256, 16>(
      "BM_LambdaAlignedA",
      [](benchmark::State& state) {
        int acc = 0;
        for (auto _ : state) {
          benchmark::DoNotOptimize(acc += 1);
        }
      })
      ->Iterations(32)
      ->Repetitions(2);

  benchmark::RegisterBenchmark(
      "BM_RegularB",
      [](benchmark::State& state) {
        int acc = 0;
        for (auto _ : state) {
          benchmark::DoNotOptimize(acc += 1);
        }
      })
      ->Iterations(32)
      ->Repetitions(2);

  benchmark::FLAGS_benchmark_enable_random_interleaving = true;
  {
    std::ostringstream json_out;
    benchmark::JSONReporter json_reporter;
    json_reporter.SetOutputStream(&json_out);
    benchmark::RunSpecifiedBenchmarks(&json_reporter,
                                      "^(BM_LambdaAlignedA|BM_RegularB)(/|$)");
    EXPECT_NE(json_out.str().find("\"code_alignment_layouts\": 16"),
              std::string::npos);
  }

  benchmark::FLAGS_benchmark_dry_run = true;
  {
    CapturingReporter cap;
    benchmark::RunSpecifiedBenchmarks(&cap, "^BM_LambdaAlignedA(/|$)");
    ASSERT_EQ(cap.runs.size(), 1u);
    EXPECT_EQ(cap.runs[0].iterations, 1);
    EXPECT_EQ(cap.runs[0].code_alignment_layouts, 1);
  }
}

TEST_F(CodeAlignmentIntegrationTest,
       ForcedLayoutsExplicitBatchedRepetitionsAreUnique) {
  // Regression test: when --benchmark_code_alignment_layouts is forced on an
  // explicit-iteration batched benchmark where Iterations < forced * B,
  // Repetition 0 must keep unshuffled van der Corput prefix order so early
  // batch truncation advances cleanly without duplicating offsets across reps.
  benchmark::FLAGS_benchmark_code_alignment_layouts = 4;
  benchmark::FLAGS_benchmark_code_alignment_seed = 2;

  benchmark::RegisterBenchmark(
      "BM_ForcedExplicitBatched", [](benchmark::State& state) {
        int acc = 0;
        benchmark::RunWithCodeAlignment<256, 16>(
            state, [&]() BENCHMARK_LAMBDA_ALWAYS_INLINE {
              while (state.KeepRunningBatch(4)) {
                benchmark::DoNotOptimize(acc += 1);
              }
            });
      })
      ->Iterations(4)
      ->Repetitions(16);

  CapturingReporter cap;
  benchmark::RunSpecifiedBenchmarks(&cap, "^BM_ForcedExplicitBatched(/|$)");

  std::vector<int64_t> offsets;
  for (const auto& run : cap.runs) {
    if (run.run_type == BenchmarkReporter::Run::RT_Iteration) {
      EXPECT_EQ(run.skipped, benchmark::internal::NotSkipped);
      EXPECT_EQ(run.iterations, 4);
      EXPECT_EQ(run.code_alignment_layouts, 1);
      EXPECT_GE(run.code_alignment_offset, 0);
      offsets.push_back(run.code_alignment_offset);
    }
  }
  ASSERT_EQ(offsets.size(), 16u);
  std::set<int64_t> unique_offsets(offsets.begin(), offsets.end());
  EXPECT_EQ(unique_offsets.size(), 16u);
}

TEST_F(CodeAlignmentIntegrationTest,
       SlowdownDuringAcceptedPassFreezesConsistentReplayLayouts) {
  // Regression test: if probe timing (80ms) selects 8 layouts & 8 iterations,
  // and the accepted 8-layout pass runs slower (160ms/iter -> 1.28s >= 0.5s),
  // Repetition 0 accepts 8 layouts and freezes K=8 so Repetitions 1+ replay
  // the exact same 8 layouts (not 4) for the frozen 8 iterations.
  benchmark::RegisterBenchmark(
      "BM_SlowdownReplayConsistency", [](benchmark::State& state) {
        const double per_iter_sec = (state.max_iterations == 1) ? 0.08 : 0.16;
        int acc = 0;
        benchmark::RunWithCodeAlignment<256, 16>(
            state, [&]() BENCHMARK_LAMBDA_ALWAYS_INLINE {
              for (auto _ : state) {
                benchmark::DoNotOptimize(acc += 1);
                state.SetIterationTime(per_iter_sec);
              }
            });
      })
      ->UseManualTime()
      ->MinTime(0.5)
      ->Repetitions(3);

  CapturingReporter cap;
  benchmark::RunSpecifiedBenchmarks(&cap, "^BM_SlowdownReplayConsistency(/|$)");

  std::vector<BenchmarkReporter::Run> iter_runs;
  for (const auto& run : cap.runs) {
    if (run.run_type == BenchmarkReporter::Run::RT_Iteration) {
      iter_runs.push_back(run);
    }
  }
  ASSERT_EQ(iter_runs.size(), 3u);
  for (const auto& run : iter_runs) {
    EXPECT_EQ(run.skipped, benchmark::internal::NotSkipped);
    EXPECT_EQ(run.iterations, 8);
    EXPECT_EQ(run.code_alignment_layouts, 8);
  }
}

TEST_F(CodeAlignmentIntegrationTest,
       UnbalancedPauseTimingAcrossSegmentsStaysPaused) {
  // If user code calls PauseTiming() without a matching ResumeTiming(), later
  // segments must not unexpectedly re-start timing on single- or multi-threaded
  // runs.
  for (int threads : {1, 4}) {
    benchmark::ClearRegisteredBenchmarks();
    benchmark::RegisterBenchmark(
        "BM_PauseNoResume", [](benchmark::State& state) {
          int acc = 0;
          bool paused = false;
          benchmark::RunWithCodeAlignment<256, 16>(
              state, [&]() BENCHMARK_LAMBDA_ALWAYS_INLINE {
                for (auto _ : state) {
                  if (!paused) {
                    paused = true;
                    state.PauseTiming();
                  }
                  benchmark::DoNotOptimize(acc += 1);
                }
              });
        })
        ->Threads(threads)
        ->Iterations(32);

    CapturingReporter cap;
    benchmark::RunSpecifiedBenchmarks(&cap, "^BM_PauseNoResume(/|$)");
    ASSERT_EQ(cap.runs.size(), 1u);
    EXPECT_EQ(cap.runs[0].skipped, benchmark::internal::NotSkipped);
    EXPECT_EQ(cap.runs[0].iterations, 32 * threads);
    EXPECT_EQ(cap.runs[0].code_alignment_layouts, 16);
  }
}

TEST_F(CodeAlignmentIntegrationTest, NonAlignedBenchmarkOmitsAlignmentJsonFields) {
  benchmark::RegisterBenchmark("BM_Plain", [](benchmark::State& state) {
    int acc = 0;
    for (auto _ : state) {
      benchmark::DoNotOptimize(acc += 1);
    }
  })->Iterations(10);

  std::ostringstream json_out;
  benchmark::JSONReporter json_reporter;
  json_reporter.SetOutputStream(&json_out);
  benchmark::RunSpecifiedBenchmarks(&json_reporter, "^BM_Plain(/|$)");
  EXPECT_EQ(json_out.str().find("code_alignment"), std::string::npos)
      << json_out.str();
}

#else  // !BENCHMARK_ENABLE_CODE_ALIGNMENT

TEST_F(CodeAlignmentIntegrationTest,
       DisabledModeExecutesOnceAndDetectsMisuseAndPreLoopSkip) {
  int invocations = 0;
  benchmark::RegisterBenchmark(
      "BM_DisabledBasic", [&](benchmark::State& state) {
        int acc = 0;
        benchmark::RunWithCodeAlignment<256, 16>(
            state, [&]() BENCHMARK_LAMBDA_ALWAYS_INLINE {
              ++invocations;
              for (auto _ : state) {
                benchmark::DoNotOptimize(acc += 1);
              }
            });
      })
      ->Iterations(32);

  benchmark::RegisterBenchmark(
      "BM_DisabledDoubleCall", [](benchmark::State& state) {
        int acc = 0;
        auto loop = [&]() BENCHMARK_LAMBDA_ALWAYS_INLINE {
          for (auto _ : state) {
            benchmark::DoNotOptimize(acc += 1);
          }
        };
        benchmark::RunWithCodeAlignment<256, 16>(state, loop);
        benchmark::RunWithCodeAlignment<256, 16>(state, loop);
      })
      ->Iterations(16);

  benchmark::RegisterBenchmark(
      "BM_DisabledAfterPlainLoop", [](benchmark::State& state) {
        int acc = 0;
        for (auto _ : state) {
          benchmark::DoNotOptimize(acc += 1);
        }
        benchmark::RunWithCodeAlignment<256, 16>(
            state, [&]() BENCHMARK_LAMBDA_ALWAYS_INLINE {
              for (auto _ : state) {
                benchmark::DoNotOptimize(acc += 1);
              }
            });
      })
      ->Iterations(16);

  std::atomic<int> active_threads(0);
  std::atomic<int> post_loop_race(0);
  benchmark::RegisterBenchmark(
      "BM_DisabledPreLoopSkipMT", [&](benchmark::State& state) {
        if (state.thread_index() == 0) {
          state.SkipWithError("disabled pre-loop skip");
        }
        benchmark::RunWithCodeAlignment<256, 16>(
            state, [&]() BENCHMARK_LAMBDA_ALWAYS_INLINE {
              for (auto _ : state) {
                active_threads.fetch_add(1, std::memory_order_acq_rel);
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                active_threads.fetch_sub(1, std::memory_order_acq_rel);
              }
            });
        if (state.thread_index() == 0 &&
            active_threads.load(std::memory_order_acquire) != 0) {
          post_loop_race.fetch_add(1, std::memory_order_relaxed);
        }
      })
      ->Threads(4)
      ->Iterations(8);

  CapturingReporter cap;
  benchmark::RunSpecifiedBenchmarks(
      &cap,
      "^(BM_DisabledBasic|BM_DisabledDoubleCall|BM_DisabledAfterPlainLoop|"
      "BM_DisabledPreLoopSkipMT)(/|$)");

  ASSERT_EQ(cap.runs.size(), 4u);
  EXPECT_EQ(cap.runs[0].skipped, benchmark::internal::NotSkipped);
  EXPECT_EQ(cap.runs[0].iterations, 32);
  EXPECT_EQ(cap.runs[0].code_alignment_layouts, 0);
  EXPECT_EQ(cap.runs[0].code_alignment_offset,
            BenchmarkReporter::Run::no_code_alignment);
  EXPECT_EQ(invocations, 1);

  EXPECT_EQ(cap.runs[1].skipped, benchmark::internal::SkippedWithError);
  EXPECT_EQ(cap.runs[2].skipped, benchmark::internal::SkippedWithError);
  EXPECT_EQ(cap.runs[3].skipped, benchmark::internal::SkippedWithError);
  EXPECT_EQ(post_loop_race.load(), 0);
}

#endif  // BENCHMARK_ENABLE_CODE_ALIGNMENT

}  // namespace
