// Copyright 2026 Google Inc. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef BENCHMARK_SRC_CODE_ALIGNMENT_H_
#define BENCHMARK_SRC_CODE_ALIGNMENT_H_

#include <cstddef>
#include <cstdint>

#include "benchmark/export.h"
#include "benchmark/state.h"
#include "benchmark/types.h"

namespace benchmark {
namespace internal {

struct CodeAlignmentStateAccess {
  static size_t range(const State& st) { return st.code_alignment_range(); }
  static size_t step(const State& st) { return st.code_alignment_step(); }
  static size_t layouts_executed(const State& st) {
    return st.code_alignment_layouts_executed();
  }
  static int64_t offset(const State& st) { return st.code_alignment_offset(); }
  static uint64_t seed(const State& st) { return st.code_alignment_seed_; }
};

// Minimum timed duration (in seconds) allocated to each layout segment when
// adaptively choosing how many layouts K fit within `min_time`.
constexpr double kMinTimePerCodeAlignmentLayout = 0.001;  // 1 ms

// Maximum number of covering layouts used during intermediate calibration
// ramp-up passes before switching to the full target layout count.
constexpr size_t kMaxCalibrationCodeAlignmentLayouts = 8;

struct CodeAlignmentRunConfig {
  size_t layouts_requested = 0;  // 0 = auto (choose up to L within iters)
  uint64_t seed = 0;
  size_t epoch_start = 0;
  size_t repetition_index = 0;
  bool force_single_layout = false;
};

// Reverses the low `bits` bits of `value`.
BENCHMARK_EXPORT size_t BitReverse(size_t value, unsigned bits);

// Returns the largest power of two <= `n` (or 1 if `n <= 1`).
BENCHMARK_EXPORT size_t FloorPowerOfTwo(size_t n);

// Populates `out_indices[0..count-1]` with a covering subset of `count`
// distinct layout indices in `[0, num_layouts)` (where `num_layouts` is a power
// of two), drawn from a randomly-shifted bit-reversal (van der Corput) sequence
// starting at `epoch_start`.
//
// The shift is held constant for a given `(seed, thread_id)`, so consecutive
// calls advancing `epoch_start` by `count` produce duplicate-free streams that
// visit every layout in `[0, num_layouts)` evenly (and pairwise-disjoint
// stratified grids for any power-of-two `count`). When `shuffle_order` is true,
// the `count` selected layouts are Fisher-Yates shuffled independently per
// `(seed, repetition_index, thread_id)`. Setting `shuffle_order` to false keeps
// shifted van der Corput prefix order so early truncation (e.g. explicit
// iterations with an unknown batch size) still yields a stratified prefix.
BENCHMARK_EXPORT void FillCoveringCodeAlignmentLayouts(
    size_t num_layouts, size_t count, size_t epoch_start,
    size_t repetition_index, int thread_id, uint64_t seed, size_t* out_indices,
    bool shuffle_order = true);

// Computes how many layouts K <= `num_layouts` to run within `time_budget`
// given the observed duration `time_per_batch` of one atomic iteration/batch.
// Respects explicit CLI overrides (`flag_layouts`, `flag_offset`).
BENCHMARK_EXPORT size_t ComputeTargetCodeAlignmentLayouts(
    double time_budget, double time_per_batch, size_t num_layouts,
    int32_t flag_layouts, int32_t flag_offset);

// Computes the covering subset size K_cal used during intermediate calibration
// ramp-up passes.
BENCHMARK_EXPORT size_t ComputeCalibrationCodeAlignmentLayouts(
    size_t target_layouts, IterationCount next_iters,
    IterationCount min_batch_iters);

// Selects an aligned multiple of `layouts * min_batch_iters` near
// `predicted_iters` (clamped to `max_iters`). Prefers rounding down to the
// largest multiple <= `predicted_iters` when that still satisfies
// `min_required_iters` and exceeds `min_exclusive_iters`, preventing the 1.4x
// prediction margin from nearly doubling run time on slow batches.
BENCHMARK_EXPORT IterationCount ChooseAlignedIterations(
    IterationCount predicted_iters, IterationCount min_required_iters,
    IterationCount min_exclusive_iters, size_t layouts,
    IterationCount min_batch_iters, IterationCount max_iters);

// Generates a 64-bit base seed for a BenchmarkRunner (deterministic if
// `--benchmark_code_alignment_seed` > 0, otherwise drawn from random_device).
BENCHMARK_EXPORT uint64_t MakeCodeAlignmentBaseSeed();

}  // namespace internal
}  // namespace benchmark

#endif  // BENCHMARK_SRC_CODE_ALIGNMENT_H_
