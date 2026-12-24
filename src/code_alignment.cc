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

#include "code_alignment.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>

#include "benchmark/state.h"
#include "check.h"
#include "commandlineflags.h"
#include "string_util.h"
#include "thread_manager.h"
#include "thread_timer.h"

namespace benchmark {

BM_DECLARE_int32(benchmark_code_alignment_layouts);
BM_DECLARE_int32(benchmark_code_alignment_offset);
BM_DECLARE_int32(benchmark_code_alignment_seed);

namespace internal {
namespace {

// SplitMix64 step: fast, portable, deterministic across standard libraries.
uint64_t SplitMix64(uint64_t* state) {
  uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

// Unbiased uniform integer in [0, bound) using rejection sampling.
size_t UniformIndex(uint64_t* rng_state, size_t bound) {
  BM_CHECK_GT(bound, 0u);
  const uint64_t bound64 = static_cast<uint64_t>(bound);
  const uint64_t threshold = (0ULL - bound64) % bound64;
  for (;;) {
    const uint64_t r = SplitMix64(rng_state);
    if (r >= threshold) {
      return static_cast<size_t>(r % bound64);
    }
  }
}

unsigned Log2ExactPowerOfTwo(size_t n) {
  BM_CHECK(n > 0 && (n & (n - 1)) == 0);
  unsigned bits = 0;
  while (n > 1) {
    n >>= 1;
    ++bits;
  }
  return bits;
}

// Ordered, domain-separated mixing: non-commutative and non-cancelling for
// equal or swapped inputs (e.g. (rep, thread) vs (thread, rep)).
uint64_t MixSeed(uint64_t domain, uint64_t a, uint64_t b, uint64_t c) {
  uint64_t state = domain;
  state = SplitMix64(&state) ^ a;
  state = SplitMix64(&state) ^ b;
  state = SplitMix64(&state) ^ c;
  return SplitMix64(&state);
}

}  // namespace

size_t BitReverse(size_t value, unsigned bits) {
  size_t result = 0;
  for (unsigned i = 0; i < bits; ++i) {
    result = (result << 1) | (value & 1u);
    value >>= 1;
  }
  return result;
}

size_t FloorPowerOfTwo(size_t n) {
  if (n <= 1) {
    return 1;
  }
  size_t p = 1;
  while (p <= n / 2) {
    p <<= 1;
  }
  return p;
}

void FillCoveringCodeAlignmentLayouts(size_t num_layouts, size_t count,
                                      size_t epoch_start,
                                      size_t repetition_index, int thread_id,
                                      uint64_t seed, size_t* out_indices,
                                      bool shuffle_order) {
  BM_CHECK(num_layouts > 0 && (num_layouts & (num_layouts - 1)) == 0);
  BM_CHECK(count > 0 && count <= num_layouts);

  const unsigned bits = Log2ExactPowerOfTwo(num_layouts);
  const size_t mask = num_layouts - 1;

  // Hold the van der Corput shift constant for a given (seed, thread_id) so
  // advancing `epoch_start` by `count` across repetitions never introduces
  // duplicates on cycle wrap and covers all `num_layouts` layouts evenly.
  constexpr uint64_t kShiftDomain = 0x243f6a8885a308d3ULL;
  uint64_t shift_rng = MixSeed(kShiftDomain, seed,
                               static_cast<uint64_t>(thread_id) + 1u, 0u);
  const size_t shift = static_cast<size_t>(SplitMix64(&shift_rng)) & mask;

  for (size_t i = 0; i < count; ++i) {
    const size_t seq_idx = (epoch_start + i) & mask;
    out_indices[i] = (shift + BitReverse(seq_idx, bits)) & mask;
  }

  if (!shuffle_order) {
    return;
  }

  // Shuffle execution order independently per (repetition, thread) so temporal
  // or thermal drift cannot correlate with layout offset.
  constexpr uint64_t kOrderDomain = 0x13198a2e03707344ULL;
  uint64_t order_rng = MixSeed(kOrderDomain, seed,
                               static_cast<uint64_t>(repetition_index) + 1u,
                               static_cast<uint64_t>(thread_id) + 1u);
  for (size_t i = count; i > 1; --i) {
    const size_t j = UniformIndex(&order_rng, i);
    std::swap(out_indices[i - 1], out_indices[j]);
  }
}

size_t ComputeTargetCodeAlignmentLayouts(double time_budget,
                                         double time_per_batch,
                                         size_t num_layouts,
                                         int32_t flag_layouts,
                                         int32_t flag_offset) {
  if (num_layouts <= 1 || flag_offset >= 0) {
    return 1;
  }
  if (flag_layouts > 0) {
    return FloorPowerOfTwo(
        std::min<size_t>(static_cast<size_t>(flag_layouts), num_layouts));
  }
  if (!(time_budget > 0.0) || std::isnan(time_per_batch)) {
    return 1;
  }

  const double safe_batch_time = (time_per_batch > 1e-9) ? time_per_batch : 1e-9;
  const double max_by_floor =
      std::floor(time_budget / kMinTimePerCodeAlignmentLayout);
  const double max_by_iters =
      std::max(std::ceil(time_budget / safe_batch_time),
               std::floor(1.4 * time_budget / safe_batch_time));
  const double raw_max = std::min(max_by_floor, max_by_iters);
  if (!(raw_max >= 1.0)) {
    return 1;
  }
  const double clamped =
      (raw_max < static_cast<double>(num_layouts))
          ? raw_max
          : static_cast<double>(num_layouts);
  return FloorPowerOfTwo(static_cast<size_t>(clamped));
}

size_t ComputeCalibrationCodeAlignmentLayouts(size_t target_layouts,
                                              IterationCount next_iters,
                                              IterationCount min_batch_iters) {
  if (target_layouts <= 1 || next_iters <= 1) {
    return 1;
  }
  const IterationCount safe_batch =
      std::max<IterationCount>(1, min_batch_iters);
  const IterationCount max_batches = next_iters / safe_batch;
  if (max_batches <= 1) {
    return 1;
  }
  const size_t cap = std::min<size_t>(
      std::min<size_t>(target_layouts, kMaxCalibrationCodeAlignmentLayouts),
      static_cast<size_t>(std::min<IterationCount>(
          max_batches, static_cast<IterationCount>(target_layouts))));
  return FloorPowerOfTwo(cap);
}

IterationCount ChooseAlignedIterations(IterationCount predicted_iters,
                                       IterationCount min_required_iters,
                                       IterationCount min_exclusive_iters,
                                       size_t layouts,
                                       IterationCount min_batch_iters,
                                       IterationCount max_iters) {
  const IterationCount clamped_pred = std::min(predicted_iters, max_iters);
  if (layouts <= 1 || max_iters <= 0 ||
      static_cast<uint64_t>(layouts) > static_cast<uint64_t>(max_iters)) {
    return clamped_pred;
  }
  const IterationCount safe_batch =
      std::max<IterationCount>(1, min_batch_iters);
  const IterationCount layouts_ic = static_cast<IterationCount>(layouts);
  if (safe_batch > max_iters / layouts_ic) {
    return clamped_pred;
  }
  const IterationCount unit = layouts_ic * safe_batch;
  if (unit <= 1) {
    return clamped_pred;
  }

  const IterationCount remainder = clamped_pred % unit;
  if (remainder == 0) {
    return clamped_pred;
  }

  const IterationCount floor_mult = clamped_pred - remainder;
  // Prefer rounding down when the floor multiple already meets the minimum
  // iterations needed to clear min_time and strictly advances past the prior
  // calibration pass, avoiding the 1.4x margin nearly doubling slow batches.
  if (floor_mult >= min_required_iters && floor_mult > min_exclusive_iters) {
    return floor_mult;
  }

  const IterationCount delta = unit - remainder;
  if (clamped_pred > max_iters - delta) {
    return clamped_pred;
  }
  return clamped_pred + delta;
}

uint64_t MakeCodeAlignmentBaseSeed() {
  if (FLAGS_benchmark_code_alignment_seed > 0) {
    return static_cast<uint64_t>(FLAGS_benchmark_code_alignment_seed);
  }
  std::random_device rd;
  const uint64_t hi = static_cast<uint64_t>(rd());
  const uint64_t lo = static_cast<uint64_t>(rd());
  const uint64_t seed = (hi << 32) ^ lo;
  return seed == 0 ? 1u : seed;
}

size_t PrepareCodeAlignmentRun(State& state, size_t range, size_t step,
                               size_t num_layouts, size_t* out_layout_indices) {
  if (state.code_alignment_used_) {
    state.SkipWithError(
        "RunWithCodeAlignment() may only be called once per benchmark run.");
    return 0;
  }
  if (state.started_ || state.finished_) {
    state.SkipWithError(
        "RunWithCodeAlignment() cannot be called after the benchmark loop "
        "has already started.");
    return 0;
  }
  if (state.skipped()) {
    // Participate in the start/stop barriers just as a plain `for (auto _ :
    // state)` loop would when skipped before the loop, so this thread's
    // post-loop teardown cannot race with other threads still running.
    state.code_alignment_used_ = true;
    state.StartKeepRunning();
    state.FinishKeepRunning();
    return 0;
  }

  state.code_alignment_used_ = true;
  state.code_alignment_range_ = range;
  state.code_alignment_step_ = step;
  state.code_alignment_layouts_executed_ = 0;
  state.code_alignment_offset_ = -1;

  // Validate pinned offset flag if set.
  if (FLAGS_benchmark_code_alignment_offset >= 0) {
    const size_t pinned =
        static_cast<size_t>(FLAGS_benchmark_code_alignment_offset);
    if (pinned >= range || (pinned % step) != 0) {
      state.SkipWithError(StrFormat(
          "Invalid --benchmark_code_alignment_offset=%d for benchmark with "
          "range=%lu and step=%lu (must be in [0, %lu) and a multiple of %lu).",
          FLAGS_benchmark_code_alignment_offset,
          static_cast<unsigned long>(range), static_cast<unsigned long>(step),
          static_cast<unsigned long>(range), static_cast<unsigned long>(step)));
      return 0;
    }
    out_layout_indices[0] = pinned / step;
    state.in_code_alignment_segments_ = true;
    state.alignment_barrier_entered_ = false;
    state.code_alignment_paused_between_segments_ = false;
    state.total_segments_ = 1;
    state.current_segment_ = 0;
    return 1;
  }

  // Clamp max_iterations safely before casting to size_t (guards against
  // negative or zero max_iterations, e.g. malformed explicit iters).
  const IterationCount clamped_iters =
      std::max<IterationCount>(1, state.max_iterations);
  const size_t max_for_iters = static_cast<size_t>(std::min<IterationCount>(
      clamped_iters, static_cast<IterationCount>(num_layouts)));

  size_t count = 1;
  bool shuffle_order = true;
  if (state.code_alignment_force_single_layout_) {
    count = 1;
  } else if (state.code_alignment_layouts_requested_ > 0) {
    count = std::min(state.code_alignment_layouts_requested_, num_layouts);
  } else {
    // Explicit-iteration or standalone State where runner did not pre-specify K
    // (batch size unknown yet): keep shifted van der Corput prefix order even
    // when --benchmark_code_alignment_layouts is forced, so early batch
    // truncation still executes a stratified covering subset and advances
    // cleanly without duplicates across repetitions.
    if (FLAGS_benchmark_code_alignment_layouts > 0) {
      count = FloorPowerOfTwo(std::min<size_t>(
          static_cast<size_t>(FLAGS_benchmark_code_alignment_layouts),
          num_layouts));
    } else {
      count = FloorPowerOfTwo(max_for_iters);
    }
    shuffle_order = false;
  }

  count = std::max<size_t>(1, std::min(count, std::min(max_for_iters, num_layouts)));

  uint64_t seed = state.code_alignment_seed_;
  if (seed == 0) {
    if (state.manager_ != nullptr) {
      seed = state.manager_->GetOrInitCodeAlignmentSeed(
          0, &MakeCodeAlignmentBaseSeed);
    } else {
      seed = MakeCodeAlignmentBaseSeed();
    }
    state.code_alignment_seed_ = seed;
  }

  FillCoveringCodeAlignmentLayouts(num_layouts, count,
                                   state.code_alignment_epoch_start_,
                                   state.code_alignment_repetition_index_,
                                   state.thread_index_, seed,
                                   out_layout_indices, shuffle_order);

  state.in_code_alignment_segments_ = true;
  state.alignment_barrier_entered_ = false;
  state.code_alignment_paused_between_segments_ = false;
  state.total_segments_ = count;
  state.current_segment_ = 0;
  return count;
}

bool BeginCodeAlignmentSegment(State& state, size_t segment_index,
                               size_t total_segments, size_t layout_offset) {
  if (state.skipped()) {
    return false;
  }
  const IterationCount remaining =
      state.max_iterations - state.completed_segment_iterations_;
  if (remaining <= 0) {
    return false;
  }
  const IterationCount segs_left =
      static_cast<IterationCount>(total_segments - segment_index);
  // Dynamically divide remaining iterations across remaining segments so
  // batched loops (`KeepRunningBatch(B)`) cover all `total_segments` layouts
  // whenever `max_iterations >= total_segments * B` without overshooting.
  const IterationCount seg_iters =
      std::max<IterationCount>(1, remaining / segs_left);
  state.current_segment_ = segment_index;
  state.total_segments_ = total_segments;
  state.segment_iterations_ = seg_iters;
  state.total_iterations_ = 0;
  state.batch_leftover_ = 0;
  state.started_ = false;
  state.finished_ = false;
  state.code_alignment_offset_ = static_cast<int64_t>(layout_offset);
  return true;
}

bool EndCodeAlignmentSegment(State& state) {
  if (state.skipped()) {
    return false;
  }
  if (!state.started_ || !state.finished_) {
    // The loop never started or broke out early without finishing.
    return false;
  }
  const IterationCount seg_done =
      state.segment_iterations_ - state.total_iterations_ +
      state.batch_leftover_;
  state.completed_segment_iterations_ += seg_done;
  state.segment_iterations_ = 0;
  state.total_iterations_ = 0;
  state.batch_leftover_ = 0;
  ++state.code_alignment_layouts_executed_;
  return true;
}

void FinalizeCodeAlignmentRun(State& state) {
  state.in_code_alignment_segments_ = false;
  if (state.code_alignment_layouts_executed_ != 1) {
    state.code_alignment_offset_ = -1;
  }
  if (state.alignment_barrier_entered_) {
    if (!state.skipped()) {
      if (state.memory_manager_active_) {
        state.StopMemoryManager();
      }
      if (state.timer_ != nullptr && state.timer_->running()) {
        state.PauseTiming();
      }
    }
    state.alignment_barrier_entered_ = false;
    if (state.manager_ != nullptr) {
      state.manager_->StartStopBarrier();
    }
    if (state.profiler_manager_active_) {
      state.StopProfilerManager();
    }
  }
}

bool BeginDisabledCodeAlignmentRun(State& state) {
  if (state.code_alignment_used_) {
    state.SkipWithError(
        "RunWithCodeAlignment() may only be called once per benchmark run.");
    return false;
  }
  if (state.started_ || state.finished_) {
    state.SkipWithError(
        "RunWithCodeAlignment() cannot be called after the benchmark loop "
        "has already started.");
    return false;
  }
  state.code_alignment_used_ = true;
  // Note: when `state.skipped()` is already true, still return true so the
  // user's loop runs its StartKeepRunning/FinishKeepRunning barrier sequence
  // identically to a plain non-aligned benchmark.
  return true;
}

}  // namespace internal
}  // namespace benchmark
