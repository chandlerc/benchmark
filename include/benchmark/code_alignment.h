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

#ifndef BENCHMARK_CODE_ALIGNMENT_H_
#define BENCHMARK_CODE_ALIGNMENT_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>

#include "benchmark/benchmark_api.h"
#include "benchmark/export.h"
#include "benchmark/macros.h"
#include "benchmark/state.h"
#include "benchmark/types.h"

// Default byte range across which timed benchmark loops are offset-padded.
// Must be a power of two <= 4096 (minimum OS page size, preserving alignment
// under page-granular ASLR) and divisible by BENCHMARK_CODE_ALIGNMENT_STEP.
#ifndef BENCHMARK_CODE_ALIGNMENT_RANGE
#define BENCHMARK_CODE_ALIGNMENT_RANGE 256
#endif

// Default byte step between successive padded loop copies, chosen to match
// the target's finest loop-header alignment granularity:
// - x86 / x86-64: 16 bytes (16 layouts across 256 bytes).
// - AArch64 / PowerPC64 / RISC-V: 4 bytes (64 layouts across 256 bytes;
//   LLVM/Clang does not align loop headers beyond 4 bytes on generic/Apple
//   AArch64 targets, and Step=4 also remains strictly uniform under coarser
//   power-of-two loop alignments such as GCC's 8-byte generic AArch64 align).
#ifndef BENCHMARK_CODE_ALIGNMENT_STEP
#if defined(__aarch64__) || defined(__powerpc64__) || defined(__ppc64__) || \
    defined(__riscv)
#define BENCHMARK_CODE_ALIGNMENT_STEP 4
#else
#define BENCHMARK_CODE_ALIGNMENT_STEP 16
#endif
#endif

// Internal capability check: compiler supports aligned functions and GNU inline
// assembly on a supported ISA.
#if (defined(__GNUC__) || defined(__clang__)) && !defined(__pnacl__) && \
    !defined(__EMSCRIPTEN__) &&                                         \
    (defined(__x86_64__) || defined(__i386__) || defined(__aarch64__) || \
     defined(__powerpc64__) || defined(__ppc64__) || defined(__riscv))
#define BENCHMARK_INTERNAL_CODE_ALIGNMENT_SUPPORTED 1
#else
#define BENCHMARK_INTERNAL_CODE_ALIGNMENT_SUPPORTED 0
#endif

// Enable multi-offset code alignment on supported compilers/ISAs whenever
// optimizations are enabled (including -Os/-Oz so size-optimized code under
// test keeps its -Os/-Oz codegen while the harness still sweeps code layouts;
// auto-disabled only in -O0 debug builds and on unsupported compilers/ISAs).
// Can be overridden to 0, or to 1 on supported compilers/ISAs, via
// -DBENCHMARK_ENABLE_CODE_ALIGNMENT.
#ifndef BENCHMARK_ENABLE_CODE_ALIGNMENT
#if BENCHMARK_INTERNAL_CODE_ALIGNMENT_SUPPORTED && defined(__OPTIMIZE__)
#define BENCHMARK_ENABLE_CODE_ALIGNMENT 1
#else
#define BENCHMARK_ENABLE_CODE_ALIGNMENT 0
#endif
#endif

// Prevent Clang's Machine Outliner (enabled at -Oz on AArch64 and by default on
// Apple Silicon) from collapsing repeated aligned loop copies back into shared
// outlined helpers, while keeping -Os/-Oz intact on the benchmarked code.
#if defined(__clang__) && defined(__has_attribute)
#if __has_attribute(no_outline)
#define BENCHMARK_INTERNAL_CODE_ALIGNMENT_NO_OUTLINE __attribute__((no_outline))
#endif
#endif
#ifndef BENCHMARK_INTERNAL_CODE_ALIGNMENT_NO_OUTLINE
#define BENCHMARK_INTERNAL_CODE_ALIGNMENT_NO_OUTLINE
#endif

#if BENCHMARK_ENABLE_CODE_ALIGNMENT && \
    !BENCHMARK_INTERNAL_CODE_ALIGNMENT_SUPPORTED
#error \
    "BENCHMARK_ENABLE_CODE_ALIGNMENT=1 is not supported on this compiler or target architecture."
#endif

#if BENCHMARK_ENABLE_CODE_ALIGNMENT
#define BENCHMARK_INTERNAL_CODE_ALIGNMENT_ENABLED 1
#else
#define BENCHMARK_INTERNAL_CODE_ALIGNMENT_ENABLED 0
#endif

namespace benchmark {

namespace internal {

constexpr std::size_t kDefaultCodeAlignmentRange =
    BENCHMARK_CODE_ALIGNMENT_RANGE;
constexpr std::size_t kDefaultCodeAlignmentStep =
    BENCHMARK_CODE_ALIGNMENT_STEP;

// Tag type encoding BENCHMARK_ENABLE_CODE_ALIGNMENT so mixed translation units
// compiled with different optimization flags (e.g. -O0 vs -O2) instantiate
// distinct internal symbols and cannot trigger ODR violations on external
// functor types.
template <int Enabled>
struct CodeAlignmentEnableTag {};

#if BENCHMARK_ENABLE_CODE_ALIGNMENT

struct CodeAlignmentRunGuard {
  State& state;
  explicit CodeAlignmentRunGuard(State& st) : state(st) {}
  ~CodeAlignmentRunGuard() { FinalizeCodeAlignmentRun(state); }
  CodeAlignmentRunGuard(const CodeAlignmentRunGuard&) = delete;
  CodeAlignmentRunGuard& operator=(const CodeAlignmentRunGuard&) = delete;
};

template <std::size_t... Is>
struct CodeAlignmentIndexSequence {};

template <typename Lhs, typename Rhs>
struct ConcatCodeAlignmentIndexSequence;

template <std::size_t... L, std::size_t... R>
struct ConcatCodeAlignmentIndexSequence<CodeAlignmentIndexSequence<L...>,
                                        CodeAlignmentIndexSequence<R...>> {
  typedef CodeAlignmentIndexSequence<L..., (sizeof...(L) + R)...> type;
};

template <std::size_t N>
struct MakeCodeAlignmentIndexSequence
    : ConcatCodeAlignmentIndexSequence<
          typename MakeCodeAlignmentIndexSequence<N / 2>::type,
          typename MakeCodeAlignmentIndexSequence<N - N / 2>::type> {};

template <>
struct MakeCodeAlignmentIndexSequence<0> {
  typedef CodeAlignmentIndexSequence<> type;
};

template <>
struct MakeCodeAlignmentIndexSequence<1> {
  typedef CodeAlignmentIndexSequence<0> type;
};

template <std::size_t Pad>
inline BENCHMARK_ALWAYS_INLINE void EmitCodeAlignmentPadding() {
  // Keep the inline assembly statement present even when Pad == 0 so the
  // compiler performs identical register allocation and scheduling for every
  // copy. The "memory" clobber prevents memory-dependent branches (such as
  // checking State) from being hoisted before the padding where branch
  // displacement relaxation (rel8 vs rel32) could shift offsets inconsistently.
  // `.rept 0` is valid in both GAS and LLVM MC and emits zero bytes while
  // working across all assembler versions (padding executes outside the paused
  // timer).
#if defined(__x86_64__) || defined(__i386__)
  __asm__ __volatile__(".rept %c0\n\tnop\n\t.endr" : : "i"(Pad) : "memory");
#elif defined(__aarch64__) || defined(__powerpc64__) || defined(__ppc64__)
  static_assert(Pad % 4 == 0, "Padding must be a multiple of 4 bytes.");
  __asm__ __volatile__(".rept %c0\n\tnop\n\t.endr"
                       :
                       : "i"(Pad / 4)
                       : "memory");
#elif defined(__riscv)
  static_assert(Pad % 4 == 0, "Padding must be a multiple of 4 bytes.");
  // Force uncompressed 4-byte `nop` even when the C (RVC) extension is on.
  __asm__ __volatile__(
      ".option push\n\t.option norvc\n\t.rept %c0\n\tnop\n\t.endr\n\t"
      ".option pop"
      :
      : "i"(Pad / 4)
      : "memory");
#else
#error "EmitCodeAlignmentPadding is unsupported on this architecture."
#endif
}

template <std::size_t Range, std::size_t Pad, typename LoopT>
BENCHMARK_NOINLINE BENCHMARK_ALIGNED(Range)
    BENCHMARK_INTERNAL_CODE_ALIGNMENT_NO_OUTLINE
    void RunLoopInCodeAlignment(LoopT& loop) {
  EmitCodeAlignmentPadding<Pad>();
  BENCHMARK_CALL_ALWAYS_INLINE loop();
}

template <std::size_t Range, std::size_t Step, typename LoopT,
          std::size_t... Is>
void DispatchCodeAlignment(std::size_t layout_index, LoopT& loop,
                           CodeAlignmentIndexSequence<Is...>) {
  typedef void (*LayoutFn)(LoopT&);
  static const LayoutFn kLayouts[sizeof...(Is)] = {
      &RunLoopInCodeAlignment<Range, Is * Step, LoopT>...};
  kLayouts[layout_index](loop);
}

template <std::size_t Range, std::size_t Step, typename LoopT>
void RunWithCodeAlignmentImpl(State& state, LoopT& loop,
                              CodeAlignmentEnableTag<1>) {
  static constexpr std::size_t kNumLayouts =
      (Step > 0 && Step <= Range) ? (Range / Step) : 1;
  std::size_t layout_indices[kNumLayouts];
  const std::size_t num_segments = PrepareCodeAlignmentRun(
      state, Range, Step, kNumLayouts, layout_indices);
  if (num_segments == 0) {
    return;
  }

  CodeAlignmentRunGuard guard(state);
  for (std::size_t seg = 0; seg < num_segments; ++seg) {
    const std::size_t layout_idx = layout_indices[seg];
    if (!BeginCodeAlignmentSegment(state, seg, num_segments,
                                   layout_idx * Step)) {
      break;
    }
    DispatchCodeAlignment<Range, Step, LoopT>(
        layout_idx, loop,
        typename MakeCodeAlignmentIndexSequence<kNumLayouts>::type());
    if (!EndCodeAlignmentSegment(state)) {
      break;
    }
  }
}

#else

template <std::size_t Range, std::size_t Step, typename LoopT>
void RunWithCodeAlignmentImpl(State& state, LoopT& loop,
                              CodeAlignmentEnableTag<0>) {
  if (!BeginDisabledCodeAlignmentRun(state)) {
    return;
  }
  loop();
}

#endif  // BENCHMARK_ENABLE_CODE_ALIGNMENT

}  // namespace internal

// Executes a benchmark's timed loop callable `loop` across multiple out-of-line
// code-aligned copies padded in `Step`-byte increments across `Range` bytes
// (aligned to `Range` bytes).
//
// Within the benchmark's time budget (`min_time`), Google Benchmark
// automatically adapts how many distinct layouts K <= (Range / Step) to run:
// - Fast-running benchmarks cover ALL (Range / Step) layouts evenly (16 on
//   x86-64, 64 on AArch64 with default settings) in a fresh random order.
// - Slow iterations or tight time budgets fall back to a randomly-seeded
//   power-of-two covering subset of layouts, advancing through disjoint subsets
//   across repetitions.
//
// `loop` must be an inlineable lambda or functor (not a function pointer or
// type-erased wrapper) and may be invoked up to (Range / Step) times to
// complete `state`'s requested iterations; keep one-time setup, cross-iteration
// accumulators, and post-loop counter reporting (e.g. SetBytesProcessed)
// outside `loop`.
//
// For portable inlining on GCC at -O2/-Og/-Os/-Oz (where GCC lacks Clang's
// call-site always_inline and may otherwise call one shared copy of
// moderate-sized loop lambdas), annotate lambdas with
// `[&]() BENCHMARK_LAMBDA_ALWAYS_INLINE { ... }` or use
// BENCHMARK_CODE_ALIGNED_F.
template <std::size_t Range = internal::kDefaultCodeAlignmentRange,
          std::size_t Step = internal::kDefaultCodeAlignmentStep,
          typename LoopT,
          int Enabled = BENCHMARK_INTERNAL_CODE_ALIGNMENT_ENABLED>
inline void RunWithCodeAlignment(State& state, LoopT&& loop) {
  static_assert(
      !std::is_pointer<typename std::decay<LoopT>::type>::value,
      "RunWithCodeAlignment requires a lambda or functor (not a function "
      "pointer/reference) so the timed loop can be inlined into every aligned "
      "copy.");
  static_assert(Range > 0 && (Range & (Range - 1)) == 0,
                "Code alignment range must be a power of two.");
  static_assert(Step > 0 && (Step & (Step - 1)) == 0,
                "Code alignment step must be a power of two.");
  static_assert(Step <= Range, "Code alignment step must not exceed range.");
  static_assert(Range <= 4096,
                "Code alignment range must not exceed 4096 bytes.");
#if defined(__aarch64__) || defined(__powerpc64__) || defined(__ppc64__) || \
    defined(__riscv)
  static_assert(Step % 4 == 0,
                "Code alignment step must be a multiple of 4 bytes on this "
                "architecture.");
#endif

  typedef typename std::remove_reference<LoopT>::type LoopType;
  internal::RunWithCodeAlignmentImpl<Range, Step, LoopType>(
      state, loop, internal::CodeAlignmentEnableTag<Enabled>());
}

namespace internal {

template <class Lambda, std::size_t AlignRange, std::size_t AlignStep,
          int Enabled = BENCHMARK_INTERNAL_CODE_ALIGNMENT_ENABLED>
class CodeAlignedLambdaBenchmark : public benchmark::Benchmark {
 public:
  void Run(State& st) override {
    struct LoopRunner {
      Lambda& fn;
      State& state;
      inline BENCHMARK_ALWAYS_INLINE void operator()() const {
        BENCHMARK_CALL_ALWAYS_INLINE fn(state);
      }
    };
    LoopRunner runner = {lambda_, st};
    ::benchmark::RunWithCodeAlignment<AlignRange, AlignStep>(st, runner);
  }

  template <class OLambda>
  CodeAlignedLambdaBenchmark(const std::string& name, OLambda&& lam)
      : Benchmark(name), lambda_(std::forward<OLambda>(lam)) {}

 private:
  CodeAlignedLambdaBenchmark(const CodeAlignedLambdaBenchmark&) = delete;
  Lambda lambda_;
};

}  // namespace internal

// Registers a lambda/functor benchmark whose body is automatically executed via
// RunWithCodeAlignment<Range, Step>. Best suited for benchmarks without heavy
// setup inside the lambda (or paired with Benchmark::Setup()). On GCC at
// -O2/-Og/-Os/-Oz, annotate the lambda with
// `[](benchmark::State& state) BENCHMARK_LAMBDA_ALWAYS_INLINE { ... }` so GCC
// inlines it into every aligned copy.
template <std::size_t Range = internal::kDefaultCodeAlignmentRange,
          std::size_t Step = internal::kDefaultCodeAlignmentStep,
          class Lambda,
          int Enabled = BENCHMARK_INTERNAL_CODE_ALIGNMENT_ENABLED>
inline Benchmark* RegisterCodeAlignedBenchmark(const std::string& name,
                                               Lambda&& fn) {
  static_assert(
      !std::is_pointer<typename std::decay<Lambda>::type>::value,
      "RegisterCodeAlignedBenchmark requires a lambda or functor (not a "
      "function pointer/reference); for regular functions, call "
      "benchmark::RunWithCodeAlignment inside the function body.");
  typedef internal::CodeAlignedLambdaBenchmark<
      typename std::decay<Lambda>::type, Range, Step, Enabled>
      BenchType;
  return internal::RegisterBenchmarkInternal(
      ::benchmark::internal::make_unique<BenchType>(name,
                                                    std::forward<Lambda>(fn)));
}

}  // namespace benchmark

#endif  // BENCHMARK_CODE_ALIGNMENT_H_
