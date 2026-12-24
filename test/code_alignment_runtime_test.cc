#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <string>

#include "benchmark/benchmark.h"

namespace {

#if BENCHMARK_ENABLE_CODE_ALIGNMENT && \
    (defined(__x86_64__) || defined(__aarch64__))

inline BENCHMARK_ALWAYS_INLINE std::uintptr_t CurrentPC() {
  std::uintptr_t pc = 0;
#if defined(__x86_64__)
  __asm__ __volatile__("lea (%%rip), %0" : "=r"(pc));
#elif defined(__aarch64__)
  __asm__ __volatile__("adr %0, ." : "=r"(pc));
#endif
  return pc;
}

constexpr std::size_t kTestRange = 256;
constexpr std::size_t kTestStep = benchmark::internal::kDefaultCodeAlignmentStep;
constexpr std::size_t kExpectedLayouts = kTestRange / kTestStep;

struct RecordedPCs {
  std::set<std::uintptr_t> full_pcs;
};

BENCHMARK_NOINLINE void RecordPC(RecordedPCs& recorded, std::uintptr_t pc) {
  recorded.full_pcs.insert(pc);
}

RecordedPCs g_loop_pcs;
RecordedPCs g_fixture_pcs;
RecordedPCs g_lambda_pcs;
RecordedPCs g_moderate_loop_pcs;
RecordedPCs g_moderate_fixture_pcs;
RecordedPCs g_moderate_lambda_pcs;
RecordedPCs g_moderate_functor_pcs;
int g_loop_setup_calls = 0;
int g_fixture_setup_calls = 0;

void BM_RuntimePCLoop(benchmark::State& state) {
  ++g_loop_setup_calls;
  int acc = 0;
  benchmark::RunWithCodeAlignment<kTestRange, kTestStep>(
      state, [&]() BENCHMARK_LAMBDA_ALWAYS_INLINE {
        std::uintptr_t loop_pc = 0;
        for (auto _ : state) {
          // Sample unconditionally inside the hot loop so the compiler cannot
          // peel a first-iteration branch before the hot backedge.
          loop_pc = CurrentPC();
          benchmark::DoNotOptimize(acc += 1);
        }
        RecordPC(g_loop_pcs, loop_pc);
      });
}
BENCHMARK(BM_RuntimePCLoop)->Iterations(kExpectedLayouts * 4);

// Moderate loop body (non-SSO std::string concatenation) that GCC -O2 declines
// to inline across 16 copies without BENCHMARK_LAMBDA_ALWAYS_INLINE.
void BM_RuntimePCModerateLoop(benchmark::State& state) {
  std::string base = "code_alignment_moderate_payload_avoiding_sso_0123456789";
  benchmark::RunWithCodeAlignment<kTestRange, kTestStep>(
      state, [&]() BENCHMARK_LAMBDA_ALWAYS_INLINE {
        std::uintptr_t loop_pc = 0;
        for (auto _ : state) {
          loop_pc = CurrentPC();
          std::string combined = base + ", " + base;
          benchmark::DoNotOptimize(combined);
        }
        RecordPC(g_moderate_loop_pcs, loop_pc);
      });
}
BENCHMARK(BM_RuntimePCModerateLoop)->Iterations(kExpectedLayouts * 4);

// Non-lambda functor with a moderate body. On Clang, operator() intentionally
// omits always_inline to verify call-site BENCHMARK_CALL_ALWAYS_INLINE forces
// inlining across -O2/-O3/-Os/-Oz; on GCC, BENCHMARK_LAMBDA_ALWAYS_INLINE
// marks operator() always_inline.
struct ModerateFunctorLoop {
  benchmark::State& state;
  const std::string& base;

  void operator()() const BENCHMARK_LAMBDA_ALWAYS_INLINE {
    std::uintptr_t loop_pc = 0;
    for (auto _ : state) {
      loop_pc = CurrentPC();
      std::string combined = base + ", " + base;
      benchmark::DoNotOptimize(combined);
    }
    RecordPC(g_moderate_functor_pcs, loop_pc);
  }
};

void BM_RuntimePCModerateFunctor(benchmark::State& state) {
  std::string base = "code_alignment_moderate_payload_avoiding_sso_0123456789";
  ModerateFunctorLoop functor{state, base};
  benchmark::RunWithCodeAlignment<kTestRange, kTestStep>(state, functor);
}
BENCHMARK(BM_RuntimePCModerateFunctor)->Iterations(kExpectedLayouts * 4);

class RuntimePCFixture : public benchmark::Fixture {
 public:
  void SetUp(const benchmark::State&) override { ++g_fixture_setup_calls; }

 protected:
  std::string base_ = "code_alignment_moderate_payload_avoiding_sso_0123456789";
};

BENCHMARK_DEFINE_CODE_ALIGNED_F(RuntimePCFixture, PC)(benchmark::State& state) {
  int acc = 0;
  std::uintptr_t loop_pc = 0;
  for (auto _ : state) {
    loop_pc = CurrentPC();
    benchmark::DoNotOptimize(acc += 1);
  }
  RecordPC(g_fixture_pcs, loop_pc);
}
BENCHMARK_REGISTER_F(RuntimePCFixture, PC)->Iterations(kExpectedLayouts * 4);

BENCHMARK_DEFINE_CODE_ALIGNED_F(RuntimePCFixture, Moderate)
(benchmark::State& state) {
  std::uintptr_t loop_pc = 0;
  for (auto _ : state) {
    loop_pc = CurrentPC();
    std::string combined = base_ + ", " + base_;
    benchmark::DoNotOptimize(combined);
  }
  RecordPC(g_moderate_fixture_pcs, loop_pc);
}
BENCHMARK_REGISTER_F(RuntimePCFixture, Moderate)
    ->Iterations(kExpectedLayouts * 4);

void VerifyUniformPCs(const char* label, const RecordedPCs& recorded) {
  // 1. Every layout copy must have its own distinct full instruction address
  //    (proves inlining succeeded and copies were not folded or outlined).
  if (recorded.full_pcs.size() != kExpectedLayouts) {
    std::fprintf(stderr,
                 "%s: expected %lu distinct full loop PCs, observed %lu\n",
                 label, static_cast<unsigned long>(kExpectedLayouts),
                 static_cast<unsigned long>(recorded.full_pcs.size()));
    std::exit(1);
  }

  // 2. Build histogram of offsets modulo kTestRange. Under compilers/tunings
  //    with coarser power-of-two loop alignment (e.g., GCC generic AArch64
  //    8-byte loop_align or x86-64 -falign-loops=32), copies uniformly collapse
  //    into kTestRange / stride evenly spaced buckets of equal multiplicity
  //    stride / kTestStep.
  std::map<std::uintptr_t, std::size_t> hist;
  for (std::uintptr_t pc : recorded.full_pcs) {
    ++hist[pc % kTestRange];
  }

  const std::size_t num_buckets = hist.size();
  if (num_buckets == 0 || (kTestRange % num_buckets) != 0) {
    std::fprintf(stderr,
                 "%s: unexpected bucket count %lu for range %lu\n", label,
                 static_cast<unsigned long>(num_buckets),
                 static_cast<unsigned long>(kTestRange));
    std::exit(1);
  }

  const std::size_t stride = kTestRange / num_buckets;
  const bool stride_is_pow2 = stride > 0 && (stride & (stride - 1)) == 0;
  if (!stride_is_pow2 || stride < kTestStep || stride > 32) {
    std::fprintf(stderr,
                 "%s: observed effective offset stride %lu outside power-of-2 "
                 "range [%lu, 32]\n",
                 label, static_cast<unsigned long>(stride),
                 static_cast<unsigned long>(kTestStep));
    std::exit(1);
  }

  const std::size_t expected_mult = stride / kTestStep;
  std::uintptr_t prev_offset = 0;
  bool first = true;
  for (const auto& kv : hist) {
    if (kv.second != expected_mult) {
      std::fprintf(stderr,
                   "%s: bucket offset %lu has multiplicity %lu, expected %lu\n",
                   label, static_cast<unsigned long>(kv.first),
                   static_cast<unsigned long>(kv.second),
                   static_cast<unsigned long>(expected_mult));
      std::exit(1);
    }
    if (!first && (kv.first - prev_offset) != stride) {
      std::fprintf(stderr,
                   "%s: non-uniform gap %lu between offsets %lu and %lu "
                   "(expected stride %lu)\n",
                   label, static_cast<unsigned long>(kv.first - prev_offset),
                   static_cast<unsigned long>(prev_offset),
                   static_cast<unsigned long>(kv.first),
                   static_cast<unsigned long>(stride));
      std::exit(1);
    }
    prev_offset = kv.first;
    first = false;
  }
}

#endif

}  // namespace

int main(int argc, char** argv) {
  benchmark::Initialize(&argc, argv);
#if BENCHMARK_ENABLE_CODE_ALIGNMENT && \
    (defined(__x86_64__) || defined(__aarch64__))
  benchmark::RegisterCodeAlignedBenchmark<kTestRange, kTestStep>(
      "BM_RuntimePCLambda",
      [](benchmark::State& state) BENCHMARK_LAMBDA_ALWAYS_INLINE {
        int acc = 0;
        std::uintptr_t loop_pc = 0;
        for (auto _ : state) {
          loop_pc = CurrentPC();
          benchmark::DoNotOptimize(acc += 1);
        }
        RecordPC(g_lambda_pcs, loop_pc);
      })
      ->Iterations(kExpectedLayouts * 4);

  benchmark::RegisterCodeAlignedBenchmark<kTestRange, kTestStep>(
      "BM_RuntimePCModerateLambda",
      [](benchmark::State& state) BENCHMARK_LAMBDA_ALWAYS_INLINE {
        std::string base =
            "code_alignment_moderate_payload_avoiding_sso_0123456789";
        std::uintptr_t loop_pc = 0;
        for (auto _ : state) {
          loop_pc = CurrentPC();
          std::string combined = base + ", " + base;
          benchmark::DoNotOptimize(combined);
        }
        RecordPC(g_moderate_lambda_pcs, loop_pc);
      })
      ->Iterations(kExpectedLayouts * 4);

  benchmark::RunSpecifiedBenchmarks(
      "^(BM_RuntimePCLoop|BM_RuntimePCModerateLoop|"
      "BM_RuntimePCModerateFunctor|RuntimePCFixture/PC|"
      "RuntimePCFixture/Moderate|BM_RuntimePCLambda|"
      "BM_RuntimePCModerateLambda)(/|$)");

  VerifyUniformPCs("RunWithCodeAlignment", g_loop_pcs);
  VerifyUniformPCs("RunWithCodeAlignment(moderate)", g_moderate_loop_pcs);
  VerifyUniformPCs("RunWithCodeAlignment(functor)", g_moderate_functor_pcs);
  VerifyUniformPCs("BENCHMARK_DEFINE_CODE_ALIGNED_F", g_fixture_pcs);
  VerifyUniformPCs("BENCHMARK_DEFINE_CODE_ALIGNED_F(moderate)",
                   g_moderate_fixture_pcs);
  VerifyUniformPCs("RegisterCodeAlignedBenchmark", g_lambda_pcs);
  VerifyUniformPCs("RegisterCodeAlignedBenchmark(moderate)",
                   g_moderate_lambda_pcs);

  // Setup must run once per benchmark for explicit Iterations(...), NOT once
  // per layout copy.
  if (g_loop_setup_calls != 1) {
    std::fprintf(stderr, "Expected BM_RuntimePCLoop setup once, got %d\n",
                 g_loop_setup_calls);
    return 1;
  }
  if (g_fixture_setup_calls != 2) {
    std::fprintf(stderr,
                 "Expected RuntimePCFixture::SetUp once per fixture benchmark "
                 "(2 total), got %d\n",
                 g_fixture_setup_calls);
    return 1;
  }
#else
  benchmark::RunSpecifiedBenchmarks();
#endif
  benchmark::Shutdown();
  return 0;
}
