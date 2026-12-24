#include "benchmark/benchmark.h"

#if defined(_MSC_VER)
#if _MSVC_LANG != 201402L
// MSVC, even in C++11 mode, dooes not claim to be in C++11 mode.
#error "Trying to compile C++11 test with wrong C++ standard"
#endif  //  _MSVC_LANG
#else   // Non-MSVC
#if __cplusplus != 201103L
#error "Trying to compile C++11 test with wrong C++ standard"
#endif  // Non-MSVC
#endif

namespace {

void BM_Cxx11CodeAlignment(benchmark::State& state) {
  int value = 0;
  benchmark::RunWithCodeAlignment(
      state, [&]() BENCHMARK_LAMBDA_ALWAYS_INLINE {
        for (auto _ : state) {
          benchmark::DoNotOptimize(value += 1);
        }
      });
}
BENCHMARK(BM_Cxx11CodeAlignment)->Iterations(16);

void BM_Cxx11CodeAlignmentMutable(benchmark::State& state) {
  int local = 0;
  benchmark::RunWithCodeAlignment(
      state, [&, local]() mutable BENCHMARK_LAMBDA_ALWAYS_INLINE {
        for (auto _ : state) {
          benchmark::DoNotOptimize(++local);
        }
      });
}
BENCHMARK(BM_Cxx11CodeAlignmentMutable)->Iterations(16);

class Cxx11AlignedFixture : public benchmark::Fixture {};

BENCHMARK_CODE_ALIGNED_F(Cxx11AlignedFixture, Loop)(benchmark::State& state) {
  int value = 0;
  for (auto _ : state) {
    benchmark::DoNotOptimize(value += 1);
  }
}

struct Cxx11RegisterAligned {
  Cxx11RegisterAligned() {
    benchmark::RegisterCodeAlignedBenchmark(
        "BM_Cxx11RegisterCodeAligned",
        [](benchmark::State& state) BENCHMARK_LAMBDA_ALWAYS_INLINE {
          int value = 0;
          for (auto _ : state) {
            benchmark::DoNotOptimize(value += 1);
          }
        })
        ->Iterations(16);
  }
} cxx11_register_aligned;

}  // namespace
