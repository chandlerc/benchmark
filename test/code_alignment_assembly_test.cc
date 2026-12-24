#include "benchmark/code_alignment.h"
#include "benchmark/state.h"
#include "benchmark/utils.h"

#ifdef __clang__
#pragma clang diagnostic ignored "-Wreturn-type"
#pragma clang diagnostic ignored "-Wmissing-prototypes"
#endif

// External linkage prevents GCC -O3 IPA-SRA/constprop from cloning or renaming
// RunLoopInCodeAlignment symbols. Note: tools/strip_asm.py strips assembler
// directives (such as .p2align and .rept), so this test checks that both Pad=0
// and Pad=16 out-of-line functions are emitted and inline the timed loop
// directly; actual runtime address alignment and distinctness modulo 256 are
// verified by code_alignment_runtime_test.cc.
struct CodeAlignmentAssemblyTestLoop {
  benchmark::State& state;
  int acc;

  inline BENCHMARK_ALWAYS_INLINE void operator()() {
    for (auto _ : state) {
      benchmark::DoNotOptimize(acc += 1);
    }
  }
};

// Use CHECK-DAG throughout because GCC and Clang emit template instantiations
// and `test_code_alignment_copies` in different top-level orders under
// -ftoplevel-reorder. Match IL[my] to support both LP64 (`unsigned long`) and
// LLP64 (`unsigned long long`) size_t mangling.
//
// CHECK-DAG: test_code_alignment_copies:
// CHECK-DAG: _ZN9benchmark8internal22RunLoopInCodeAlignmentIL{{[my]}}256EL{{[my]}}0E29CodeAlignmentAssemblyTestLoopEEvRT1_:
// CHECK-DAG: _ZN9benchmark8internal22RunLoopInCodeAlignmentIL{{[my]}}256EL{{[my]}}16E29CodeAlignmentAssemblyTestLoopEEvRT1_:
// Require two non-overlapping matches of StartKeepRunning and FinishKeepRunning
// to verify BOTH Pad=0 and Pad=16 copies inlined the timed loop.
// CHECK-DAG: {{call(q)?}} _ZN9benchmark5State16StartKeepRunningEv
// CHECK-DAG: {{call(q)?}} _ZN9benchmark5State16StartKeepRunningEv
// CHECK-DAG: {{(callq?|jmp)}} _ZN9benchmark5State17FinishKeepRunningEv
// CHECK-DAG: {{(callq?|jmp)}} _ZN9benchmark5State17FinishKeepRunningEv
extern "C" void test_code_alignment_copies(
    CodeAlignmentAssemblyTestLoop& loop) {
  benchmark::internal::RunLoopInCodeAlignment<256, 0>(loop);
  benchmark::internal::RunLoopInCodeAlignment<256, 16>(loop);
}
