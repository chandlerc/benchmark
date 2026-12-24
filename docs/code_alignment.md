<a name="code-alignment" />

# Code Layout Alignment Sweeping

Small, hot microbenchmark loops that inline library code can vary significantly
in performance depending on where the loop's machine code lands in memory (due
to op-cache, BTB, branch-predictor, and fetch-window alignment effects). Because
unrelated changes elsewhere in a binary shift code addresses unpredictably,
measuring a loop at a single arbitrary alignment can conflate a real change with
accidental code layout.

`benchmark::RunWithCodeAlignment` compiles a benchmark's timed loop into
multiple out-of-line copies aligned to a power-of-two byte range (256 bytes by
default) and padded in fixed byte steps across that range, then distributes the
benchmark's timed execution evenly across those copies within its `min_time`
budget.

## Usage

### Loop-Scoped API (Recommended)

Wrap only the timed loop in `benchmark::RunWithCodeAlignment`. Keep one-time
setup, cross-iteration accumulators, and post-loop reporting (`SetBytesProcessed`,
user counters) outside the callable so setup runs once and is not duplicated
into every aligned copy:

```cpp
static void BM_TableLookup(benchmark::State& state) {
  auto table = BuildTable(state.range(0));  // Runs once; not duplicated.

  benchmark::RunWithCodeAlignment(state, [&]() BENCHMARK_LAMBDA_ALWAYS_INLINE {
    for (auto _ : state) {
      benchmark::DoNotOptimize(table.Contains(NextKey()));
    }
  });

  state.SetItemsProcessed(state.iterations());  // Uses cumulative iterations.
}
BENCHMARK(BM_TableLookup)->Range(64, 1 << 16);
```

No extra registration method is needed on `BENCHMARK(...)`; the runner discovers
code-alignment parameters automatically. You can also specify a custom
compile-time `<Range, Step>` pair (both powers of two, `Step <= Range <= 4096`):

```cpp
benchmark::RunWithCodeAlignment<1024, 16>(
    state, [&]() BENCHMARK_LAMBDA_ALWAYS_INLINE {
      for (auto _ : state) {
        ...
      }
    });
```

> **Callable contract:**
> - `loop` must be an inlineable lambda or functor (passing a function
>   pointer/reference is rejected at compile time; avoid type-erased wrappers
>   like `std::function`, which prevent inlining into each aligned copy).
> - Annotate lambdas with `BENCHMARK_LAMBDA_ALWAYS_INLINE` (placed after `()` /
>   `mutable`, e.g., `[&]() BENCHMARK_LAMBDA_ALWAYS_INLINE { ... }`). Clang 15+
>   enforces inlining automatically at the call site across `-O1`/`-O2`/`-O3`/
>   `-Os`/`-Oz`/`-Og`, but GCC lacks call-site `always_inline` and may otherwise
>   decline to inline even moderate-sized lambdas at `-O2`, `-Og`, `-Os`, or
>   `-Oz` (see [Compiler Inlining Notes](#compile-time-configuration--platform-notes)).
>   `BENCHMARK_LAMBDA_ALWAYS_INLINE` expands to empty on Clang and MSVC so it
>   stays portable across compilers.
> - `RunWithCodeAlignment` may invoke `loop` once per selected layout segment
>   (up to `Range / Step` times) to complete `state`'s requested iterations.
> - On single-threaded runs, both timer and performance-counter accumulation
>   pause between segments so layout dispatch and NOP padding are excluded from
>   measurements. On multi-threaded runs (`->Threads(T)`), per-thread timers
>   pause between segments while shared `PerfCountersMeasurement` stays active
>   across the run to avoid unsynchronized PMU start/stop contention.
> - Call `RunWithCodeAlignment` at most once per benchmark invocation, and do
>   not mix it with an earlier `for (auto _ : state)` / `KeepRunning()` loop on
>   the same `State`.

### Fixture and Lambda Helpers

For fixtures whose setup lives in `SetUp()`/`TearDown()`:

```cpp
BENCHMARK_CODE_ALIGNED_F(MyFixture, Lookup)(benchmark::State& state) {
  for (auto _ : state) {
    benchmark::DoNotOptimize(table_.Contains(NextKey()));
  }
}
```

(`BENCHMARK_DEFINE_CODE_ALIGNED_F` is also provided for separate definition and
`BENCHMARK_REGISTER_F` registration.)

For simple lambda benchmarks without heavy setup:

```cpp
benchmark::RegisterCodeAlignedBenchmark(
    "BM_Hash", [](benchmark::State& state) BENCHMARK_LAMBDA_ALWAYS_INLINE {
      uint64_t x = static_cast<uint64_t>(state.range(0));
      for (auto _ : state) {
        benchmark::DoNotOptimize(x = Hash(x));
      }
    });
```

Note that both `BENCHMARK_CODE_ALIGNED_F` and `RegisterCodeAlignedBenchmark`
re-enter their entire benchmark body up to `L` times per repetition (local
variables reset per segment; keep one-time setup in `SetUp()` or outside
`RunWithCodeAlignment`, and use `state.iterations()` for cumulative post-loop
counters).

## Layout Coverage Guarantees and Limits

### Default Layout Grid

| Target Architecture | Default `Range` | Default `Step` | Total Layouts (`L = Range / Step`) |
|---|---|---|---|
| x86 / x86-64 | 256 bytes | 16 bytes | **16** |
| AArch64, PowerPC64, RISC-V | 256 bytes | 4 bytes | **64** |
| Unsupported compilers/ISAs or `-O0` | — | — | **1** (no-op fallback) |

`Range` is capped at **4096 bytes** (the minimum OS page size) so that
`Range`-byte function alignment is preserved under page-granular ASLR. When the
compiler aligns loop headers to a coarser power of two dividing `Range` (e.g.,
GCC's 8-byte generic AArch64 `loop_align` or `-falign-loops=32` on x86-64),
stepping by `Step` still produces an exact uniform distribution over all
reachable aligned loop positions modulo `Range`.

### Fast-Running Benchmarks Get Perfect Coverage

Within a benchmark's `min_time` budget (default `0.5s`), Google Benchmark runs a
1-iteration probe to measure the atomic iteration (or `KeepRunningBatch`)
duration `t_batch` and chooses how many distinct layouts $K \le L$ to execute
within `min_time`.

**For timed runs (`min_time`), whenever iterations are fast enough that all $L$
layouts fit within the time budget, every single layout is covered with an equal
share of iterations** (all 16 on x86/x86-64, all 64 on AArch64) in a fresh
random permutation per repetition:

- With default `--benchmark_min_time=0.5s` (single-threaded):
  - **x86/x86-64 (`L = 16`)**: perfect coverage of all 16 layouts whenever a
    single iteration/batch takes $\lesssim 43.75\text{ ms}$ (~31 ms/layout for
    fast loops).
  - **AArch64 (`L = 64`)**: perfect coverage of all 64 layouts whenever a single
    iteration/batch takes $\lesssim 10.9\text{ ms}$ (~7.8 ms/layout for fast
    loops).
- Even with `--benchmark_min_time=0.1s` (single-threaded):
  - **x86/x86-64 (`L = 16`)**: perfect coverage of all 16 layouts for loops up
    to $\lesssim 8.75\text{ ms}$/batch (~6.25 ms/layout).
  - **AArch64 (`L = 64`)**: perfect coverage of all 64 layouts for loops up to
    $\lesssim 2.18\text{ ms}$/batch (~1.56 ms/layout).
- **With explicit iteration counts** (`--benchmark_min_time=<N>x` or
  `->Iterations(N)`): all $L$ layouts are covered whenever
  $N \ge L \cdot B_{\min}$ (where $B_{\min}$ is the `KeepRunningBatch` size, or
  `1` for non-batched loops). Iterations are distributed as evenly as possible
  (differing by at most 1 iteration/batch between layouts when $N$ is not a
  multiple of $L \cdot B_{\min}$). Repetition 0 keeps unshuffled shifted
  bit-reversal (van der Corput) prefix order so any early batch truncation
  remains stratified and disjoint across subsequent shuffled repetitions.

### Limits and Graceful Fallback for Slow Iterations or Tight Budgets

The number of layouts $K$ executed in a single repetition is heuristically
bounded by three limits, rounded down to the largest power of two $\le L$:

1. **Compiled layout count ($L = \text{Range} / \text{Step}$)**: at most 16 by
   default on x86/x86-64 and 64 on AArch64.
2. **Minimum per-layout time floor (1 ms per layout per thread)**:
   $K_{\text{floor}} = \lfloor (\text{min\_time} / \text{threads}) / 1\text{ ms} \rfloor$,
   ensuring each layout runs long enough to amortize instruction-cache/BTB
   warmup and timer pause/resume overhead (e.g., `--benchmark_min_time=0.02s` on
   AArch64 caps $K$ at `16` instead of `64`).
3. **Atomic iteration/batch budget**:
   $K_{\text{iters}} = \max(\lceil T / t_{\text{batch}} \rceil, \lfloor 1.4\, T / t_{\text{batch}} \rfloor)$,
   keeping slow iterations or large `KeepRunningBatch` calls close to `min_time`
   (e.g., an 80 ms batch in a 0.5 s budget runs $K = 8$ layouts at 1 batch each
   in ~0.64 s; a 400 ms iteration runs $K = 2$; an iteration already
   $\ge \text{min\_time}$ runs $K = 1$).

When $K < L$, Google Benchmark falls back to a **randomly-seeded, evenly
stratified covering subset** using a shifted bit-reversal (van der Corput)
sequence shuffled in execution order (e.g., $K = 16$ on AArch64 covers exactly
one offset per 16-byte window across 256 bytes; $K = 8$ covers one per 32-byte
window; $K = 4$ covers one per 64-byte cache line). When running with
`--benchmark_repetitions=R`, consecutive repetitions advance through
**disjoint** covering subsets so $L / K$ repetitions cover all $L$ layouts
(for aligned full cycles).

### Calibration and Multi-Threaded Runs

- **Calibration**: Intermediate iteration-count ramp-up passes run across a
  covering partial set of up to $\min(K_{\text{target}}, 8)$ layouts so
  iteration prediction reflects realistic multi-layout speed rather than a
  single outlier offset, and `K_target` is re-evaluated as calibration warms up
  so transient cold-start stalls do not lock `K` too low. The final measured
  pass runs at full $K_{\text{target}}$ (unless stopped early by a skip, the
  `kMaxIterations` ceiling, or the `5x min_time` real-time safeguard when
  `--benchmark_code_alignment_layouts` is not explicitly forced).
- **Multi-threaded benchmarks (`->Threads(T)`)**: Each thread independently
  seeds its own random covering sequence and sweeps through its layouts without
  synchronizing between layout transitions (preserving the standard start/stop
  barrier at run boundaries).

## Command Line Options & Environment Variables

- `--benchmark_code_alignment_layouts=<N>` (`BENCHMARK_CODE_ALIGNMENT_LAYOUTS`):
  Override the adaptive layout count per repetition (`0` = automatic within
  `min_time`, or a positive power of two; clamped to $L$). Useful for forcing
  `1` layout per repetition with `--benchmark_repetitions` to inspect
  per-layout variance, or forcing all $L$ layouts even on slow iterations.
- `--benchmark_code_alignment_offset=<bytes>` (`BENCHMARK_CODE_ALIGNMENT_OFFSET`):
  Pin execution to a single padding byte offset in `[0, Range)` (must be a
  multiple of `Step`; `-1` = unset). Note this specifies the injected NOP
  padding offset relative to the `Range`-aligned wrapper entry, not an absolute
  PC. Useful for profiling a specific layout with `perf` or reproducing a
  layout-sensitive slowdown.
- `--benchmark_code_alignment_seed=<seed>` (`BENCHMARK_CODE_ALIGNMENT_SEED`):
  Optional positive 32-bit integer seed for reproducible layout ordering
  (`0` = random).

## Compile-Time Configuration & Platform Notes

- `BENCHMARK_CODE_ALIGNMENT_RANGE` (default `256`) and
  `BENCHMARK_CODE_ALIGNMENT_STEP` (default `16` on x86/x86-64, `4` on
  AArch64/PowerPC64/RISC-V) override the library-wide defaults.
- `BENCHMARK_ENABLE_CODE_ALIGNMENT` defaults to `1` on optimized
  (`defined(__OPTIMIZE__)`, including `-Os`/`-Oz`) GCC/Clang builds targeting
  x86/x86-64, AArch64, PowerPC64, or RISC-V, and `0` in `-O0` debug builds or
  on MSVC/WebAssembly. Keeping it enabled under `-Os`/`-Oz` lets the benchmarked
  code retain `-Os`/`-Oz` code generation while the benchmark harness still
  sweeps code layouts across all `L` aligned copies. Pass
  `-DBENCHMARK_ENABLE_CODE_ALIGNMENT=0` to disable it in size-constrained or
  sanitizer builds, or `=1` on a supported compiler/ISA to force-enable it
  (forcing `=1` on an unsupported compiler/ISA produces a compile-time error).
- **Clang forced inlining and `-Os`/`-Oz`**: Clang 15+ enforces call-site
  `[[clang::always_inline]]` on the loop callable (and `__attribute__((no_outline))`
  on the aligned loop wrappers when supported), so all `L` aligned copies inline
  the loop body even under `-Os`/`-Oz` without altering `-Os`/`-Oz` inlining
  decisions inside the benchmarked code itself, and without letting the Machine
  Outliner (Apple Silicon, AArch64 `-Oz`) re-collapse the copies. On older Clang
  releases that lack `[[clang::always_inline]]` or `no_outline`, mark large
  functors/lambdas with `BENCHMARK_ALWAYS_INLINE` and pass `-mno-outline` if
  outlining is observed.
- **GCC inlining at `-O2`, `-Og`, `-Os`, and `-Oz`**: GCC lacks Clang's
  call-site `[[clang::always_inline]]` statement attribute. At `-O2`, `-Og`,
  `-Os`, and `-Oz`, GCC's IPA inliner frequently declines to inline even
  moderate-sized lambdas (such as `std::string` concatenation,
  `std::unordered_map` lookups, or multi-probe loops) across all `L` aligned
  copies. When that happens, all `L` padded wrappers silently call one shared
  out-of-line loop body while the JSON report still records
  `"code_alignment_layouts": L` (because the runtime only observes layout
  dispatches, not compiler inlining). Always annotate lambdas with
  `[&]() BENCHMARK_LAMBDA_ALWAYS_INLINE { ... }` (which expands to
  `__attribute__((always_inline))` on GCC and empty on Clang/MSVC), use
  `BENCHMARK_CODE_ALIGNED_F` (which applies `BENCHMARK_ALWAYS_INLINE`
  automatically), or disable code alignment with
  `-DBENCHMARK_ENABLE_CODE_ALIGNMENT=0`.
- Console output is unchanged (specific offsets are omitted). JSON output adds
  `"code_alignment_layouts"` (maximum per-thread layouts executed) on iteration
  records of code-aligned benchmarks, and `"code_alignment_offset"` (padding
  byte offset) only when executing a single layout where all threads share the
  same offset (e.g., single-threaded `K = 1` or pinned via
  `--benchmark_code_alignment_offset`).
