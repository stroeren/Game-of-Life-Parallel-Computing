# Step 4: OpenMP

`src/omp/omp.cpp`, impls `omp_byte`, `omp_bitpack`, `omp_simd` (`omp_simd` only with AVX2).

> **Status: built, tested and measured on the course testbed** (Intel Core Ultra 7 265K,
> GCC 13.3, see docs/hardware.md). All 91 ctest tests pass, and every sweep point's checksum
> matched the byte baseline. "Why static and dynamic perform as they do" below is the
> prediction written before any measurement; "What the testbed showed" compares it with the
> results, and "Results" has the numbers.

## Design

- **The existing kernels, not copies.** Each generation is one `#pragma omp for` over the
  rows, and each iteration calls the kernel's row-range function for its row:
  `gol::byte::step_rows`, `gol::bitpack::step_rows` or `gol::simd::step_rows_avx2`. A
  kernel reads only `in` and writes only its own rows of `out`, so the rows of one
  generation are independent.
- **One parallel region for all generations.** Threads are created once per `run()`. Each
  generation costs one barrier, the implicit one at the end of the `omp for`, and no
  fork/join. Each thread swaps its private copies of the `in`/`out` pointers after the
  barrier.
- **Schedule from the environment.** The loop is `schedule(runtime)`, so
  `OMP_SCHEDULE=static | dynamic,<c> | guided` picks the schedule without a rebuild. When
  `OMP_SCHEDULE` is unset the backend sets `static` itself, because libgomp's default for
  `schedule(runtime)` is `dynamic,1`, the worst choice here. The schedule is not in the CSV
  row (the contract fixes its columns), so `bench/omp_sweep.sh` records it in its own
  columns.
- **Buffers.** Two buffers, 64-byte aligned and uninitialized at allocation. Rows are whole
  cache lines (byte: N bytes; bit-packed: N/8 bytes for N >= 512), so threads writing
  neighboring rows never share a line. Without the alignment, the 16-byte-aligned base that
  glibc returns for large allocations would put a shared line at every block or chunk
  boundary.
- **First touch.** `load` fills both buffers with a parallel loop that has the same shape
  and schedule as the generation loop. Under `static`, the thread that later computes rows
  [a, b) is the one that first writes their pages, so on a multi-node machine those pages
  are placed on its NUMA node. `GOL_OMP_FIRST_TOUCH=0` fills them from the main thread
  instead, which puts every page on node 0.

## The sweep

```
bench/omp_sweep.sh                         # all omp_* impls, N = 1024 4096 16384
bench/summarize_omp.py                     # speedup, efficiency, % of STREAM per point
FIRST_TOUCH="1 0" bench/omp_sweep.sh       # multi-NUMA machines only: first-touch comparison
```

- Schedules: `static`, `dynamic,1`, `dynamic,16` (`CHUNKS` overrides the chunk sizes) and
  `guided`.
- Threads: 1, 2, 4, ... up to `nproc`. Every point runs with
  `OMP_PROC_BIND=close OMP_PLACES=cores`.
- Each point is one `bench/run.sh` call: a checksum check against byte, gens chosen for at
  least 1 s, and the median of 5 runs. Results go to `bench/results/omp/<host>.csv`.
- With `OMP_PLACES=cores`, a place is a physical core. Beyond the core count (16 threads on
  an 8-core/16-thread CPU), `close` puts two threads on each core's place, so the top point
  measures SMT.
- The testbed has no SMT but is hybrid: `lscpu -e=CPU,CORE,MAXMHZ` lists CPUs 0-7 as
  performance cores (5.4-5.5 GHz) and CPUs 8-19 as efficiency cores (4.6 GHz). With
  `close`, 1-8 threads run on P-cores only, 16 threads are 8 P + 8 E, and 20 threads use
  every core.

## Why static and dynamic perform as they do

The work per row is uniform. Every row has the same number of cells or words, and the
kernels are branch-free in the cell state: the byte kernel's sum and the bit-sliced adder
tree execute the same instructions whatever the cells hold. Static scheduling therefore
already balances the load. Thread t gets one contiguous block of about N/T rows, and the
blocks differ by at most one row. Dynamic scheduling cannot improve the balance. It only
adds costs:

1. **Scheduling overhead.** Every chunk is an atomic fetch-and-add on a counter that all
   threads share. Its cache line bounces between cores, at tens to a few hundred ns per grab
   under contention. Compare that with the work in one row: one bit-packed row at N=1024 is
   16 words, and at the single-thread simd rate on the dev laptop (about 2.5e10 cells/s)
   that is about 40 ns. So `dynamic,1` on `omp_simd` at N=1024 could spend as long fetching
   rows as computing them, and may not beat one thread. Larger chunks (`dynamic,16`) and
   larger N (more work per row) shrink this cost.
2. **Lost locality inside a generation.** Row r needs rows r-1, r and r+1. With a static
   block, a thread loads each input row into its own L1/L2 once and uses it for three
   consecutive output rows. With `dynamic,1`, consecutive rows go to different threads, so
   each input row is pulled into up to three cores' caches, which can triple the read
   traffic from the shared L3 or DRAM.
3. **Lost locality across generations.** Under static, thread t computes the same rows in
   every generation. When a thread's share of both buffers fits in its private L2 (about
   1 MiB per core on Zen 5 and Alder Lake P-cores), the next generation reads its input
   from L2. With N=1024 and 8 threads, `omp_byte` has 2 x 128 KiB per thread and
   `omp_bitpack` 2 x 16 KiB. Dynamic and guided hand out different rows each generation,
   so the input usually sits in another core's cache.
4. **guided** grabs few, large chunks at first (about remaining/T), so its overhead is
   small, but it still loses (3). It should land between static and dynamic.

Expected order: `static` >= `guided` > `dynamic,16` > `dynamic,1`. The gap should be
largest where the work per row is smallest: small N and the fastest kernel, `omp_simd`.
It should shrink at N=16384 for `omp_byte`, which becomes DRAM-bound (2 x 256 MiB of
grid), so all schedules wait on the same memory bandwidth. Dynamic scheduling only pays
off when work per iteration varies, for example a sparse-grid kernel that skips empty
words. None of the kernels here does that.

Other expectations to check:

- **Scaling with threads.** `omp_bitpack` is compute-bound (step 2 runs flat across N on
  one core), so it should scale close to linearly up to the core count. `omp_simd` scales
  until it hits the cache or DRAM bandwidth of the level its grid lives in. `omp_byte`
  moves 8x more bytes per cell, so at N=16384 it should saturate near STREAM Triad well
  before all cores are busy.
- **Where the grid lives.** STREAM measures DRAM, so a grid that stays cache-resident can
  show more than 100% of STREAM. On a Ryzen 7 9800X3D (96 MiB L3), both buffers fit in L3
  for `omp_byte` up to N=4096 (2 x 16 MiB) and for `omp_bitpack`/`omp_simd` even at
  N=16384 (2 x 32 MiB). The DRAM-bound case is `omp_byte` at N=16384.
- **Barrier cost.** One barrier per generation (about 1 us) is visible only when a
  generation is short: `omp_simd` at N=1024 takes tens of microseconds per generation on
  one core.

### What the testbed showed

Measured with `bench/omp_sweep.sh` (bit-packed and SIMD at N = 1024, 4096, 16384, plus
`omp_simd` at N = 32768); speedups are against one thread with the same schedule.

- **Up to 8 threads (all P-cores) the prediction holds.** Static, guided and `dynamic,16`
  scale almost linearly and within a few percent of each other: at N = 16384, static gives
  8.08x for `omp_byte` and 7.44x for `omp_bitpack`, guided 7.92x for `omp_bitpack`.
- **`dynamic,1` is worst where rows are cheapest, as predicted.** `omp_simd` at N = 1024 runs
  at 0.42x on 2 threads, slower than one thread. `omp_byte` rows hold 64x more work and lose
  much less.
- **Beyond 8 threads the prediction fails, because of the hybrid CPU.** Threads 9-20 run on
  E-cores. Static (and guided, whose first chunks are about N/T rows) gives every thread the
  same rows, so the P-cores wait for the E-cores at the barrier every generation.
  `dynamic,16` lets fast cores take more chunks and keeps scaling:

  | `omp_bitpack`, N = 16384 | 1 | 2 | 4 | 8 | 16 | 20 |
  |---|---:|---:|---:|---:|---:|---:|
  | static | 1.00x | 1.99x | 3.94x | 7.44x | 1.29x | 1.55x |
  | guided | 1.00x | 1.99x | 3.97x | 7.92x | 1.32x | 1.59x |
  | dynamic,16 | 1.00x | 1.93x | 3.88x | 7.60x | 7.79x | 6.78x |
  | dynamic,1 | 1.00x | 1.75x | 3.20x | 5.89x | 6.28x | 5.85x |

  The drop under static is larger than the 4.6 vs 5.4 GHz clock difference alone predicts, so
  the E-cores are the trigger but not the whole explanation; we did not isolate the rest.
  The uniform-work assumption that makes static optimal holds per row, but not per thread
  once the threads run on cores of different speeds.
- **Memory-bound runs hide the slow cores.** `omp_byte` at N = 16384 does not collapse under
  static (12.96x at 16 threads), and neither does `omp_simd` at N = 32768 (3.65x at 16 vs
  3.43x at 8): when every thread waits on DRAM, the E-cores' lower compute speed matters
  little.
- **`omp_byte` reaches the DRAM ceiling.** At N = 16384 (2 x 256 MiB) it runs at 37.0 GiB/s
  with `dynamic,16` on 16 threads, 95% of STREAM Triad. Its 15.1x over one thread exceeds the
  thread count because one core alone pulls only 2.45 GiB/s from DRAM.
- **Cache-resident runs exceed STREAM, as predicted.** The testbed's L3 is 36 MiB (STREAM's
  LLC), plus 3 MiB of L2 per P-core. `omp_byte` at N = 4096 (2 x 16 MiB) shows 145% of
  STREAM and `omp_simd` at N = 16384 (2 x 32 MiB) 184%. At N = 32768 (2 x 128 MiB)
  `omp_simd` falls to 41.8 GiB/s, 108% of STREAM Triad and close to STREAM Copy
  (41.1 GiB/s), which is the DRAM-bound rate for the SIMD kernel.

## NUMA and first touch

The testbed is a single-socket desktop CPU with one NUMA node, so the first-touch comparison
(`FIRST_TOUCH="1 0"`) was not run; all results use `GOL_OMP_FIRST_TOUCH=1`.

Run `lscpu | grep 'NUMA node(s)'` on the benchmark machine. The dev laptop (i7-1255U) has
1 NUMA node (docs/hardware.md), and so does a single-CCD desktop part such as the Ryzen 7
9800X3D. With one node, every page is equally close to every core, so first touch should
make no difference: `GOL_OMP_FIRST_TOUCH=0` and `=1` should agree within noise. If the
testbed shows more than one NUMA node, run `FIRST_TOUCH="1 0" bench/omp_sweep.sh`. The
expected result is that serial initialization, which puts all pages on node 0, caps
DRAM-bound runs (`omp_byte`, N=16384) at roughly one node's bandwidth plus remote-access
latency, while parallel first touch under `static` scales with the number of nodes. Under
`dynamic` and `guided`, the thread that touched a page at init is usually not the one that
computes it later, so first touch helps far less there. That is another argument for
`static`.

## Results

Measured on the course testbed (host `25-265K-10L-5070`). Raw rows:
`bench/results/omp/25-265K-10L-5070.csv`; STREAM: `bench/results/stream_25-265K-10L-5070.txt`
(Triad 38.8 GiB/s, 144 MiB per array, 20 threads). To reproduce:

```
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ctest --test-dir build --output-on-failure
bench/stream.sh                      # STREAM Triad, the CPU ceiling
bench/run.sh omp_byte omp_bitpack omp_simd
bench/summarize.py                   # cells/s, GiB/s, speedup vs byte, % of STREAM
bench/omp_sweep.sh && bench/summarize_omp.py
```

Best schedule and thread count per impl and N (median of 5 runs; speedup is over one
thread with the same schedule):

| N | impl | best schedule | threads | cells/s | GiB/s | speedup vs 1 thread | % of STREAM |
|---:|---|---|---:|---:|---:|---:|---:|
| 1024 | omp_byte | guided | 8 | 2.148e10 | 40.01 | 7.24x | 103% (cache) |
| 1024 | omp_bitpack | guided | 8 | 7.342e10 | 17.09 | 4.91x | 44% |
| 1024 | omp_simd | static | 8 | 1.133e11 | 26.39 | 3.23x | 68% |
| 4096 | omp_byte | dynamic,16 | 16 | 3.023e10 | 56.31 | 9.54x | 145% (cache) |
| 4096 | omp_bitpack | guided | 8 | 1.210e11 | 28.18 | 7.54x | 73% |
| 4096 | omp_simd | guided | 8 | 3.534e11 | 82.29 | 7.02x | 212% (cache) |
| 16384 | omp_byte | dynamic,16 | 16 | 1.986e10 | 37.00 | 15.09x | 95% |
| 16384 | omp_bitpack | guided | 8 | 1.350e11 | 31.43 | 7.92x | 81% |
| 16384 | omp_simd | dynamic,16 | 16 | 3.063e11 | 71.31 | 6.33x | 184% (cache) |
| 32768 | omp_simd | guided | 16 | 1.795e11 | 41.80 | 3.75x | 108% |

"(cache)" marks runs whose two buffers fit, or mostly fit, in the L2 + L3 caches, so their
GiB/s is not DRAM bandwidth. One point is an outlier: `omp_byte`, N = 4096, static, 8 threads
gave 2.40x while its neighbors are near 8x; it was not rerun.
