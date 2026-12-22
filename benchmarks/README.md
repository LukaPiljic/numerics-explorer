# Benchmarks

Scripts in this folder run locally with Numba, which does not run in the
browser. They write their measurements as CSV into `src/numprog/data/`, which
is part of the package: the notebooks (locally and in the browser) only plot
these stored results.

## Running

```bash
uv sync --group bench                                         # installs numba
uv run --group bench python benchmarks/bench_matmul.py --cpu 2  # ~15 min
uv run --group bench python benchmarks/bench_matmul.py --quick  # smoke test, writes to a temp folder
uv run --group bench python benchmarks/bench_memory.py --cpu 2  # ~1 min
uv run --group bench python benchmarks/bench_parallel.py        # ~2 min
uv run --group bench python benchmarks/bench_fft.py --cpu 2     # ~3 min
```

Every script has `--quick` for a smoke run (the test suite uses it; without
`--out-dir` it writes to a temporary folder) and
`--out-dir` to write somewhere else than `src/numprog/data/`.

`bench_memory.py` (about a minute) measures the memory hierarchy over array
sizes from 4 KiB to 256 MiB: latency by chasing pointers through one random
cycle (`pointer_chase_kernel`), and bandwidth with a plain strided sum. It
writes `memory.csv`.

`bench_parallel.py` (about two minutes) measures one relaxation sweep for the
2D Poisson problem on N x N grids (N = 256, 1024, 4096): Jacobi and red-black
Gauss-Seidel compiled with `numba.njit(parallel=True)` on 1 to all threads,
and lexicographic Gauss-Seidel on one thread. It is *not* pinned to one core.
It writes `parallel.csv`. The committed `parallel.csv` is provisional: it was
measured on battery in power-saver mode with an IDE indexing in the
background (both recorded in its header); a run under the protocol below
replaces it.

`bench_fft.py` (chapter 2) times `fourier.fft` (recursive), `fourier.fft_iterative`
and `np.fft.fft` for n = 2^4 ... 2^20 on one pinned core. No Numba: it
measures what the structure of a pure NumPy implementation costs. Writes
`fft.csv`.

`bench_matmul.py` measures the matmul kernels of `numprog.part1.ch08_hardware.hardware`
(compiled unchanged with `numba.njit`) and single-threaded BLAS. It writes
`matmul_blocks.csv` (block and leaf sizes at n = 1000) and then
`matmul_sizes.csv` (all variants over n, blocked and recursive at the best
block and leaf size found before).

## Protocol

- Laptop on AC power, `powerprofilesctl set performance`, browser and IDE
  indexing closed.
- The script pins itself to one core (default: the first P-core on hybrid
  Intel CPUs) and sets `OPENBLAS_NUM_THREADS=1` before importing NumPy.
- Every kernel is warmed up on the real arrays (compilation), then timed as
  the median of 5 samples (3 if one run takes longer than 1 s); one sample
  lasts at least 20 ms. The variants are interleaved per n, so drift hits
  all of them equally, and the core is kept busy for 1 s before each n.
- Run the sizes experiment twice and compare: the medians should agree
  within 10 %.

## Hardware of the stored results

`fft.csv` was measured in a shared cloud VM (Intel Xeon @ 2.10 GHz, 4 vCPUs,
recorded in its header), not on the laptop below; rerun `bench_fft.py`
locally under the protocol to replace it.


Every CSV starts with `# key: value` lines: CPU, pinned core, cache sizes
from sysfs, governor and power profile, BLAS, library versions, date and
commit. The committed results come from an Intel Core Ultra 7 255H, pinned
to P-core 2 (L1d 48 KiB 12-way, L2 3 MiB, L3 24 MiB), OpenBLAS with one
thread.
