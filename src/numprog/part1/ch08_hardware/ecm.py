"""Chapter 8: the Execution-Cache-Memory model, NUMA and Flynn's taxonomy.

The roofline gives one number per kernel: min(peak, intensity * bandwidth).
It assumes that the cores compute while the memory streams, and that the
caches between them cost nothing. For a streaming kernel on one core both
assumptions are too kind. The ECM model counts cycles instead. Take the
work that touches one cache line per array (8 iterations for doubles) and
ask how long each part of the machine is busy with it:

    T_OL     arithmetic instructions, which overlap with everything else;
    T_nOL    loads and stores between registers and L1 (no overlap);
    T_L1L2, T_L2L3, T_L3Mem
             moving the cache lines one level up, one link at a time.

On many CPUs the transfers do not overlap with each other or with T_nOL,
so a single core needs T_ECM = max(T_OL, T_nOL + T_L1L2 + T_L2L3 + T_L3Mem)
cycles. That is often several times the T_L3Mem of the memory alone. With
n cores the time per unit falls like T_ECM / n until the shared memory
interface is busy all the time: from n_s = ceil(T_ECM / T_L3Mem) cores on,
more cores add nothing. At that point the model gives exactly the roofline's
memory bound. The ECM model explains what the roofline leaves out: why one
core reaches only part of the bandwidth, and how many cores a socket needs
before it saturates.

Beyond one socket, memory placement matters. A ccNUMA machine has one
memory interface per socket, and a page lives on the socket of the thread
that first wrote it. If one thread initialises an array (serial-init), every
page is on socket 0, and the whole machine runs at the bandwidth of a single
socket. If each thread initialises the part it later uses (first-touch),
the bandwidth grows with the number of sockets.

Contents:
    machine             Machine (one socket: clock, core, caches, cycles
                        per cache line on each link), Machine.from_meta
                        (caches from a benchmark header), TEACHING_MACHINE;
                        Machine.roofline and Machine.ridge_intensity call
                        the roofline of numprog.part1.ch08_hardware.hardware
    kernels             EcmKernel (flops, arithmetic instructions, loads,
                        stores per iteration, cache lines per unit of work
                        on each link),
                        ecm_kernel ("sum", "triad", "jacobi" with the layer
                        condition)
    ECM model           EcmPrediction, ecm_prediction (overlap "none" or
                        "full"), EcmScaling, ecm_scaling (saturation point)
    NUMA                numa_bandwidth ("first-touch" or "serial-init")
    taxonomy            FLYNN, flynn_class, MEMORY_MODELS

Conventions:
    - Times are in core cycles per unit of work; a unit of work is
      line_bytes / 8 iterations, i.e. one cache line of every array.
    - T_OL counts arithmetic instructions, not flops: a fused multiply-add
      is one instruction for 2 flops, a plain add or multiply one
      instruction for 1 flop. The model assumes that every arithmetic
      instruction issues on the FMA units (as on Intel cores since
      Skylake; cores with separate add pipes are not modelled), so the
      core retires flops_per_cycle / 2 of them per cycle (in doubles), and
      a loop without FMAs reaches at most half the peak.
    - Cache-line counts include write-allocate: a store first reads the
      line, so a stored stream costs two lines per unit on every link.
      hardware.kernel_counts counts without it.
    - Machine describes one socket. Machine.peak_gflops and
      Machine.bandwidth_gbs are the two numbers hardware.roofline takes, so
      the ECM model and the roofline describe the same machine.
    - Bandwidths are in GB/s (10^9 bytes per second), as in hardware.
"""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch08_hardware import hardware as hw

__all__ = [
    "FLYNN",
    "MEMORY_MODELS",
    "TEACHING_MACHINE",
    "EcmKernel",
    "EcmPrediction",
    "EcmScaling",
    "Machine",
    "ecm_kernel",
    "ecm_prediction",
    "ecm_scaling",
    "flynn_class",
    "numa_bandwidth",
]

LEVELS = ("L1", "L2", "L3", "Mem")
LINKS = ("L1L2", "L2L3", "L3Mem")


def _positive(value: float, name: str) -> float:
    value = float(value)
    if not value > 0 or not math.isfinite(value):
        raise ValueError(f"{name} must be positive and finite, got {value}")
    return value


# --------------------------------------------------------------------------
# Machine
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Machine:
    """One socket of a CPU, described by the numbers the ECM model needs.

    Attributes:
        name: label for plots.
        clock_ghz: core clock in GHz (cycles per nanosecond).
        cores: cores of the socket.
        flops_per_cycle: peak double-precision flops of one core per cycle
            (SIMD width x FMA units x 2). Half of it is the number of
            arithmetic operations (in doubles) the core issues per cycle,
            each an add, a multiply or an FMA.
        simd_doubles: doubles per SIMD register.
        loads_per_cycle: SIMD loads one core issues per cycle.
        stores_per_cycle: SIMD stores one core issues per cycle.
        cycles_per_line: cycles to move one cache line over the links
            (L1-L2, L2-L3, L3-memory). The last one belongs to the shared
            memory interface: line_bytes * clock / cycles is the saturated
            bandwidth of the socket.
        cache_bytes: sizes of L1, L2 and L3 (used by the layer condition).
        line_bytes: cache-line size.

    Raises:
        ValueError: if a number is not positive, cycles_per_line or
            cache_bytes does not have three entries, or line_bytes is not a
            multiple of 8.
    """

    name: str
    clock_ghz: float
    cores: int
    flops_per_cycle: float
    simd_doubles: int
    loads_per_cycle: float
    stores_per_cycle: float
    cycles_per_line: tuple[float, float, float]
    cache_bytes: tuple[int, int, int]
    line_bytes: int = 64

    def __post_init__(self) -> None:
        for name in (
            "clock_ghz",
            "flops_per_cycle",
            "loads_per_cycle",
            "stores_per_cycle",
        ):
            _positive(getattr(self, name), name)
        for name in ("cores", "simd_doubles", "line_bytes"):
            value = getattr(self, name)
            if int(value) != value or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value}")
        if self.line_bytes % 8:
            raise ValueError(
                f"line_bytes must be a multiple of 8, got {self.line_bytes}"
            )
        for name in ("cycles_per_line", "cache_bytes"):
            values = tuple(getattr(self, name))
            if len(values) != 3:
                raise ValueError(f"{name} needs 3 entries, got {len(values)}")
            for v in values:
                _positive(v, name)
            object.__setattr__(self, name, values)

    @classmethod
    def from_meta(
        cls,
        meta: Mapping[str, str],
        *,
        clock_ghz: float,
        cores: int,
        flops_per_cycle: float,
        simd_doubles: int,
        loads_per_cycle: float,
        stores_per_cycle: float,
        cycles_per_line: tuple[float, float, float],
        name: str | None = None,
    ) -> "Machine":
        """A Machine whose caches come from a benchmark header.

        `meta` is the machine description of a stored benchmark
        (hardware.BenchmarkTable.meta, keys of hardware.REQUIRED_META): it
        gives the cache sizes, the line size and the CPU name. The cycle
        counts are not in it; they come from the vendor's documentation or a
        separate measurement.

        Raises:
            ValueError: if a cache or line key is missing or not an integer,
                or a number is invalid (see Machine).
        """
        try:
            caches = tuple(int(meta[k]) for k in ("l1d_bytes", "l2_bytes", "l3_bytes"))
            line = int(meta["line_bytes"])
        except (KeyError, ValueError) as err:
            raise ValueError(f"meta lacks a cache or line size: {err}") from err
        return cls(
            name=name if name is not None else str(meta.get("cpu", "measured CPU")),
            clock_ghz=clock_ghz,
            cores=cores,
            flops_per_cycle=flops_per_cycle,
            simd_doubles=simd_doubles,
            loads_per_cycle=loads_per_cycle,
            stores_per_cycle=stores_per_cycle,
            cycles_per_line=cycles_per_line,
            cache_bytes=caches,
            line_bytes=line,
        )

    @property
    def core_peak_gflops(self) -> float:
        """Peak GFLOP/s of one core."""
        return self.flops_per_cycle * self.clock_ghz

    @property
    def peak_gflops(self) -> float:
        """Peak GFLOP/s of the socket: the compute roof."""
        return self.cores * self.core_peak_gflops

    @property
    def bandwidth_gbs(self) -> float:
        """Saturated memory bandwidth of the socket: the memory roof."""
        return self.line_bytes * self.clock_ghz / self.cycles_per_line[2]

    def roofline(self, intensity: ArrayLike, cores: int | None = None) -> NDArray:
        """hardware.roofline for this socket, or for its first `cores` cores.

        Raises:
            ValueError: if cores is not in 1..self.cores.
        """
        n = self.cores if cores is None else int(cores)
        if not 1 <= n <= self.cores:
            raise ValueError(f"cores must lie in 1..{self.cores}, got {cores}")
        return hw.roofline(intensity, n * self.core_peak_gflops, self.bandwidth_gbs)

    def ridge_intensity(self) -> float:
        """hardware.ridge_intensity of the socket (flops per byte)."""
        return hw.ridge_intensity(self.peak_gflops, self.bandwidth_gbs)


# Round numbers in the range of a current server core (AVX2, two FMA units).
# 64 B / 3.2 cycles at 2 GHz = 40 GB/s per socket.
TEACHING_MACHINE = Machine(
    name="teaching CPU (2 GHz, 8 cores, AVX2)",
    clock_ghz=2.0,
    cores=8,
    flops_per_cycle=16.0,
    simd_doubles=4,
    loads_per_cycle=2.0,
    stores_per_cycle=1.0,
    cycles_per_line=(2.0, 4.0, 3.2),
    cache_bytes=(32 * 1024, 1024 * 1024, 16 * 1024 * 1024),
)


# --------------------------------------------------------------------------
# Kernels
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class EcmKernel:
    """What one loop does per iteration, and what it moves per unit of work.

    Attributes:
        name: label.
        flops: flops per iteration.
        loads: doubles loaded from L1 into registers per iteration.
        stores: doubles stored per iteration.
        lines: cache lines moved per unit of work over the links L1-L2,
            L2-L3 and L3-memory (write-allocate included).
        instructions: arithmetic instructions per iteration, an FMA
            counted once: between flops / 2 (every flop inside an FMA) and
            flops (no FMA at all). None, the default, means flops / 2.
            This sets T_OL.

    Raises:
        ValueError: if a count is negative, instructions lies outside
            flops / 2 .. flops, lines does not have three entries, or no
            line crosses the memory link.
    """

    name: str
    flops: float
    loads: float
    stores: float
    lines: tuple[float, float, float]
    instructions: float | None = None

    def __post_init__(self) -> None:
        for name in ("flops", "loads", "stores"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        if self.instructions is None:
            object.__setattr__(self, "instructions", self.flops / 2)
        elif not self.flops / 2 <= self.instructions <= self.flops:
            raise ValueError(
                f"instructions must lie in flops / 2 .. flops = "
                f"{self.flops / 2:g} .. {self.flops:g}, got {self.instructions}"
            )
        object.__setattr__(self, "instructions", float(self.instructions))
        lines = tuple(float(v) for v in self.lines)
        if len(lines) != 3 or min(lines) < 0:
            raise ValueError(f"lines needs 3 non-negative entries, got {self.lines}")
        if lines[2] == 0:
            raise ValueError("lines[2] (memory link) must be positive")
        object.__setattr__(self, "lines", lines)


def _layer_lines(n: int, cache: int) -> float:
    """Lines of u per unit of work for the 5-point stencil.

    The three rows j-1, j, j+1 fit into half the cache (the other half for
    f, out and everything else): each u line is loaded once. Otherwise the
    rows above and below are gone when they are needed again: three loads.
    """
    return 1.0 if 3 * n * 8 <= cache / 2 else 3.0


def ecm_kernel(
    name: str, n: int = 1000, machine: Machine = TEACHING_MACHINE
) -> EcmKernel:
    """Counts of a standard loop on `machine`.

        "sum"     s += a[i]: 1 flop in 1 add, 1 load; one line per unit
                  everywhere
        "triad"   a[i] = b[i] + s * c[i] (STREAM): 2 flops in 1 FMA,
                  2 loads, 1 store; b, c read, a written and
                  write-allocated: 4 lines per unit on every link
        "jacobi"  one sweep of the 5-point stencil on an n x n grid
                  (jacobi_sweep_kernel): 6 flops (as in
                  hardware.kernel_counts) in 5 instructions (3 adds of
                  the neighbours, an FMA that adds h^2 f, the multiply by
                  1/4), assuming the compiler fuses h^2 f into the add
                  (without that it is 6, and T_OL = 6 > T_nOL = 5 on
                  TEACHING_MACHINE); 5 loads (4 of u, 1 of f),
                  1 store. f, out and out's write-allocate take 3 lines per
                  unit; u takes 1 line where the layer condition
                  3 * n * 8 bytes <= cache / 2 holds in the inner cache of
                  the link, else 3.

    Raises:
        ValueError: for an unknown name or n < 3.
    """
    if name == "sum":
        return EcmKernel("sum", 1.0, 1.0, 0.0, (1.0, 1.0, 1.0), instructions=1.0)
    if name == "triad":
        return EcmKernel("triad", 2.0, 2.0, 1.0, (4.0, 4.0, 4.0), instructions=1.0)
    if name == "jacobi":
        if int(n) != n or n < 3:
            raise ValueError(f"n must be an integer >= 3, got {n}")
        lines = tuple(3.0 + _layer_lines(int(n), c) for c in machine.cache_bytes)
        return EcmKernel(f"jacobi n={int(n)}", 6.0, 5.0, 1.0, lines, instructions=5.0)
    raise ValueError(f"unknown kernel {name!r}, use 'sum', 'triad' or 'jacobi'")


# --------------------------------------------------------------------------
# ECM model
# --------------------------------------------------------------------------


# How the non-overlapping parts T_nOL, T_L1L2, ... combine. "none": they
# take turns (the classic model for Intel cores); "full": they all run at the
# same time and the slowest decides (the most optimistic case, which is the
# roofline's assumption applied level by level).
_OVERLAP: dict[str, Callable[[list[float]], float]] = {
    "none": lambda parts: float(sum(parts)),
    "full": lambda parts: float(max(parts)),
}


@dataclass(frozen=True)
class EcmPrediction:
    """The ECM model of one kernel on one core.

    Attributes:
        kernel: the counts.
        machine: the socket.
        overlap: "none" or "full".
        t_ol: overlapping in-core time (arithmetic instructions), cycles
            per unit.
        t_nol: non-overlapping in-core time (loads and stores).
        transfers: (T_L1L2, T_L2L3, T_L3Mem) in cycles per unit.
        levels: predicted cycles per unit with the data in L1, L2, L3 and
            memory; levels[k] uses T_nOL and the first k transfers.
        iterations: iterations per unit of work.
        flops: flops per unit of work.
        mem_bytes: bytes per unit over the memory link.
    """

    kernel: EcmKernel
    machine: Machine
    overlap: str
    t_ol: float
    t_nol: float
    transfers: tuple[float, float, float]
    levels: tuple[float, float, float, float]
    iterations: int
    flops: float
    mem_bytes: float

    @property
    def t_ecm(self) -> float:
        """Single-core cycles per unit with the data in memory."""
        return self.levels[-1]

    @property
    def t_mem(self) -> float:
        """T_L3Mem: the cycles the memory interface needs per unit."""
        return self.transfers[-1]

    @property
    def intensity(self) -> float:
        """Flops per byte of memory traffic, the roofline's x axis."""
        return self.flops / self.mem_bytes

    @property
    def saturation_cores(self) -> int:
        """n_s = ceil(T_ECM / T_L3Mem): the first core count at full bandwidth."""
        # round first so that 4.0000000001 from float noise stays 4
        return max(1, math.ceil(round(self.t_ecm / self.t_mem, 9)))

    def gflops(self, level: str = "Mem") -> float:
        """Single-core GFLOP/s with the data in `level` (L1, L2, L3, Mem).

        Raises:
            ValueError: for an unknown level.
        """
        if level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}, got {level!r}")
        return self.flops * self.machine.clock_ghz / self.levels[LEVELS.index(level)]

    def cycles_per_iteration(self, level: str = "Mem") -> float:
        """Single-core cycles per iteration with the data in `level`.

        Raises:
            ValueError: for an unknown level.
        """
        if level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}, got {level!r}")
        return self.levels[LEVELS.index(level)] / self.iterations

    @property
    def model_notation(self) -> str:
        """The inputs in the usual shorthand {T_OL || T_nOL | T_L1L2 | ...} cy."""
        t = self.transfers
        return (
            f"{{{self.t_ol:g} || {self.t_nol:g} | {t[0]:g} | {t[1]:g} | {t[2]:g}}} cy"
        )

    @property
    def prediction_notation(self) -> str:
        """The predictions for L1, L2, L3, Mem as {a ⌉ b ⌉ c ⌉ d} cy."""
        return "{" + " ⌉ ".join(f"{v:g}" for v in self.levels) + "} cy"


def ecm_prediction(
    kernel: EcmKernel | str,
    machine: Machine = TEACHING_MACHINE,
    overlap: Literal["none", "full"] = "none",
) -> EcmPrediction:
    """Single-core ECM model of `kernel` on `machine`.

    With u = line_bytes / 8 iterations per unit of work:

        T_OL    = u * instructions / (flops_per_cycle / 2)
        T_nOL   = max(u * loads / simd / loads_per_cycle,
                      u * stores / simd / stores_per_cycle)
        T_link  = lines[link] * cycles_per_line[link]
        T(data in level k) = max(T_OL, combine(T_nOL, T_L1L2, ..., link k))

    where combine is the sum (overlap="none") or the maximum ("full").
    T_OL is a throughput count of arithmetic instructions: an FMA does 2
    flops in one slot, a plain add or multiply only 1, so a kernel without
    FMAs takes twice flops / flops_per_cycle. Every instruction is assumed
    to issue on any of the FMA units; dependency chains (the latency of a
    sum with a single accumulator) are not modelled.
    A string kernel is passed to ecm_kernel(name, machine=machine).

    Raises:
        ValueError: for an unknown overlap or kernel name.
    Cost: O(1).
    """
    if overlap not in _OVERLAP:
        raise ValueError(f"overlap must be 'none' or 'full', got {overlap!r}")
    if isinstance(kernel, str):
        kernel = ecm_kernel(kernel, machine=machine)
    m = machine
    u = m.line_bytes // 8
    t_ol = u * kernel.instructions / (m.flops_per_cycle / 2)
    t_nol = max(
        u * kernel.loads / m.simd_doubles / m.loads_per_cycle,
        u * kernel.stores / m.simd_doubles / m.stores_per_cycle,
    )
    transfers = tuple(
        lines * cycles
        for lines, cycles in zip(kernel.lines, m.cycles_per_line, strict=True)
    )
    combine = _OVERLAP[overlap]
    levels = tuple(max(t_ol, combine([t_nol, *transfers[:k]])) for k in range(4))
    return EcmPrediction(
        kernel=kernel,
        machine=m,
        overlap=overlap,
        t_ol=t_ol,
        t_nol=t_nol,
        transfers=transfers,
        levels=levels,
        iterations=u,
        flops=u * kernel.flops,
        mem_bytes=kernel.lines[2] * m.line_bytes,
    )


@dataclass(frozen=True, eq=False)
class EcmScaling:
    """ECM performance of a memory-bound kernel on 1, 2, ... cores.

    Attributes:
        cores: the core counts.
        cycles: cycles per unit of work, max(T_ECM / n, T_L3Mem).
        gflops: predicted GFLOP/s of the socket.
        bandwidth_gbs: memory bandwidth in use.
        roofline_gflops: hardware.roofline with the compute roof of n cores
            and the memory roof of the socket, for comparison.
        saturation_cores: n_s = ceil(T_ECM / T_L3Mem).
        saturated_gflops: the plateau, flops * clock / T_L3Mem.
    """

    cores: NDArray[np.int64]
    cycles: NDArray[np.float64]
    gflops: NDArray[np.float64]
    bandwidth_gbs: NDArray[np.float64]
    roofline_gflops: NDArray[np.float64]
    saturation_cores: int
    saturated_gflops: float
    prediction: EcmPrediction = field(repr=False)


def ecm_scaling(
    prediction: EcmPrediction, n_cores: ArrayLike | None = None
) -> EcmScaling:
    """Multicore scaling of an ECM prediction until the memory saturates.

    Each core needs T_ECM cycles per unit, the shared memory interface
    T_L3Mem, so n cores finish a unit every max(T_ECM / n, T_L3Mem)
    cycles. Performance grows linearly up to n_s = ceil(T_ECM / T_L3Mem)
    cores and is flat after it, at intensity * bandwidth: the roofline's
    memory bound. n_cores defaults to 1..machine.cores; counts above
    machine.cores extrapolate.

    Raises:
        ValueError: if some core count is not an integer >= 1.
    Cost: O(len(n_cores)).
    """
    m = prediction.machine
    if n_cores is None:
        n_cores = np.arange(1, m.cores + 1)
    raw = np.atleast_1d(np.asarray(n_cores, dtype=np.float64))
    if raw.size == 0 or np.any(raw < 1) or np.any(raw != np.round(raw)):
        raise ValueError("n_cores must be integers >= 1")
    cores = raw.astype(np.int64)
    cycles = np.maximum(prediction.t_ecm / cores, prediction.t_mem)
    gflops = prediction.flops * m.clock_ghz / cycles
    bandwidth = prediction.mem_bytes * m.clock_ghz / cycles
    roof = np.array(
        [
            float(
                hw.roofline(
                    prediction.intensity, int(n) * m.core_peak_gflops, m.bandwidth_gbs
                )
            )
            for n in cores
        ]
    )
    return EcmScaling(
        cores=cores,
        cycles=cycles,
        gflops=gflops,
        bandwidth_gbs=bandwidth,
        roofline_gflops=roof,
        saturation_cores=prediction.saturation_cores,
        saturated_gflops=prediction.flops * m.clock_ghz / prediction.t_mem,
        prediction=prediction,
    )


# --------------------------------------------------------------------------
# NUMA
# --------------------------------------------------------------------------


def numa_bandwidth(
    placement: Literal["first-touch", "serial-init"],
    sockets: int,
    cores: ArrayLike,
    machine: Machine = TEACHING_MACHINE,
    kernel: EcmKernel | str = "triad",
    link_gbs: float | None = None,
) -> NDArray[np.float64]:
    """Memory bandwidth of a ccNUMA node in a simple model (GB/s).

    `sockets` identical sockets, each running `cores` threads of `kernel`.
    One thread asks for b = mem_bytes * clock / T_ECM (the single-core ECM
    bandwidth), one socket's memory delivers at most
    B = machine.bandwidth_gbs, and the link between sockets carries at most
    link_gbs (default B / 2) of remote traffic.

        "first-touch"   each thread wrote its own pages, all traffic is
                        local: sockets * min(cores * b, B)
        "serial-init"   one thread wrote every page, all of it sits on
                        socket 0: min(B, cores * b + min((sockets - 1)
                        * cores * b, link_gbs))

    Raises:
        ValueError: for an unknown placement, sockets < 1, cores outside
            1..machine.cores or a non-positive link_gbs.
    Cost: O(len(cores)).
    """
    if placement not in ("first-touch", "serial-init"):
        raise ValueError(
            f"placement must be 'first-touch' or 'serial-init', got {placement!r}"
        )
    if int(sockets) != sockets or sockets < 1:
        raise ValueError(f"sockets must be an integer >= 1, got {sockets}")
    c = np.asarray(cores, dtype=np.float64)
    if np.any(c < 1) or np.any(c > machine.cores) or np.any(c != np.round(c)):
        raise ValueError(f"cores must be integers in 1..{machine.cores}")
    big_b = machine.bandwidth_gbs
    link = big_b / 2 if link_gbs is None else _positive(link_gbs, "link_gbs")
    pred = ecm_prediction(kernel, machine)
    b = pred.mem_bytes * machine.clock_ghz / pred.t_ecm
    if placement == "first-touch":
        return sockets * np.minimum(c * b, big_b)
    remote = np.minimum((sockets - 1) * c * b, link)
    return np.minimum(big_b, c * b + remote)


# --------------------------------------------------------------------------
# Taxonomy
# --------------------------------------------------------------------------


FLYNN: dict[str, str] = {
    "SISD": "single instruction, single data: one scalar core running one "
    "instruction stream on one data stream",
    "SIMD": "single instruction, multiple data: one instruction acts on a "
    "vector of operands (AVX lanes; GPUs run SIMT, the same idea per warp)",
    "MISD": "multiple instruction, single data: several instruction streams "
    "on one data stream; rare, sometimes used for redundant fault-tolerant "
    "computing",
    "MIMD": "multiple instruction, multiple data: independent cores on their "
    "own data; every multicore CPU (threads) and every cluster (MPI)",
}

MEMORY_MODELS: dict[str, str] = {
    "UMA": "shared memory, uniform access: all cores reach all memory "
    "through one interface at the same cost (one socket)",
    "ccNUMA": "shared memory, non-uniform access: one address space, but "
    "each socket has its own memory; remote pages cost more and share the "
    "link, so page placement (first-touch) matters",
    "distributed": "every node has its own address space; data moves only "
    "in explicit messages (MPI)",
}


def flynn_class(instruction_streams: int, data_streams: int) -> str:
    """Flynn class ("SISD", "SIMD", "MISD", "MIMD") of a machine.

    Raises:
        ValueError: if a stream count is not an integer >= 1.
    """
    for name, v in (
        ("instruction_streams", instruction_streams),
        ("data_streams", data_streams),
    ):
        if int(v) != v or v < 1:
            raise ValueError(f"{name} must be an integer >= 1, got {v}")
    i = "S" if instruction_streams == 1 else "M"
    d = "S" if data_streams == 1 else "M"
    return f"{i}I{d}D"
