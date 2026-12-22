"""Tests for numprog.part1.ch08_hardware.ecm."""

import dataclasses
import math

import numpy as np
import pytest

from numprog import viz
from numprog.part1.ch08_hardware import ecm
from numprog.part1.ch08_hardware import hardware as hw

M = ecm.TEACHING_MACHINE


def _machine(**changes) -> ecm.Machine:
    return dataclasses.replace(M, **changes)


# --------------------------------------------------------------------------
# Machine: the same two numbers as the roofline
# --------------------------------------------------------------------------


def test_machine_roofs_match_the_hardware_roofline() -> None:
    # 2 GHz x 16 flops x 8 cores; 64 B per 3.2 cycles at 2 GHz.
    assert M.peak_gflops == pytest.approx(256.0)
    assert M.bandwidth_gbs == pytest.approx(40.0)
    assert M.ridge_intensity() == pytest.approx(hw.ridge_intensity(256.0, 40.0))
    intensity = np.array([0.01, 0.1, 1.0, 10.0, 100.0])
    np.testing.assert_allclose(M.roofline(intensity), hw.roofline(intensity, 256, 40))
    np.testing.assert_allclose(
        M.roofline(intensity, cores=1), hw.roofline(intensity, 32, 40)
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"clock_ghz": 0.0},
        {"cores": 0},
        {"cores": 2.5},
        {"line_bytes": 60},
        {"cycles_per_line": (1.0, 2.0)},
        {"cycles_per_line": (1.0, -2.0, 3.0)},
        {"cache_bytes": (1, 2, 0)},
    ],
)
def test_machine_rejects_bad_numbers(changes) -> None:
    with pytest.raises(ValueError):
        _machine(**changes)
    with pytest.raises(ValueError):
        M.roofline(1.0, cores=9)


# --------------------------------------------------------------------------
# Single-core prediction
# --------------------------------------------------------------------------


def test_triad_prediction_by_hand() -> None:
    # 8 iterations per unit. T_OL = 16 flops / 16 = 1; loads 16/4 = 4 SIMD
    # loads at 2 per cycle = 2, stores 8/4 = 2 at 1 per cycle = 2, so
    # T_nOL = 2. Four lines per link: 4*2, 4*4, 4*3.2.
    p = ecm.ecm_prediction("triad", M)
    assert (p.t_ol, p.t_nol) == (1.0, 2.0)
    np.testing.assert_allclose(p.transfers, [8.0, 16.0, 12.8])
    np.testing.assert_allclose(p.levels, [2.0, 10.0, 26.0, 38.8])
    assert p.saturation_cores == 4
    assert p.intensity == pytest.approx(2.0 / 32.0)  # 2 flops, 32 B (with WA)
    assert p.cycles_per_iteration("L2") == pytest.approx(10.0 / 8)
    assert p.gflops("Mem") == pytest.approx(16 * 2.0 / 38.8)
    assert p.model_notation == "{1 || 2 | 8 | 16 | 12.8} cy"
    assert p.prediction_notation == "{2 ⌉ 10 ⌉ 26 ⌉ 38.8} cy"
    full = ecm.ecm_prediction("triad", M, overlap="full")
    np.testing.assert_allclose(full.levels, [2.0, 8.0, 16.0, 16.0])


def test_t_ol_counts_instructions_not_flops() -> None:
    """An add or a multiply takes a whole FMA slot. Two FMA units of 4 doubles
    retire 8 operations per cycle, so 8 iterations of s += a[i] need 1 cycle
    (not 8 flops / 16 = 0.5), 8 Jacobi points with 3 adds, 1 FMA and 1
    multiply need 5 (not 48 / 16 = 3), and the triad's single FMA needs 1."""
    for name, instructions, t_ol in (
        ("sum", 1, 1.0),
        ("triad", 1, 1.0),
        ("jacobi", 5, 5.0),
    ):
        p = ecm.ecm_prediction(name, M)
        assert p.t_ol == t_ol
        assert p.kernel.instructions == instructions
        assert p.model_notation.startswith(f"{{{t_ol:g} ||")
    # a kernel without FMAs reaches at most half the core peak in L1
    k = ecm.EcmKernel("adds", 64.0, 1.0, 0.0, (1.0, 1.0, 1.0), instructions=64.0)
    assert ecm.ecm_prediction(k, M).gflops("L1") == pytest.approx(
        M.core_peak_gflops / 2
    )
    # the default puts every flop into an FMA (flops / 2 instructions)
    assert ecm.EcmKernel("x", 2.0, 1.0, 0.0, (1.0, 1.0, 1.0)).instructions == 1.0
    for bad in (0.5, 2.5, math.nan):
        with pytest.raises(ValueError, match="instructions"):
            ecm.EcmKernel("x", 2.0, 1.0, 0.0, (1.0, 1.0, 1.0), instructions=bad)


def test_overlap_none_is_never_faster_than_full_and_levels_grow() -> None:
    for name in ("sum", "triad", "jacobi"):
        none = ecm.ecm_prediction(name, M, "none")
        full = ecm.ecm_prediction(name, M, "full")
        assert np.all(np.diff(none.levels) >= 0) and np.all(np.diff(full.levels) >= 0)
        assert np.all(np.array(none.levels) >= np.array(full.levels))
        assert full.levels[0] == none.levels[0] == max(none.t_ol, none.t_nol)


def test_compute_bound_kernel_is_flat_across_levels() -> None:
    # 64 flops per iteration: T_OL = 32 cycles dominates every transfer sum.
    k = ecm.EcmKernel("heavy", 64.0, 1.0, 0.0, (1.0, 1.0, 1.0))
    p = ecm.ecm_prediction(k, M)
    assert p.levels == (32.0, 32.0, 32.0, 32.0)
    assert p.gflops("L1") == pytest.approx(M.core_peak_gflops)


def test_jacobi_layer_condition_switches_per_cache_level() -> None:
    # Half of L1 = 16 KiB holds 3 rows for n <= 682, half of L2 for
    # n <= 21845, half of L3 for n <= 349525.
    cases = {
        100: (4, 4, 4),
        682: (4, 4, 4),
        683: (6, 4, 4),
        50_000: (6, 6, 4),
        400_000: (6, 6, 6),
    }
    for n, lines in cases.items():
        assert ecm.ecm_kernel("jacobi", n, M).lines == lines
    # flops per point and bytes per point agree with kernel_counts, plus the
    # write-allocate of out (8 B) when the layer condition holds in L3
    p = ecm.ecm_prediction(ecm.ecm_kernel("jacobi", 1000, M), M)
    flops, moved = hw.kernel_counts("jacobi", 1000)
    assert p.flops / p.iterations == flops / 1000**2
    assert p.mem_bytes / p.iterations == moved / 1000**2 + 8


def test_kernel_validation() -> None:
    with pytest.raises(ValueError):
        ecm.ecm_kernel("fft")
    with pytest.raises(ValueError):
        ecm.ecm_kernel("jacobi", 2)
    with pytest.raises(ValueError):
        ecm.EcmKernel("x", -1.0, 1.0, 1.0, (1.0, 1.0, 1.0))
    with pytest.raises(ValueError):
        ecm.EcmKernel("x", 1.0, 1.0, 1.0, (1.0, 1.0, 0.0))
    with pytest.raises(ValueError):
        ecm.ecm_prediction("triad", M, overlap="partial")
    with pytest.raises(ValueError):
        ecm.ecm_prediction("triad", M).gflops("L4")


# --------------------------------------------------------------------------
# Multicore scaling: saturation and the roofline limit
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["sum", "triad", "jacobi"])
@pytest.mark.parametrize("mem_cycles", [1.7, 3.2, 6.0, 9.7])
def test_saturation_at_ceil_t_ecm_over_t_mem(name, mem_cycles) -> None:
    machine = _machine(cycles_per_line=(2.0, 4.0, mem_cycles))
    p = ecm.ecm_prediction(name, machine)
    s = ecm.ecm_scaling(p, np.arange(1, 41))
    # find the knee on the curve itself: first core count on the plateau
    on_plateau = np.isclose(s.cycles, p.t_mem, rtol=0, atol=1e-12)
    knee = int(s.cores[np.argmax(on_plateau)])
    assert knee == s.saturation_cores == math.ceil(p.t_ecm / p.t_mem - 1e-12)
    # linear before the knee, flat after it
    before = s.cores < knee
    np.testing.assert_allclose(s.gflops[before], s.cores[before] * s.gflops[0])
    np.testing.assert_allclose(s.gflops[~before], s.saturated_gflops)


@pytest.mark.parametrize("name", ["sum", "triad", "jacobi"])
def test_saturated_ecm_equals_the_roofline_memory_bound(name) -> None:
    p = ecm.ecm_prediction(name, M)
    s = ecm.ecm_scaling(p)
    # memory-bound: intensity far below the ridge
    assert p.intensity < M.ridge_intensity()
    bound = float(hw.roofline(p.intensity, M.peak_gflops, M.bandwidth_gbs))
    assert s.saturated_gflops == pytest.approx(bound)
    assert s.gflops[-1] == pytest.approx(bound)
    np.testing.assert_allclose(s.bandwidth_gbs[-1], M.bandwidth_gbs)
    # ECM is never more optimistic than the roofline of the same cores
    assert np.all(s.gflops <= s.roofline_gflops * (1 + 1e-12))
    # and on one core it predicts much less than the bandwidth bound
    assert s.gflops[0] < 0.5 * s.roofline_gflops[0]


def test_single_core_ecm_converges_to_roofline_as_caches_get_free() -> None:
    # Scale every in-core and in-cache cost by eps: the single-core ECM time
    # T_mem + eps * c approaches the roofline time T_mem with error O(eps).
    eps = np.array([1e-1, 3e-2, 1e-2, 3e-3, 1e-3])
    errors = []
    for e in eps:
        machine = _machine(
            flops_per_cycle=16.0 / e,
            loads_per_cycle=2.0 / e,
            stores_per_cycle=1.0 / e,
            cycles_per_line=(2.0 * e, 4.0 * e, 3.2),
            cores=1,
        )
        p = ecm.ecm_prediction("triad", machine)
        roof = float(machine.roofline(p.intensity))
        errors.append(1.0 - p.gflops() / roof)
    assert viz.empirical_order(eps, errors) == pytest.approx(1.0, abs=0.05)
    assert errors[-1] < 1e-2


def test_scaling_validation() -> None:
    p = ecm.ecm_prediction("triad", M)
    for bad in ([0, 1], [1.5], []):
        with pytest.raises(ValueError):
            ecm.ecm_scaling(p, bad)
    assert ecm.ecm_scaling(p).cores.tolist() == list(range(1, 9))


# --------------------------------------------------------------------------
# NUMA
# --------------------------------------------------------------------------


def test_numa_one_socket_placement_does_not_matter() -> None:
    cores = np.arange(1, 9)
    np.testing.assert_allclose(
        ecm.numa_bandwidth("first-touch", 1, cores),
        ecm.numa_bandwidth("serial-init", 1, cores),
    )


@pytest.mark.parametrize("sockets", [1, 2, 4])
def test_numa_first_touch_scales_serial_init_does_not(sockets) -> None:
    full = ecm.numa_bandwidth("first-touch", sockets, M.cores)
    serial = ecm.numa_bandwidth("serial-init", sockets, M.cores)
    assert full == pytest.approx(sockets * M.bandwidth_gbs)
    assert serial == pytest.approx(M.bandwidth_gbs)
    # one triad thread: 4 lines * 64 B * 2 GHz / 38.8 cycles
    b = 4 * 64 * 2.0 / 38.8
    one = ecm.numa_bandwidth("first-touch", sockets, 1)
    assert one == pytest.approx(sockets * b)


def test_numa_link_limits_serial_init() -> None:
    b = 4 * 64 * 2.0 / 38.8
    got = ecm.numa_bandwidth("serial-init", 2, [1, 2], link_gbs=5.0)
    np.testing.assert_allclose(got, [b + 5.0, 2 * b + 5.0])
    for args in (
        ("everywhere", 2, 1),
        ("first-touch", 0, 1),
        ("first-touch", 2, 9),
        ("first-touch", 2, 1.5),
    ):
        with pytest.raises(ValueError):
            ecm.numa_bandwidth(*args)
    with pytest.raises(ValueError):
        ecm.numa_bandwidth("serial-init", 2, 1, link_gbs=0.0)


# --------------------------------------------------------------------------
# Taxonomy
# --------------------------------------------------------------------------


def test_flynn_classes() -> None:
    assert ecm.flynn_class(1, 1) == "SISD"
    assert ecm.flynn_class(1, 8) == "SIMD"
    assert ecm.flynn_class(4, 1) == "MISD"
    assert ecm.flynn_class(64, 64) == "MIMD"
    assert set(ecm.FLYNN) == {"SISD", "SIMD", "MISD", "MIMD"}
    assert set(ecm.MEMORY_MODELS) == {"UMA", "ccNUMA", "distributed"}
    with pytest.raises(ValueError):
        ecm.flynn_class(0, 1)
    with pytest.raises(ValueError):
        ecm.flynn_class(1, 2.5)


def test_machine_from_a_stored_benchmark_header() -> None:
    meta = hw.load_results("memory").meta
    numbers = {
        "clock_ghz": 3.0,
        "cores": 4,
        "flops_per_cycle": 16.0,
        "simd_doubles": 4,
        "loads_per_cycle": 2.0,
        "stores_per_cycle": 1.0,
        "cycles_per_line": (1.0, 2.0, 4.0),
    }
    m = ecm.Machine.from_meta(meta, **numbers)
    assert m.cache_bytes == (
        int(meta["l1d_bytes"]),
        int(meta["l2_bytes"]),
        int(meta["l3_bytes"]),
    )
    assert m.line_bytes == int(meta["line_bytes"]) and m.name == meta["cpu"]
    with pytest.raises(ValueError):
        ecm.Machine.from_meta({"cpu": "x"}, **numbers)


def test_jacobi_counts_match_the_kernel() -> None:
    """jacobi_sweep_kernel reads the 4 neighbours of u (not the centre) and f."""
    from numprog.part1.ch08_hardware.ecm import ecm_kernel

    k = ecm_kernel("jacobi", 1000)
    assert (k.flops, k.loads, k.stores) == (6.0, 5.0, 1.0)
