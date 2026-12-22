"""Render the static README figures into assets/.

Run with: uv run python scripts/make_figures.py
Only some: uv run python scripts/make_figures.py ch8 ch2   (name prefixes)
"""

import math
import sys
from pathlib import Path

import matplotlib
import matplotlib.collections
import matplotlib.colors
import matplotlib.patches
import matplotlib.ticker

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from numprog import viz  # noqa: E402
from numprog.part1.ch01_floating_point import floating_point as fp  # noqa: E402
from numprog.part1.ch02_interpolation import fourier as ft  # noqa: E402
from numprog.part1.ch02_interpolation import interpolation as ip  # noqa: E402
from numprog.part1.ch03_quadrature import quadrature as qd  # noqa: E402
from numprog.part1.ch04_direct_solvers import linear_direct as ld  # noqa: E402
from numprog.part1.ch05_odes import ode  # noqa: E402
from numprog.part1.ch06_iterative_methods import roots as rt  # noqa: E402
from numprog.part1.ch07_eigenvalues import eigen as eg  # noqa: E402
from numprog.part1.ch08_hardware import hardware as hw  # noqa: E402

ASSETS = Path(__file__).resolve().parent.parent / "assets"


def ch1_vplot(path: Path) -> None:
    """V-shaped error of the forward difference for sin at x = 1."""
    eps = fp.machine_epsilon()
    h = np.logspace(-16, 0, 400)
    err = np.maximum(np.abs(fp.forward_difference(np.sin, 1.0, h) - math.cos(1.0)), eps)

    fig, ax = plt.subplots()
    ax.loglog(h, err, color=viz.COLORS["forward_difference"], linewidth=1.6)
    viz.loglog_reference(ax, np.logspace(-9, 0, 2), 1, (1.0, math.sin(1.0) / 2))
    viz.loglog_reference(ax, np.logspace(-16, -6, 2), -1, (1.0, eps * math.sin(1.0)))
    ax.axvline(math.sqrt(eps), color=viz.COLORS["level"], linestyle=":", linewidth=1)
    ax.text(
        2e-4, math.sin(1.0) / 2 * 2e-4 / 6, "truncation ∝ h", color=viz.TEXT_SECONDARY
    )
    ax.text(1e-14, 1e-6, "rounding ∝ eps / h", color=viz.TEXT_SECONDARY, ha="center")
    ax.text(
        math.sqrt(eps) * 1.5, 1e-14, "h = √eps", color=viz.TEXT_SECONDARY, rotation=90
    )
    ax.set(
        xlabel="step size h",
        ylabel="|error of the derivative|",
        ylim=(1e-15, 1e2),
        title="Forward difference of sin at x = 1: the best h is about √eps",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ch2_runge(path: Path) -> None:
    """Runge function with 15 nodes: equidistant, Chebyshev and spline."""

    def runge(x):
        return 1.0 / (1.0 + 25.0 * np.asarray(x) ** 2)

    n = 15
    t = np.linspace(-1, 1, 1001)
    x_eq = np.linspace(-1, 1, n)
    x_ch = ip.chebyshev_nodes(n)
    panels = [
        ("equidistant", x_eq, ip.lagrange_eval(x_eq, runge(x_eq), t)),
        ("Chebyshev", x_ch, ip.lagrange_eval(x_ch, runge(x_ch), t)),
        ("spline", x_eq, ip.natural_cubic_spline(x_eq, runge(x_eq))(t)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, (name, xn, p) in zip(axes, panels, strict=True):
        err = np.max(np.abs(p - runge(t)))
        ax.plot(t, runge(t), color=viz.COLORS["reference"], linewidth=3)
        ax.plot(t, p, color=viz.COLORS[name.lower()])
        ax.plot(xn, runge(xn), "o", color=viz.TEXT, markersize=4, zorder=5)
        ax.set(xlabel="x", ylim=(-0.8, 1.6), title=f"{name}: max error {err:.2g}")
    fig.suptitle(
        "Interpolating 1 / (1 + 25x²) with 15 nodes", fontweight="bold", y=0.99
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ch2_compression(path: Path) -> None:
    """Test image and its FFT reconstructions with 1 %, 5 % and 20 % kept."""
    img = ft.sample_image(256)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    panels = [(img, "original")]
    for keep in (0.01, 0.05, 0.2):
        rec = ft.compress(img, keep)
        panels.append((rec, f"{keep:.0%} kept: {ft.psnr(img, rec):.1f} dB"))
    for ax, (a, title) in zip(axes, panels, strict=True):
        ax.imshow(a, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.suptitle(
        "FFT compression: keep only the largest coefficients",
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ch3_error_vs_cost(path: Path) -> None:
    """Error over evaluations of f for trapezoid, Simpson, Romberg and Gauss."""

    def f(x):
        return np.exp(x) * np.cos(x)

    a, b, exact = 0.0, math.pi / 2, (math.exp(math.pi / 2) - 1) / 2

    def measure(rule, sizes):
        costs, errors = [], []
        for size in sizes:
            counted = qd.CountedFunction(f)
            value = rule(counted, size)
            costs.append(counted.evaluations)
            errors.append(max(abs(value - exact), 1e-17))
        return costs, errors

    ns = [2**k for k in range(1, 11)]
    methods = {
        "trapezoid": ("trapezoid", lambda g, n: qd.composite_trapezoid(g, a, b, n), ns),
        "simpson": ("Simpson", lambda g, n: qd.composite_simpson(g, a, b, n), ns),
        "romberg": (
            "Romberg",
            lambda g, n: qd.romberg(g, a, b, n)[-1, -1],
            range(1, 12),
        ),
        "gauss": (
            "Gauss (Golub-Welsch)",
            lambda g, n: qd.gauss_quad(g, a, b, n),
            range(1, 31),
        ),
    }
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    first = None
    for role, (label, rule, sizes) in methods.items():
        costs, errors = measure(rule, sizes)
        first = first or (costs[0], errors[0])
        ax.loglog(
            costs, errors, "o-", markersize=4, color=viz.COLORS[role], label=label
        )
    for slope, style in ((-2, "--"), (-4, ":")):
        line = viz.loglog_reference(
            ax, [3, 1100], slope, (first[0], 3 * first[1]), label=f"slope {slope}"
        )
        line.set_linestyle(style)
    ax.set(
        xlabel="evaluations of f",
        ylabel="abs. error",
        ylim=(3e-18, 3),
        title=r"Quadrature of $e^x \cos x$ on $[0, \pi/2]$: error vs. cost",
    )
    ax.legend(fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _hilbert_kappa(n: int) -> float:
    """Exact kappa_inf of the n x n Hilbert matrix.

    Floating-point cond(H) is itself wrong once it passes 1 / eps. The
    inverse has the integer entries (H^-1)_ij = (-1)^(i+j) (i+j-1)
    C(n+i-1, n-j) C(n+j-1, n-i) C(i+j-2, i-1)^2 (i, j = 1..n), and the first
    row of H has the largest row sum.
    """
    from fractions import Fraction

    inv_norm = max(
        sum(
            (i + j - 1)
            * math.comb(n + i - 1, n - j)
            * math.comb(n + j - 1, n - i)
            * math.comb(i + j - 2, i - 1) ** 2
            for j in range(1, n + 1)
        )
        for i in range(1, n + 1)
    )
    return float(sum(Fraction(1, j) for j in range(1, n + 1)) * inv_norm)


def ch4_hilbert(path: Path) -> None:
    """Hilbert systems: condition, relative error and relative residual."""
    eps = np.finfo(float).eps
    ns = np.arange(2, 15)
    cond, err, res = [], [], []
    for n in ns:
        H = ld.hilbert(int(n))
        x_true = np.ones(n)
        b = H @ x_true
        x = ld.gauss_solve(H, b, tol=0.0)
        cond.append(_hilbert_kappa(int(n)))
        err.append(np.max(np.abs(x - x_true)) / np.max(np.abs(x_true)))
        h_norm = np.max(np.sum(np.abs(H), axis=1))
        res.append(np.max(np.abs(b - H @ x)) / (h_norm * np.max(np.abs(x))))
    res = np.array(res)
    floor = eps / 100  # an exact zero residual, drawn as an open circle

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for values, role, label in [
        (cond, "condition", "cond(H), exact"),
        (err, "error", "relative error"),
        (np.maximum(res, floor), "residual", "relative residual"),
    ]:
        ax.semilogy(ns, values, "o-", markersize=4, color=viz.COLORS[role], label=label)
    zero = res == 0
    ax.semilogy(
        ns[zero],
        np.full(int(zero.sum()), floor),
        "o",
        markersize=5,
        color=viz.COLORS["residual"],
        markerfacecolor=viz.SURFACE,
        label="residual exactly 0, drawn at eps / 100",
        zorder=5,
    )
    for level, text, x, ha in [
        (1 / eps, "1 / eps", 2, "left"),
        (eps, "eps", 14, "right"),
    ]:
        ax.axhline(level, color=viz.COLORS["level"], linestyle="--", linewidth=1)
        ax.text(x, level * 3, text, color=viz.TEXT_SECONDARY, fontsize=8, ha=ha)
    ax.set(
        xlabel="n",
        ylabel="(dimensionless)",
        title="Hilbert systems: the residual stays at eps, the error follows cond",
    )
    # below the axes: inside, every free corner is crossed by a curve
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ch5_stability(path: Path) -> None:
    """Stability regions of Euler, Heun, RK4, implicit Euler, and the stiff demo."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), width_ratios=[1, 1.15])

    x = np.linspace(-4.5, 2.5, 420)
    y = np.linspace(-3.3, 3.3, 400)
    z = x[None, :] + 1j * y[:, None]
    for tableau, role in ((ode.RK4, "rk4"), (ode.HEUN, "heun"), (ode.EULER, "euler")):
        abs_r = np.abs(ode.stability_function(tableau, z))
        viz.stability_region(ax1, x, y, abs_r, viz.COLORS[role], tableau.name)
    abs_r = np.abs(ode.stability_function(ode.IMPLICIT_EULER, z))
    violet = viz.COLORS["implicit_euler"]
    viz.stability_region(ax1, x, y, abs_r, violet,
                         "implicit Euler (stable outside)", fill=False,
                         linestyle="--")  # fmt: skip
    ax1.axhline(0, color=viz.COLORS["level"], linewidth=0.8)
    ax1.axvline(0, color=viz.COLORS["level"], linewidth=0.8)
    ax1.set(
        xlabel="Re z",
        ylabel="Im z",
        aspect="equal",
        title=r"Stability regions $|R(z)| \leq 1$, $z = \lambda\,\delta t$",
    )
    ax1.legend(fontsize=8, loc="upper left")

    lam, t_end = 1000.0, 2.0
    a = lam**2 / (1 + lam**2)

    def exact(t):
        return a * np.cos(t) + a / lam * np.sin(t) + (1 - a) * np.exp(-lam * t)

    def stiff(t, u):
        return -lam * (u - np.cos(t))

    euler = ode.explicit_rk(ode.EULER)
    runs = [
        ("explicit Euler, |λ|δt = 1.9", viz.COLORS["euler"], "--", 1.9, False),
        ("explicit Euler, |λ|δt = 2.1", viz.COLORS["euler"], "-", 2.1, False),
        ("implicit Euler, |λ|δt = 20", violet, "-", 20.0, True),
    ]
    for label, color, style, q, implicit in runs:
        dt = t_end / round(lam * t_end / q)
        if implicit:
            t, u = ode.implicit_euler(
                -lam, (0, t_end), 1.0, dt, g=lambda s: lam * np.cos(s)
            )
        else:
            t, u = ode.integrate(euler, stiff, (0, t_end), 1.0, dt)
        err = np.maximum(np.abs(u[:, 0] - exact(t)), 1e-16)
        ax2.semilogy(t, err, style, color=color, linewidth=1.6, label=label)
    ax2.set(
        xlabel="t",
        ylabel="abs. error",
        ylim=(1e-12, 1e2),
        title=r"Stiff: $y' = -1000\,(y - \cos t)$",
    )
    ax2.legend(fontsize=8, loc="lower center")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ch6_newton_fractal(path: Path) -> None:
    """Basins of Newton's method for z^3 = 1, shaded by the number of steps."""
    from matplotlib.colors import to_rgb

    roots = np.exp(2j * np.pi * np.arange(3) / 3)
    basin, its = rt.newton_fractal(roots, resolution=800, maxiter=40)
    base = np.array([to_rgb(viz.COLORS[f"basin_{j}"]) for j in range(3)])
    shade = 1.0 - 0.75 * np.sqrt(np.minimum(its, 25) / 25)
    rgb = np.where(
        (basin >= 0)[..., None],
        base[np.maximum(basin, 0)] * shade[..., None] + (1 - shade[..., None]) * 0.1,
        0.15,
    )
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(rgb, extent=(-2, 2, -2, 2), interpolation="nearest")
    ax.plot(roots.real, roots.imag, "o", color=viz.SURFACE, markeredgecolor=viz.TEXT)
    ax.set_axis_off()
    ax.set_title("Newton's method for $z^3 = 1$: which root does each start reach?")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ch7_pagerank(path: Path) -> None:
    """PageRank of a small web graph with a link farm, and its rate alpha."""
    from matplotlib.collections import LineCollection

    # as in notebook 07: pages 34-36 and 37-39 only link to each other
    adj = eg.random_web_graph(40, links_per_page=3, seed=7)
    adj[34:] = 0.0
    adj[34:37, 37:40] = 1.0
    adj[37:40, 34:37] = 1.0
    alphas = [0.5, 0.85, 0.95, 0.99]
    runs = {a: eg.pagerank(adj, alpha=a, maxiter=10_000) for a in alphas}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), width_ratios=[1, 1.25])
    n = adj.shape[0]
    phi = 2 * np.pi * np.arange(n) / n
    pos = np.column_stack([np.cos(phi), np.sin(phi)])
    ranks = runs[0.85].ranks
    src, dst = np.nonzero(adj)
    ax1.add_collection(
        LineCollection(
            np.stack([pos[src], pos[dst]], axis=1),
            colors=viz.COLORS["faint"],
            linewidths=0.6,
            zorder=1,
        )
    )
    farm = np.arange(n) >= 34
    ax1.scatter(
        pos[:, 0],
        pos[:, 1],
        s=4000 * ranks,
        c=np.where(farm, viz.COLORS["link_farm"], viz.COLORS["page"]),
        edgecolors=viz.SURFACE,  # a halo in the card colour
        linewidths=0.8,
        zorder=2,
    )
    for i in np.argsort(ranks)[::-1][:5]:
        ax1.annotate(str(i), 1.13 * pos[i], ha="center", va="center", fontsize=9)
    ax1.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3), aspect="equal")
    ax1.axis("off")
    ax1.set_title("PageRank, α = 0.85 (orange: link farm)")

    for j, a in enumerate(alphas):
        ch = np.maximum(runs[a].changes, 1e-16)
        k = np.arange(1, len(ch) + 1)
        color = viz.COLORS[f"series_{j + 1}"]
        ax2.semilogy(k, ch, color=color, label=f"α = {a} ({len(ch)} steps)")
        ax2.semilogy(
            k,
            3 * ch[-1] * a ** (k - k[-1]),
            "--",
            linewidth=1.0,
            color=color,
            alpha=0.7,
        )
    ax2.set(
        xlabel="iteration k",
        ylabel=r"change $\|x_{k+1} - x_k\|_1$",
        ylim=(1e-11, 2),
        xlim=(0, 2100),
        title="Power iteration converges at rate α (dashed: α^k)",
    )
    ax2.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ch8_gflops(path: Path) -> None:
    """Stored GFLOP/s of the matmul loop orders, blocking and BLAS over n."""
    table = hw.load_results("matmul_sizes")
    meta = table.meta
    labels = {
        "ijk": "ijk",
        "ikj": "ikj",
        "blocked": f"blocked (b = {meta['best_block']})",
        "blas": "BLAS, 1 thread",
    }
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for variant, label in labels.items():
        n, g = table.series(variant)
        style = {"linestyle": "--", "linewidth": 2.2} if variant == "blas" else {}
        ax.plot(
            n,
            g,
            marker="" if variant == "blas" else "o",
            markersize=4,
            color=viz.COLORS[variant],
            label=label,
            **style,
        )
    for name, key in (("L2", "l2_bytes"), ("L3", "l3_bytes")):
        nc = (int(meta[key]) / 24) ** 0.5
        ax.axvline(nc, color=viz.TEXT_SECONDARY, linestyle=":", linewidth=1)
        ax.annotate(
            f"3 matrices\nfit in {name}",
            (nc, 0.32),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=8,
            color=viz.TEXT_SECONDARY,
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set(xlabel="n", ylabel="GFLOP/s (log)", ylim=(0.25, 120))
    ax.set_title("Matrix product: same 2n³ flops, different memory traffic")
    ax.legend(fontsize=8, loc="upper left", ncol=4)
    fig.text(
        0.99,
        0.01,
        f"{meta['cpu']}, one pinned core, {meta['date']}",
        ha="right",
        va="bottom",
        fontsize=7,
        color=viz.TEXT_SECONDARY,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    viz.setup_style()
    ASSETS.mkdir(exist_ok=True)
    figures = {
        "ch1_vplot.png": ch1_vplot,
        "ch2_runge.png": ch2_runge,
        "ch2_compression.png": ch2_compression,
        "ch3_error_vs_cost.png": ch3_error_vs_cost,
        "ch4_hilbert.png": ch4_hilbert,
        "ch5_stability.png": ch5_stability,
        "ch6_newton_fractal.png": ch6_newton_fractal,
        "ch7_pagerank.png": ch7_pagerank,
        "ch8_gflops.png": ch8_gflops,
    }
    wanted = sys.argv[1:]
    for name, draw in figures.items():
        if wanted and not any(name.startswith(w) for w in wanted):
            continue
        draw(ASSETS / name)
        print(f"wrote {ASSETS / name}")


if __name__ == "__main__":
    main()
