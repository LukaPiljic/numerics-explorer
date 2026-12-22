"""Shared plotting style and helpers for all notebooks.

Colors: the first four slots of a colorblind-validated categorical palette.
They are assigned by role, so "naive" has the same color in every chapter.

Convergence plots are drawn in the notebooks themselves (each chapter needs a
different layout); loglog_reference and empirical_order are the shared parts,
fast_mode tells notebooks to shrink their work in CI (NUMPROG_FAST=1),
and experiment lays out an interactive experiment as one card (controls,
figure, "What to notice"), styled by notebooks/numerics.css.

Light and dark: setup_style() picks one of three palettes (see THEMES) from
marimo's display theme and rebinds the module colours (BLUE ... SURFACE) and
the COLORS roles in place, so notebooks keep writing viz.COLORS["naive"] or
viz.TEXT and get the colour for the current theme. The values above are the
light palette.
"""

import html
import os
import sys
from collections.abc import Sequence
from typing import Any

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from numpy.typing import ArrayLike

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
VIOLET = "#8e5bd0"
GRAY = "#8a8985"
TEXT = "#17160f"  # --nx-text in notebooks/numerics.css
TEXT_SECONDARY = "#5d5b53"  # --nx-muted
SURFACE = "#ffffff"  # the experiment card (--nx-surface), so figures sit flush

# Fixed role -> color mapping, identical in every notebook
COLORS = {
    # shared neutrals: guide lines and backgrounds, never data series
    "guide": "#999999",  # zero lines, unit circles, thresholds and their labels
    "faint": "#cfcdc8",  # context drawn behind the data (initial state, grids)
    "shade": "#efeeea",  # background bands
    "highlight": "#eef4fc",  # background of a selected panel
    "class_0_region": "#f6d3c4",  # decision regions (light ORANGE and BLUE)
    "class_1_region": "#cfe0f5",
    "stable": BLUE,
    "naive": ORANGE,
    "pairwise": AQUA,
    "reference": GRAY,
    "level": GRAY,  # constant levels drawn as lines (eps, u, noise σ, axes)
    # chapter 1: the fields of a double, rounding, conditioning
    "sign": ORANGE,
    "exponent": BLUE,
    "mantissa": AQUA,
    "machine_number": BLUE,
    "rounding": ORANGE,  # a value x and the machine number it rounds to
    "spacing": BLUE,
    "forward_difference": BLUE,
    "best_h": ORANGE,
    "x_minus_1": BLUE,
    "x_squared_minus_1": ORANGE,
    "sqrt_x": AQUA,
    "stochastic": BLUE,
    "nearest": ORANGE,
    "stochastic_mean": AQUA,
    # chapter 2: node choice
    "equidistant": ORANGE,
    "chebyshev": BLUE,
    "spline": AQUA,
    # chapter 2: polynomial bases
    "monomial": ORANGE,
    "lagrange": BLUE,
    "newton": AQUA,
    # chapter 2: least squares
    "normal": ORANGE,
    "qr": BLUE,
    "train": BLUE,
    "test": ORANGE,
    # chapter 2: Fourier transforms
    "dft": ORANGE,
    "fft": BLUE,
    "fft_iterative": VIOLET,  # drawn dashed; dct (also VIOLET) is never on this plot
    "numpy": AQUA,
    "dct": VIOLET,
    # chapter 2: schemes and single-figure roles
    "result": ORANGE,  # the entry a triangle scheme computes
    "added_node": BLUE,  # what a new node adds (table entries, interpolant)
    "previous_fit": GRAY,
    "selection": GRAY,  # the value a slider picks, drawn as a line
    "derivative_bound": GRAY,
    "lsq_fit": BLUE,
    "lsq_residual": ORANGE,
    "butterfly_sum": BLUE,
    "butterfly_diff": ORANGE,
    "bit_reversal": GRAY,
    "values_only": ORANGE,
    "hermite": BLUE,
    "unregularized": ORANGE,
    "ridge": BLUE,
    "l_curve": GRAY,
    "l_curve_corner": AQUA,
    "resolved": BLUE,
    "aliased": ORANGE,
    "spectrum": BLUE,
    "natural_spline": ORANGE,
    "signal": GRAY,
    "impulse_response": ORANGE,
    "filtered": BLUE,
    "circular": ORANGE,
    "bezier": BLUE,
    "control_polygon": GRAY,
    "casteljau_1": AQUA,
    "casteljau_2": ORANGE,
    "casteljau_3": VIOLET,
    "slider_lambda": VIOLET,
    # chapter 3: quadrature rules
    "trapezoid": ORANGE,
    "simpson": BLUE,
    "romberg": AQUA,
    "gauss": VIOLET,
    "halton": BLUE,  # quasi-Monte Carlo (never next to simpson)
    "monte_carlo": VIOLET,  # never next to gauss
    "adaptive": AQUA,  # adaptive Simpson: each accepted value is a Romberg step
    # chapter 4: direct solvers
    "nopivot": ORANGE,
    "pivot": BLUE,
    "error": ORANGE,
    "residual": BLUE,
    "condition": VIOLET,
    "loops": ORANGE,
    "vectorized": BLUE,
    "refactor": ORANGE,
    "factor_once": BLUE,
    # chapter 5: ODE methods (one-step and multistep never share a plot)
    "euler": ORANGE,
    "heun": AQUA,
    "rk4": BLUE,
    "implicit_euler": VIOLET,
    "midpoint": ORANGE,
    "ab2": BLUE,
    "bs3": AQUA,
    "dp5": VIOLET,
    "verlet": AQUA,  # symplectic Störmer-Verlet, plotted against RK4
    "ab3": AQUA,  # Adams-Bashforth 3 and 4 share no plot with Heun or RK4
    "ab4": VIOLET,
    "gauss_rk": ORANGE,  # implicit Gauss and Radau IIA Runge-Kutta methods
    "radau_2": BLUE,
    "radau_3": AQUA,
    # chapter 6: iterative methods (relaxation and Krylov in separate panels)
    "richardson": VIOLET,
    "jacobi": ORANGE,
    "gauss_seidel": AQUA,
    "sor": BLUE,
    "steepest_descent": ORANGE,
    "cg": BLUE,
    "pcg_sgs": AQUA,
    "pcg_ssor": VIOLET,
    "dense_lu": ORANGE,
    "dense_lapack": AQUA,
    "bisection": ORANGE,
    "secant": AQUA,
    "newton_root": BLUE,
    "gradient_descent": ORANGE,
    "momentum": AQUA,
    "gmres": BLUE,
    "gmres_restart": ORANGE,
    "bicgstab": AQUA,
    "regula_falsi": ORANGE,
    "illinois": BLUE,
    "newton_damped": AQUA,
    "basin_0": ORANGE,
    "basin_1": BLUE,
    "basin_2": AQUA,
    # chapter 7: eigenvalues
    "power": BLUE,
    "inverse_iteration": ORANGE,
    "rqi": BLUE,
    "lanczos": ORANGE,  # plotted against power iteration
    "symmetric": BLUE,
    "nonsymmetric": ORANGE,
    "gershgorin": BLUE,
    "eigenvalue": ORANGE,
    "series_1": ORANGE,
    "series_2": BLUE,
    "series_3": AQUA,
    "series_4": VIOLET,
    "page": BLUE,
    "link_farm": ORANGE,
    # chapter 8: matmul variants (recursive shares AQUA with blocked and is
    # drawn dashed; the palette has no fifth slot) and 2D memory orders
    "ijk": ORANGE,
    "ikj": BLUE,
    "jki": VIOLET,
    "blocked": AQUA,
    "recursive": AQUA,
    "blas": GRAY,
    "row_major": ORANGE,
    "hilbert": BLUE,
    "morton": AQUA,
    "peano": VIOLET,
    # chapter 8: speedup models against measurements
    "measured": ORANGE,
    "amdahl": BLUE,
    "gustafson": AQUA,
    # shared roles: work and waiting, a reference solution, methods and
    # quantities that several Part 1 chapters plot
    "compute": BLUE,
    "comm": ORANGE,
    "idle": "#d9d8d4",
    "blocks": BLUE,
    "truth": TEXT,
    "spectral": VIOLET,
    "mesh": "#4a4946",
    "l2": BLUE,
    "multigrid": AQUA,
    "energy": BLUE,
    "other": BLUE,
    "householder": ORANGE,
    "svd": GRAY,
    "abc": ORANGE,
}


# The light value of every colour above (module constants and COLORS) together
# with the grid colour, keyed by slot. setup_style() maps each light value to
# the same slot of the chosen theme, so COLORS keeps its roles in every theme.
_LIGHT_COLORS = dict(COLORS)

THEMES: dict[str, dict[str, str]] = {
    # white card (--nx-surface), ink aligned with --nx-text / --nx-muted
    "light": {
        "BLUE": BLUE, "ORANGE": ORANGE, "AQUA": AQUA, "VIOLET": VIOLET,
        "GRAY": GRAY, "TEXT": TEXT, "TEXT_SECONDARY": TEXT_SECONDARY,
        "SURFACE": SURFACE, "background": SURFACE, "grid": "#e4e3df",
        "guide": "#999999", "faint": "#cfcdc8", "shade": "#efeeea",
        "highlight": "#eef4fc", "class_0_region": "#f6d3c4",
        "class_1_region": "#cfe0f5", "idle": "#d9d8d4", "mesh": "#4a4946",
    },
    # the .dark-theme tokens of numerics.css; BLUE is the dark --nx-accent and
    # VIOLET is lifted to clear 3:1 on the dark card (validated as a set)
    "dark": {
        "BLUE": "#4c95ea", "ORANGE": ORANGE, "AQUA": AQUA, "VIOLET": "#a284e6",
        "GRAY": "#8f8e88", "TEXT": "#f1f0eb", "TEXT_SECONDARY": "#a8a69d",
        "SURFACE": "#1a1a18", "background": "none", "grid": "#2f2e2a",
        "guide": "#77766f", "faint": "#4a4944", "shade": "#242420",
        "highlight": "#1b2a3d", "class_0_region": "#4a2a1c",
        "class_1_region": "#1d3350", "idle": "#3a3935", "mesh": "#b5b3aa",
    },
    # theme unknown (marimo's "system" setting, which the kernel cannot
    # resolve): transparent figures, so the card shows through, with a mid-tone
    # ink that clears 4:1 on both cards and translucent neutrals
    "auto": {
        "BLUE": BLUE, "ORANGE": ORANGE, "AQUA": AQUA, "VIOLET": VIOLET,
        "GRAY": GRAY, "TEXT": "#7c7a73", "TEXT_SECONDARY": "#85837b",
        "SURFACE": "#ffffff", "background": "none", "grid": "#8a898533",
        "guide": "#8a8985", "faint": "#8a898566", "shade": "#8a89851f",
        "highlight": "#2a78d61f", "class_0_region": "#eb683440",
        "class_1_region": "#2a78d640", "idle": "#8a898559", "mesh": "#85837b",
    },
}  # fmt: skip

current_theme = "light"  # the palette setup_style() applied last


def _detect_theme() -> str:
    """'light', 'dark' or 'auto' from NUMPROG_THEME or marimo's display theme.

    marimo's public mo.app_meta().theme reports "system" as "light", so the
    raw setting is read from the running notebook's config to tell them apart.
    Outside marimo (scripts, tests, CI) the answer is 'light'.
    """
    env = os.environ.get("NUMPROG_THEME", "").strip().lower()
    if env:
        return "auto" if env == "system" else env
    if "marimo" not in sys.modules:  # never import marimo just to ask
        return "light"
    try:
        from marimo._runtime.context import get_context

        raw = get_context().marimo_config["display"]["theme"]
    except Exception:  # no running notebook, or marimo internals moved
        try:
            raw = sys.modules["marimo"].app_meta().theme
        except Exception:
            raw = "light"
    raw = (raw or "light").lower()
    return {"light": "light", "dark": "dark"}.get(raw, "auto")


def _apply_palette(name: str) -> dict[str, str]:
    """Rebind the module colours and COLORS (in place) to theme `name`."""
    global current_theme
    pal = THEMES[name]
    light = THEMES["light"]
    g = globals()
    for const in ("BLUE", "ORANGE", "AQUA", "VIOLET", "GRAY", "TEXT",
                  "TEXT_SECONDARY", "SURFACE"):  # fmt: skip
        g[const] = pal[const]
    # light value -> theme value; constants first, so a role equal to a
    # neutral by coincidence still follows its constant
    swap = {light[k]: pal[k] for k in light if k not in ("background", "grid")}
    for k in ("BLUE", "ORANGE", "AQUA", "VIOLET", "GRAY", "TEXT"):
        swap[light[k]] = pal[k]
    for role, value in _LIGHT_COLORS.items():
        COLORS[role] = swap.get(value, value)
    current_theme = name
    return pal


def fast_mode() -> bool:
    """True when the environment variable NUMPROG_FAST=1 is set.

    CI runs every notebook as a script; the heavier ones (chapters 3 and 4,
    bonus notebook 6) check this and use smaller problems, so the
    notebook test stays fast. The figures look rougher but every cell runs.
    """
    return os.environ.get("NUMPROG_FAST", "") == "1"


def setup_style(theme: str | None = None) -> None:
    """Set matplotlib defaults once per notebook: recessive grid, thin lines.

    theme is 'light', 'dark' or 'auto' (transparent, readable on both); None
    follows marimo's display theme ("system" -> 'auto') or the environment
    variable NUMPROG_THEME, and is 'light' outside marimo. The module colours
    and COLORS switch with it, so call setup_style() before drawing; after a
    theme change, re-run the cell that calls it (marimo then redraws every
    figure that uses viz).
    """
    name = (theme or _detect_theme()).lower()
    if name == "system":
        name = "auto"
    if name not in THEMES:
        raise ValueError(f"theme must be one of {sorted(THEMES)}, got {theme!r}")
    pal = _apply_palette(name)
    mpl.rcParams.update(
        {
            "figure.figsize": (7.5, 4.2),
            "figure.dpi": 110,
            "figure.facecolor": pal["background"],
            "figure.edgecolor": pal["background"],
            "savefig.facecolor": "auto",
            "savefig.edgecolor": "auto",
            "axes.facecolor": pal["background"],
            "axes.edgecolor": pal["TEXT_SECONDARY"],
            "axes.labelcolor": pal["TEXT"],
            "axes.titlecolor": pal["TEXT"],
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.prop_cycle": mpl.cycler(
                color=[pal["BLUE"], pal["ORANGE"], pal["AQUA"]]
            ),
            "grid.color": pal["grid"],
            "grid.linewidth": 0.8,
            "text.color": pal["TEXT"],
            "legend.labelcolor": pal["TEXT"],
            "patch.edgecolor": pal["TEXT"],
            "hatch.color": pal["TEXT_SECONDARY"],
            "boxplot.flierprops.markeredgecolor": pal["TEXT"],
            "boxplot.boxprops.color": pal["TEXT"],
            "boxplot.whiskerprops.color": pal["TEXT"],
            "boxplot.capprops.color": pal["TEXT"],
            "boxplot.medianprops.color": pal["ORANGE"],
            "xtick.color": pal["TEXT_SECONDARY"],
            "ytick.color": pal["TEXT_SECONDARY"],
            "xtick.labelcolor": pal["TEXT_SECONDARY"],
            "ytick.labelcolor": pal["TEXT_SECONDARY"],
            "lines.linewidth": 2.0,
            "lines.markersize": 5,
            "legend.frameon": False,
            "font.size": 10.5,
        }
    )


def loglog_reference(
    ax: Axes,
    x: ArrayLike,
    slope: float,
    anchor: Sequence[float],
    label: str | None = None,
) -> Line2D:
    """Draw a dashed reference line y = y0 * (x / x0)^slope.

    On log-log axes this is a straight line with the given slope, so measured
    data can be compared against an expected order like O(h) or O(eps / h).

    Args:
        ax: axes to draw on.
        x: x values where the line is drawn (only the range matters).
        slope: exponent of the power law.
        anchor: point (x0, y0) the line passes through.
        label: legend label.

    Returns:
        The created line.
    """
    x = np.asarray(x, dtype=np.float64)
    x0, y0 = anchor
    y = y0 * (x / x0) ** slope
    (line,) = ax.plot(
        x, y, linestyle="--", linewidth=1.2, color=COLORS["reference"], label=label
    )
    return line


def empirical_order(h: ArrayLike, err: ArrayLike) -> float:
    """Measured convergence order p in err ~ C * h^p.

    Fits a straight line through the points (log h, log err) by least squares
    and returns its slope. Used both in tests (to check an order) and in the
    notebooks (to annotate convergence plots).

    Args:
        h: step sizes (or 1 / number of points), all positive.
        err: corresponding errors, all positive.

    Cost: O(len(h)).
    """
    log_h = np.log(np.asarray(h, dtype=np.float64))
    log_err = np.log(np.asarray(err, dtype=np.float64))
    dh = log_h - log_h.mean()
    return float(np.sum(dh * (log_err - log_err.mean())) / np.sum(dh * dh))


def stability_region(
    ax: Axes,
    x: ArrayLike,
    y: ArrayLike,
    abs_r: ArrayLike,
    color: str,
    label: str | None = None,
    fill: bool = True,
    linestyle: str = "-",
    linewidth: float = 2.0,
) -> None:
    """Shade the stability region {|R(z)| <= 1} and draw its boundary |R| = 1.

    abs_r[i, j] = |R(x[j] + i y[i])| on the grid of chapter 5's
    stability plots (rows follow y). fill=False draws only the boundary, for
    methods that are stable outside a bounded set (implicit Euler) or for
    several overlapping regions. The legend entry is a broad translucent
    swatch for a filled region and a line in the boundary's style otherwise.

    Cost: one contour pass over the grid (two with fill).
    """
    if fill:
        ax.contourf(x, y, abs_r, levels=[0, 1], colors=[color], alpha=0.16)
    ax.contour(
        x, y, abs_r, levels=[1], colors=[color], linewidths=linewidth,
        linestyles=linestyle,
    )  # fmt: skip
    if label is None:
        return
    if fill:
        ax.plot([], [], color=color, linewidth=6, alpha=0.5, label=label)
    else:
        ax.plot([], [], linestyle=linestyle, color=color, linewidth=linewidth,
                label=label)  # fmt: skip


def experiment(
    controls: Sequence[Any],
    body: Any,
    note: Any,
    readout: tuple[str, str] | None = None,
) -> Any:
    """One interactive experiment as a card (notebooks/numerics.css).

    The controls sit in a bar docked to the top of the card, followed by the
    live readout (label, value) if given; then the figure(s) of `body` (one
    object or a sequence, stacked); then `note`, usually ``mo.md(...)``,
    under the heading "What to notice". Call it in the cell that reads the
    controls' values, and do not display the controls anywhere else.

    Motion (classes of the design system's motion layer, at the end of
    numerics.css): the card rises as one object (nx-reveal), a matplotlib
    figure is uncovered left to right (nx-wipe), the note fades in after
    the card (nx-reveal-fade). Other body parts, the controls and the
    readout get no motion class of their own.

    marimo is imported here, not at the top, because the package itself
    depends only on NumPy and matplotlib.
    """
    import marimo as mo

    def _html(obj: Any) -> str:
        return mo.as_html(obj).text

    bar = "".join(f'<div class="nx-ctl">{_html(c)}</div>' for c in controls)
    if readout is not None:
        label, value = readout
        bar += (
            '<div class="nx-readout">'
            f'<span class="nx-readout-label">{html.escape(label)}</span>'
            f'<span class="nx-readout-value">{html.escape(value)}</span>'
            "</div>"
        )
    parts = body if isinstance(body, list | tuple) else [body]
    figures = "".join(
        f'<div class="nx-wipe">{_html(p)}</div>'
        if isinstance(p, Figure)
        else f"<div>{_html(p)}</div>"
        for p in parts
    )
    return mo.Html(
        '<section class="nx-xcard nx-reveal">'
        f'<div class="nx-xbar">{bar}</div>'
        f'<div class="nx-xfig">{figures}</div>'
        '<div class="nx-notice nx-reveal-fade">'
        '<div class="nx-notice-h">What to notice</div>'
        f"{_html(note)}</div>"
        "</section>"
    )
