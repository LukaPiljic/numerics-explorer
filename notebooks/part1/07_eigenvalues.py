import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="Ch. 7 - Eigenvalues",
    css_file="../numerics.css",
    html_head_file="../chrome.html",
)


@app.cell
async def _():
    import sys

    import marimo as mo

    if sys.platform == "emscripten":
        # In the browser (Pyodide) the local package is not installed. The site
        # build (scripts/build_site.sh) puts its wheel next to this notebook.
        import micropip

        _wheel = "numprog-0.6.0-py3-none-any.whl"
        await micropip.install(
            str(mo.notebook_location() / "public" / _wheel), deps=False
        )

    from numprog import viz
    from numprog.part1.ch07_eigenvalues import decompositions as dc
    from numprog.part1.ch07_eigenvalues import eigen as eg

    return dc, eg, mo, viz


@app.cell
def _(eg, viz):
    import inspect

    import matplotlib.pyplot as plt
    import numpy as np

    viz.setup_style()
    FLOOR = 1e-16

    def sym_with_spectrum(spectrum, seed):
        """Q diag(spectrum) Q^T with a seeded random orthogonal Q.

        Q comes from the chapter's own givens_qr, so the true eigenpairs of
        every test matrix are known exactly: (spectrum[i], Q[:, i]).
        """
        _n = len(spectrum)
        _Q, _ = eg.givens_qr(np.random.default_rng(seed).standard_normal((_n, _n)))
        return _Q @ np.diag(spectrum) @ _Q.T, _Q

    return FLOOR, inspect, np, plt, sym_with_spectrum


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 7 · Symmetric Eigenvalue Problem

    An eigenpair of a square matrix $A$ is a direction $x \ne 0$ that $A$
    only stretches, $A x = \lambda x$. Eigenvalues are everywhere: the
    vibration modes of a bridge, the principal components of a data set,
    the stiffness of an ODE, the nodes of Gauss quadrature, the ranking of
    web pages. The chapter shows how to compute them without ever touching
    the characteristic polynomial: by iterating.

    **In this chapter**

    - why the characteristic polynomial is the wrong road, and why
      symmetric eigenvalues are nevertheless perfectly conditioned;
    - vector iterations: power iteration, a shift with and without
      inversion, and Rayleigh quotient iteration with its cubic speed;
    - the QR iteration with Givens rotations, Householder reduction, shifts
      and deflation: all eigenvalues at once;
    - tools around it: Gershgorin discs, QR as a linear solver, and the
      SVD with its best low-rank approximations.

    *Move the sliders, all plots update live.*
    """)
    return


@app.cell(hide_code=True)
def _(eg, mo, np, plt, viz):
    # four unit masses in a row, fixed between two walls by five springs
    _k = np.array([2.0, 1.0, 3.0, 1.0, 2.0])
    _K = np.diag(_k[:-1] + _k[1:]) - np.diag(_k[1:-1], 1) - np.diag(_k[1:-1], -1)
    _res = eg.qr_iteration(_K, compute_vectors=True)
    _omega = np.sqrt(_res.eigenvalues)
    _V = _res.eigenvectors * np.sign(_res.eigenvectors[0])  # first mass moves up

    _fig, _ax = plt.subplots(figsize=(7.5, 2.8))
    _pos = np.arange(1, 5)
    for _j in range(4):
        _ax.plot(
            np.r_[0, _pos, 5],
            np.r_[0, _V[:, _j], 0],
            "o-",
            color=viz.COLORS[f"series_{_j + 1}"],
            label=f"mode {_j + 1}: ω = {_omega[_j]:.3f}",
        )
    _ax.axhline(0, color=viz.COLORS["guide"], linewidth=0.6)
    _ax.set(
        xticks=range(6),
        xlabel="wall, masses 1–4, wall",
        ylabel="displacement",
        ylim=(-1.15, 0.85),
    )
    _ax.legend(fontsize=8, loc="lower center", ncol=4)
    _fig.tight_layout()

    mo.accordion(
        {
            "Where symmetric eigenproblems come from: masses on springs": mo.vstack(
                [
                    mo.md(rf"""
    Four equal masses $m = 1$ sit between two walls, joined by springs
    with constants $k = {", ".join(f"{_v:g}" for _v in _k)}$. Newton's law
    for the displacements $x(t)$ reads $x'' = -K x$ with the symmetric
    tridiagonal stiffness matrix $K$ ($K_{{ii}} = k_i + k_{{i+1}}$,
    $K_{{i,i+1}} = -k_{{i+1}}$). The ansatz $x(t) = c\,\cos(\omega t)$
    turns it into $K c = \omega^2 c$: an eigenvalue problem. The
    eigenvalues are the squared natural frequencies, the eigenvectors the
    mode shapes in which all masses swing in step. (Unequal masses give
    $K c = \omega^2 M c$, symmetric again after scaling with
    $M^{{-1/2}}$.)

    Computed with this chapter's `qr_iteration`: the frequencies are
    {", ".join(f"{_w:.3f}" for _w in _omega)}. The slowest mode moves all
    masses the same way; each faster one adds a sign change.
    """),
                    _fig,
                ]
            )
        }
    )
    return


@app.cell(hide_code=True)
def _(np, plt, viz):
    # the polynomial (x - 1)(x - 2) ... (x - 20): its roots are 1, ..., 20
    _coeffs = np.poly(np.arange(1, 21))
    _perturbed = _coeffs.copy()
    _perturbed[1] *= 1 + 1e-10  # relative change 1e-10 of the x^19 coefficient
    poly_roots = np.roots(_perturbed)

    _fig, _ax = plt.subplots(figsize=(7.5, 2.6))
    _ax.plot(
        np.arange(1, 21),
        np.zeros(20),
        "o",
        markerfacecolor="none",
        color=viz.COLORS["reference"],
        label="exact roots 1, …, 20",
    )
    _ax.plot(
        poly_roots.real,
        poly_roots.imag,
        "o",
        color=viz.COLORS["eigenvalue"],
        label="roots after a relative change of 1e-10 in one coefficient",
    )
    _ax.set(xlabel="real part", ylabel="imaginary part", ylim=(-3, 3))
    _ax.legend(fontsize=8, loc="upper left")
    _fig.tight_layout()
    poly_fig = _fig
    return poly_fig, poly_roots


@app.cell(hide_code=True)
def _(mo, np, poly_fig, poly_roots):
    mo.vstack(
        [
            mo.md(r"""
    ## 1. Problem and intuition

    Given a real symmetric $n \times n$ matrix $A = A^\top$, find its
    eigenvalues $\lambda_1, \dots, \lambda_n$ and eigenvectors. For symmetric
    matrices the answer is as nice as it gets (spectral theorem): all
    eigenvalues are real, and there is an orthonormal basis of eigenvectors
    $u_1, \dots, u_n$, so $A = U \Lambda U^\top$.

    **The textbook route is useless numerically.** On paper the eigenvalues
    are the roots of the characteristic polynomial $\det(A - \lambda I)$.
    But roots of a polynomial can be terribly conditioned in its coefficients
    (Chapter 1). J. H. Wilkinson's classic example is the harmless-looking
    polynomial with roots $1, 2, \dots, 20$. Change one
    coefficient by a relative $10^{-10}$, far below any measurement error:
    """),
            poly_fig,
            mo.md(
                rf"""
    Roots move by up to {np.max(np.abs(poly_roots.imag)):.2f} into the
    complex plane. The matrix $\operatorname{{diag}}(1, \dots, 20)$, in
    contrast, has perfectly conditioned eigenvalues. Forming the polynomial
    destroys information that the matrix still had. So all methods here work
    on the matrix itself and iterate. (Chapter 1, section 4.8, treats the
    same detour as a badly chosen split of a harmless problem.)
    """
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(eg, np, plt, sym_with_spectrum, viz):
    # a negative eigenvalue in second place: spectrum 5, -4, 1, and the
    # coefficient ratio c_2 / c_1 of the iterates in the eigenbasis
    _A, _Q = sym_with_spectrum([5.0, -4.0, 1.0], seed=3)
    _res = eg.power_iteration(
        _A, x0=_Q @ np.ones(3), tol=0.0, maxiter=6, keep_vectors=True
    )
    _c = _res.vectors @ _Q
    mech_neg = _c[:, 1] / _c[:, 0]
    # the same matrix deflated: the next power iteration finds -4
    mech_defl = eg.deflated_power_iteration(_A, 2).values

    # the Rayleigh quotient of the unit vectors (cos t, sin t) of a 2 x 2 matrix
    _R = np.array([[2.0, 1.0], [1.0, 3.5]])
    _eig = eg.qr_iteration(_R, compute_vectors=True)
    _t = np.linspace(0.0, np.pi, 361)
    _X = np.stack([np.cos(_t), np.sin(_t)])
    _rho = np.einsum("it,ij,jt->t", _X, _R, _X)
    _fig, _ax = plt.subplots(figsize=(7.0, 2.8))
    _ax.plot(np.degrees(_t), _rho, color=viz.COLORS["power"], label="ρ(cos t, sin t)")
    for _l, _name in zip(_eig.eigenvalues, ("λ_min", "λ_max"), strict=True):
        _ax.axhline(_l, color=viz.COLORS["reference"], linestyle="--", linewidth=1)
        # label in the middle, where the curve is far from both lines
        _ax.annotate(
            f"{_name} = {_l:.3f}",
            (100, _l),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color=viz.TEXT_SECONDARY,
        )
    for _j in range(2):
        _u = _eig.eigenvectors[:, _j] * np.sign(_eig.eigenvectors[1, _j] or 1.0)
        _ang = np.degrees(np.arctan2(_u[1], _u[0])) % 180
        _ax.plot(_ang, _eig.eigenvalues[_j], "o", color=viz.COLORS["eigenvalue"])
    _ax.set(
        xlabel="angle t of the unit vector [°]",
        ylabel="Rayleigh quotient",
        ylim=(_eig.eigenvalues[0] - 0.25, _eig.eigenvalues[1] + 0.4),
    )
    _ax.legend(fontsize=8, loc="upper left")
    _fig.tight_layout()
    mech_rayleigh_fig = _fig
    # an angle of 1e-4 to the top eigenvector: the quotient is off by its square
    _u, _v = _eig.eigenvectors[:, 1], _eig.eigenvectors[:, 0]
    _x = np.cos(1e-4) * _u + np.sin(1e-4) * _v
    mech_rq_err = float(_eig.eigenvalues[1] - _x @ _R @ _x)

    # QR as a solver: flops of the Givens rotations vs. LU, counted along
    # their loops (a rotation of two rows of length m costs 6 m flops)
    _n = 200
    _givens = sum((_n - 1 - _j) * 6 * (_n - _j) for _j in range(_n - 1))
    _lu = sum(2 * (_n - 1 - _j) ** 2 + (_n - 1 - _j) for _j in range(_n - 1))
    mech_flops = {"n": _n, "ratio": _givens / _lu, "givens": _givens / _n**3}

    # eigenvectors after the QR iteration, by inverse iteration with the
    # computed eigenvalues as shifts
    _S, _ = sym_with_spectrum([-2.0, 0.5, 1.0, 3.0, 4.5, 7.0], seed=13)
    _qr = eg.qr_iteration(_S, compute_vectors=True)
    _steps, _dev = [], []
    for _i, _l in enumerate(_qr.eigenvalues):
        _r = eg.inverse_iteration(_S, _l, x0=np.ones(6))
        _w = _qr.eigenvectors[:, _i]
        _steps.append(len(_r.values))
        _dev.append(min(np.linalg.norm(_r.vector - _w), np.linalg.norm(_r.vector + _w)))
    mech_after_qr = {"steps": max(_steps), "dev": max(_dev)}

    # the other order of the rotations: each row against the diagonal row k,
    # top to bottom; same R as givens_qr up to the signs of its rows
    _M = np.random.default_rng(14).standard_normal((5, 5))
    _R = _M.copy()
    _count = 0
    for _k in range(4):
        for _i in range(_k + 1, 5):
            _cs, _sn = eg.givens_rotation(_R[_k, _k], _R[_i, _k])
            _R[[_k, _i]] = np.array([[_cs, _sn], [-_sn, _cs]]) @ _R[[_k, _i]]
            _count += 1
    _R_pkg = eg.givens_qr(_M)[1]
    _signs = np.sign(np.diag(_R)) * np.sign(np.diag(_R_pkg))
    mech_order = {
        "count": _count,
        "dev": float(np.max(np.abs(_signs[:, None] * _R - _R_pkg))),
    }
    return (
        mech_after_qr,
        mech_defl,
        mech_flops,
        mech_neg,
        mech_order,
        mech_rayleigh_fig,
        mech_rq_err,
    )


@app.cell(hide_code=True)
def _(eg, np, plt, viz):
    # power iteration on two 2 x 2 matrices with the same eigenvectors (u_1 at
    # 30 degrees): lambda_2 = 1 (same sign) and lambda_2 = -2 (opposite sign)
    _phi = np.radians(30.0)
    _U = np.array([[np.cos(_phi), -np.sin(_phi)], [np.sin(_phi), np.cos(_phi)]])
    _x0 = np.array([np.cos(np.radians(105.0)), np.sin(np.radians(105.0))])
    _fig, _axes = plt.subplots(1, 2, figsize=(8.0, 3.5))
    mech_plane = []
    for _ax, _l2 in zip(_axes, (1.0, -2.0), strict=True):
        _A = _U @ np.diag([3.0, _l2]) @ _U.T
        _res = eg.power_iteration(_A, x0=_x0, tol=0.0, maxiter=6, keep_vectors=True)
        _X = np.array(_res.vectors)
        _c = _X @ _U  # coefficients in the eigenbasis
        _tan = _c[:, 1] / _c[:, 0]  # signed: the side of the u_1 line
        mech_plane.append(
            {
                "steps": len(_X) - 1,
                "angles": np.degrees(np.arctan(np.abs(_tan))),
                "tan_ratio": float(np.median(_tan[1:] / _tan[:-1])),
            }
        )
        _t = np.linspace(0.0, 2.0 * np.pi, 200)
        _ax.plot(np.cos(_t), np.sin(_t), color=viz.COLORS["guide"], linewidth=0.8)
        for _j, (_name, _col) in enumerate(
            (("$u_1$", viz.COLORS["eigenvalue"]), ("$u_2$", viz.COLORS["guide"]))
        ):
            _u = _U[:, _j]
            _ax.plot(
                [-1.3 * _u[0], 1.3 * _u[0]],
                [-1.3 * _u[1], 1.3 * _u[1]],
                color=_col,
                linewidth=1.2,
                linestyle="-" if _j == 0 else "--",
            )
            _ax.annotate(
                _name, 1.38 * _u, ha="center", va="center", fontsize=10, color=_col
            )
        for _k, _x in enumerate(_X):
            _ax.annotate(
                "",
                xy=_x,
                xytext=(0.0, 0.0),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": viz.COLORS["power"],
                    "alpha": 0.35 + 0.65 * _k / (len(_X) - 1),
                    "linewidth": 1.3,
                },
            )
            if _k < 3:
                _ax.annotate(
                    f"$x_{_k}$",
                    1.12 * _x,
                    ha="center",
                    va="center",
                    fontsize=10,
                    color=viz.TEXT_SECONDARY,
                )
        _ax.set_aspect("equal")
        _ax.set(xlim=(-1.5, 1.5), ylim=(-1.5, 1.5), xticks=[], yticks=[])
        _ax.grid(False)
        for _s in _ax.spines.values():
            _s.set_visible(False)
        _ax.set_title(rf"$\lambda_1 = 3,\ \lambda_2 = {_l2:g}$", fontsize=11)
    _fig.tight_layout()
    mech_plane_fig = _fig
    return mech_plane, mech_plane_fig


@app.cell(hide_code=True)
def _(eg, np, plt, sym_with_spectrum, viz):
    # one spectrum, one shift: which eigenvalue wins with and without inversion
    _spec = np.array([-1.5, 0.5, 1.8, 3.0, 5.2])
    _mu = 2.1
    _A, _ = sym_with_spectrum(_spec, seed=22)
    _p = eg.power_iteration(_A, shift=_mu)
    _i = eg.inverse_iteration(_A, _mu)
    _d = np.abs(_spec - _mu)
    _far, _near = int(np.argmax(_d)), int(np.argmin(_d))
    _fig, _axes = plt.subplots(1, 2, figsize=(9, 3.0), sharex=True)
    # the label of the winner goes to the side away from the line of mu
    for _ax, _h, _win, _lab, _side in (
        (_axes[0], _d, _far, "power iteration on A − μI: |λ − μ|", 1),
        (_axes[1], 1.0 / _d, _near, "inverse iteration: 1 / |λ − μ|", -1),
    ):
        _cols = [
            viz.COLORS["eigenvalue"] if _j == _win else viz.COLORS["reference"]
            for _j in range(len(_spec))
        ]
        _ax.vlines(_spec, 0.0, _h, colors=_cols, linewidth=2)
        _ax.scatter(_spec, _h, color=_cols, s=30, zorder=3)
        _ax.axvline(_mu, color=viz.TEXT, linewidth=1, linestyle="--")
        _ax.annotate(
            f"μ = {_mu:g}",
            (_mu, 1.1 * _h.max()),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=9,
            color=viz.TEXT,
        )
        _ax.annotate(
            f"wins: λ = {_spec[_win]:g}".replace("-", "−"),
            (_spec[_win], _h[_win]),
            xytext=(7 * _side, 0),
            textcoords="offset points",
            ha="left" if _side > 0 else "right",
            va="center",
            fontsize=9,
            color=viz.COLORS["eigenvalue"],
        )
        _ax.set(xlim=(-2.3, 6.0), ylim=(0, 1.25 * _h.max()), xlabel="eigenvalue λ of A")
        _ax.set_title(_lab, fontsize=10)
        _ax.grid(False)
    _fig.tight_layout()
    _rest = np.delete(_d, [_far])
    _rest_n = np.delete(_d, [_near])
    mech_shift = {
        "mu": _mu,
        "far": _spec[_far],
        "near": _spec[_near],
        "rate_far": float(_rest.max() / _d[_far]),
        "rate_near": float(_d[_near] / _rest_n.min()),
        "steps_far": len(_p.values),
        "steps_near": len(_i.values),
    }
    mech_shift_fig = _fig

    # RQI against inverse iteration on a larger matrix, same start vector and
    # tolerance: steps, leading-order flops (in units of n^3), eigenvalue found
    _n = 100
    _B, _ = sym_with_spectrum(np.arange(1.0, _n + 1), seed=40)
    _x0 = np.random.default_rng(41).standard_normal(_n)
    _lu, _solves = 2 / 3, 2 / _n  # one factorisation, one pair of solves
    mech_duel = {"n": _n, "tol": 1e-12, "rows": []}
    for _m in (40.01, 40.3, 40.45):
        _r = eg.inverse_iteration(_B, _m, x0=_x0, tol=mech_duel["tol"])
        _s = len(_r.values)
        mech_duel["rows"].append(
            (f"inverse iteration, $\\mu = {_m:g}$", _s, _lu + _s * _solves, _r.value)
        )
    _r = eg.rayleigh_quotient_iteration(_B, x0=_x0, tol=mech_duel["tol"])
    _s = len(_r.values)
    mech_duel["rows"].append(("RQI", _s, _s * (_lu + _solves), _r.value))
    mech_duel["break_even"] = (_s - 1) * _lu / _solves + _s
    return mech_duel, mech_shift, mech_shift_fig


@app.cell(hide_code=True)
def _(FLOOR, eg, np, plt, sym_with_spectrum, viz):
    # unshifted vs. shifted QR iteration on the same matrix: the entries
    # below the diagonal of the tridiagonal iterates
    _spec = np.array([8.0, 6.0, 3.0, 1.0])
    _A, _ = sym_with_spectrum(_spec, seed=21)
    _plain = eg.qr_iteration(_A, shift=False, keep_iterates=True)
    _wilk = eg.qr_iteration(_A, shift=True, keep_iterates=True)
    _ratios = _spec[1:] / _spec[:-1]

    _fig, (_ax1, _ax2) = plt.subplots(
        1, 2, figsize=(9, 3.3), width_ratios=[1.6, 1], sharey=True
    )
    # unshifted: entries below 1e-16 are left out
    _S = np.array([np.abs(np.diag(_T, -1)) for _T in _plain.iterates])
    _S = np.where(_S < FLOOR, np.nan, _S)
    _k = np.arange(len(_S))
    _k0 = 10  # anchor of the reference slopes, after the start-up phase
    for _i in range(3):
        _col = viz.COLORS[f"series_{_i + 1}"]
        _ax1.semilogy(
            _k,
            _S[:, _i],
            color=_col,
            linewidth=4,
            alpha=0.35,
            label=f"$|a_{{{_i + 2}{_i + 1}}}|$",
        )
        _ref = _S[_k0, _i] * _ratios[_i] ** (_k - _k0)
        _ax1.semilogy(
            _k,
            np.where(_ref < FLOOR, np.nan, _ref),
            "--",
            color=_col,
            linewidth=1.2,
            label=f"${_ratios[_i]:.2f}^k$",
        )
    _ax1.set(
        xlabel="QR step k (no shift)",
        ylabel="entry below the diagonal",
        ylim=(FLOOR / 3, 30),
    )
    _ax1.legend(fontsize=8, ncol=3, loc="upper right")
    # shifted: deflated entries are exact zeros (left out), tiny ones are
    # drawn at 1e-16
    _S2 = np.array([np.abs(np.diag(_T, -1)) for _T in _wilk.iterates])
    _S2 = np.where(_S2 == 0, np.nan, np.maximum(_S2, FLOOR))
    _k2 = np.arange(len(_S2))
    for _i in range(3):
        _ax2.semilogy(
            _k2, _S2[:, _i], "o-", markersize=4, color=viz.COLORS[f"series_{_i + 1}"]
        )
    _ax2.set(xlabel="QR step k (Wilkinson shift)", xticks=_k2)
    _fig.tight_layout()
    mech_qr = {
        "spec": _spec,
        "ratios": _ratios,
        "plain": _plain.iterations,
        "wilk": _wilk.iterations,
    }
    mech_qr_fig = _fig
    return mech_qr, mech_qr_fig


@app.cell(hide_code=True)
def _(eg, np, plt, viz):
    from matplotlib.colors import ListedColormap as _ListedColormap

    # a replay of givens_qr's loop (column by column, bottom-up, neighbouring
    # rows, skipping the rows below the last nonzero) that records which
    # rotation zeroes which entry
    def _replay(M):
        R, order = M.copy(), []
        for k in range(R.shape[0] - 1):
            below = np.flatnonzero(R[k + 1 :, k])
            if below.size == 0:
                continue
            for i in range(k + 1 + int(below[-1]), k, -1):
                c, s = eg.givens_rotation(R[i - 1, k], R[i, k])
                upper, lower = R[i - 1, k:].copy(), R[i, k:].copy()
                R[i - 1, k:] = c * upper + s * lower
                R[i, k:] = -s * upper + c * lower
                R[i, k] = 0.0
                order.append((i, k))
        return R, order

    _n = 5
    _rng = np.random.default_rng(15)
    _dense = _rng.standard_normal((_n, _n))
    _e = _rng.standard_normal(_n - 1)
    _tri = np.diag(_rng.standard_normal(_n)) + np.diag(_e, 1) + np.diag(_e, -1)
    _cmap = _ListedColormap(
        [viz.COLORS["shade"], viz.COLORS["faint"], viz.COLORS["series_2"]]
    )
    _fig, _axes = plt.subplots(1, 2, figsize=(7.6, 3.6))
    mech_givens = {"n": _n}
    _dev = 0.0
    for _ax, _name, _M in zip(
        _axes, ("dense", "tridiagonal"), (_dense, _tri), strict=True
    ):
        _R, _order = _replay(_M)
        _dev = max(_dev, float(np.max(np.abs(_R - eg.givens_qr(_M)[1]))))
        mech_givens[_name] = len(_order)
        # 0 = zero in A, 1 = entry kept, 2 = zeroed by a rotation
        _S = np.where(_M != 0, 1, 0)
        for _j, (_i, _k) in enumerate(_order, start=1):
            _S[_i, _k] = 2
            _ax.text(
                _k,
                _i,
                str(_j),
                ha="center",
                va="center",
                fontsize=11,
                color=viz.SURFACE,
            )
        _ax.imshow(_S, cmap=_cmap, vmin=0, vmax=2)
        for _i, _k in zip(*np.nonzero(_S == 1), strict=True):
            _ax.text(_k, _i, "×", ha="center", va="center", fontsize=10, color=viz.TEXT)
        _ax.set_xticks(np.arange(_n + 1) - 0.5, minor=True)
        _ax.set_yticks(np.arange(_n + 1) - 0.5, minor=True)
        _ax.grid(which="minor", color=viz.SURFACE, linewidth=2)
        _ax.grid(which="major", visible=False)
        _ax.tick_params(which="both", length=0)
        _ax.set_xticks([])
        _ax.set_yticks([])
        _ax.set_title(f"{_name}: {len(_order)} rotations", fontsize=10)
    _fig.tight_layout()
    mech_givens["dev"] = _dev
    mech_givens_fig = _fig
    return mech_givens, mech_givens_fig


@app.cell(hide_code=True)
def _(
    mech_after_qr,
    mech_defl,
    mech_duel,
    mech_flops,
    mech_givens,
    mech_givens_fig,
    mech_neg,
    mech_order,
    mech_plane,
    mech_plane_fig,
    mech_qr,
    mech_qr_fig,
    mech_rayleigh_fig,
    mech_rq_err,
    mech_shift,
    mech_shift_fig,
    mo,
):
    _neg_rows = "\n".join(
        f"    | {_k} | {_r:+.4f} | {(-0.8) ** _k:+.4f} |"
        for _k, _r in enumerate(mech_neg)
    )
    _duel_rows = "\n".join(
        f"    | {_name} | {_s} | {_c:.2f} $n^3$ | {_v:.0f} |"
        for _name, _s, _c, _v in mech_duel["rows"]
    )
    _rqi_steps = mech_duel["rows"][-1][1]
    mo.vstack(
        [
            mo.md(r"""
    ## 2. Mechanism

    **Power iteration.** Multiply a start vector by $A$ over and over and
    normalise: $x_{k+1} = A x_k / \lVert A x_k \rVert$. Number the
    eigenvalues by modulus, $|\lambda_1| \ge |\lambda_2| \ge \dots \ge
    |\lambda_n|$. In the eigenbasis, $x_0 = \sum_i c_i u_i$ becomes
    $A^k x_0 = \sum_i c_i \lambda_i^k u_i$, so the component of $\lambda_1$
    wins, provided it is strictly dominant, $|\lambda_1| > |\lambda_2|$.
    The other components shrink relative to it by $|\lambda_2 / \lambda_1|$
    per step: a ratio of $0.5$ gains a digit every three steps, a ratio of
    $0.99$ needs over 200 steps per digit. The special cases:

    - $c_1 = 0$ (no $u_1$ part in $x_0$): nothing creates one in exact
      arithmetic, and the iteration finds $\lambda_2$ instead;
    - $\lambda_2 < 0$: the error part flips its sign in every step but
      still shrinks by $|\lambda_2/\lambda_1|$ (see the aside);
    - $\lambda_2 = -\lambda_1$: no eigenvalue dominates, and the iterates
      swing between two directions forever;
    - $\lambda_1 = \lambda_2 = \dots = \lambda_r$ repeated: the iterates
      converge to the part of $x_0$ in that eigenspace, a valid
      eigenvector, but which one depends on $x_0$.
    """),
            mech_plane_fig,
            mo.md(rf"""
    Power iteration on two $2 \times 2$ matrices with the same eigenvectors,
    from {mech_plane[0]["angles"][0]:.0f}° off the $u_1$ line. Each step
    multiplies the tangent of that angle by {mech_plane[0]["tan_ratio"]:+.3f}
    (left) and {mech_plane[1]["tan_ratio"]:+.3f} (right): after
    {mech_plane[0]["steps"]} steps {mech_plane[0]["angles"][-1]:.2f}° and
    {mech_plane[1]["angles"][-1]:.1f}° are left, and on the right the
    iterates jump from one side of $u_1$ to the other.
    """),
            mo.accordion(
                {
                    "A negative eigenvalue in second place": mo.md(f"""
    Eigenvalues $5, -4, 1$ and a start vector with equal parts of all three
    eigenvectors. The table follows the ratio $c_2 / c_1$ of the second
    and first coefficient of $x_k$ in the eigenbasis: it alternates in
    sign and shrinks by $4/5$ per step, exactly $(-4/5)^k$.

    | step $k$ | measured $c_2/c_1$ | $(-0.8)^k$ |
    |---|---|---|
{_neg_rows}
    """)
                }
            ),
            mo.callout(
                mo.md(
                    "**Key idea.** Power iteration converges at the rate "
                    r"$|\lambda_2/\lambda_1|$: it is only as good as the gap "
                    "between the two largest eigenvalues in modulus."
                ),
                kind="info",
            ),
            mo.md(rf"""
    **The Rayleigh quotient** $\rho(x) = x^\top A x / x^\top x$ is the best
    eigenvalue estimate for a given vector. For symmetric $A$ its error is
    *quadratic* in the vector error: an angle of $10^{{-4}}$ to the
    eigenvector gives an eigenvalue error of {mech_rq_err:.1e} in the
    example below. (Our `power_iteration` records $\rho$ after every step:
    `values[k]` belongs to $x_{{k+1}}$. Texts that call the quotient of the
    start vector $\lambda^{{(0)}}$ have `values[k]` $= \lambda^{{(k+1)}}$.)
    """),
            mo.accordion(
                {
                    "Why λmin ≤ ρ(x) ≤ λmax": mo.vstack(
                        [
                            mo.md(r"""
    Write $x = \sum_i c_i u_i$ in the orthonormal eigenbasis. Then
    $$\rho(x) = \frac{\sum_i \lambda_i c_i^2}{\sum_i c_i^2},$$
    a weighted mean of the eigenvalues with weights $c_i^2 \ge 0$. A mean
    lies between the smallest and the largest value:
    $\lambda_{\min} \le \rho(x) \le \lambda_{\max}$, with equality on
    the left exactly for the eigenvectors of $\lambda_{\min}$ and on the
    right exactly for those of $\lambda_{\max}$. So
    $\lambda_{\max} = \max_x \rho(x)$ and
    $\lambda_{\min} = \min_x \rho(x)$, and every test vector gives a
    bound. Near an eigenvector $u_j$, with $x = u_j + e$ and
    $e \perp u_j$, the weights of the other eigenvalues are of order
    $\lVert e \rVert^2$, so $\rho(x) - \lambda_j = O(\lVert e \rVert^2)$:
    the flat top and bottom of the curve. Below: $\rho$ on the unit
    circle for $A = \begin{pmatrix} 2 & 1 \\ 1 & 3.5 \end{pmatrix}$; the
    dots are the eigenvectors.
    """),
                            mech_rayleigh_fig,
                        ]
                    )
                }
            ),
            mo.md(rf"""
    **Cost and stopping.** One step is one matrix-vector product: $O(n^2)$
    for a dense matrix, proportional to the number of nonzeros for a sparse
    one. `power_iteration` stops when the residual
    $\lVert A x - \rho x \rVert$ drops below `tol` times
    $\lVert A \rVert_F$; scaling it by $\lVert A x \rVert$ instead is just
    as common and tests the same thing.

    **More than one eigenpair.** Once $(\lambda_1, u_1)$ is known,
    $A - \lambda_1 u_1 u_1^\top$ has the same eigenvectors, with
    $\lambda_1$ replaced by 0 (Hotelling's deflation), so a second power
    iteration finds $\lambda_2$. For the matrix of the aside above
    (eigenvalues $5, -4, 1$), `deflated_power_iteration` returns
    {mech_defl[0]:.6f} and then {mech_defl[1]:.6f}. Each round inherits
    the errors of the earlier ones; [the bonus
    notebook](../07_bonus_eigenvalues/), section 2, measures it.
    """),
            mo.md(r"""
    **A shift without inversion.** $A - \mu I$ has the eigenvalues
    $\lambda_i - \mu$, so power iteration on it finds the eigenvalue
    *farthest* from $\mu$, at rate
    $\max_{j \ne i} |\lambda_j - \mu| / |\lambda_i - \mu|$. A well placed
    shift speeds it up (it pushes the runner-up towards 0), and a shift
    beyond the midpoint of the spectrum turns the iteration to the other
    end. But only the two ends can be reached, and at the midpoint both
    ends are equally far: nothing converges (section 3.2).
    `power_iteration(A, shift=mu)` does this and reports eigenvalues of $A$.

    **Shift and invert.** $(A - \mu I)^{-1}$ has the same eigenvectors as $A$
    and eigenvalues $1 / (\lambda_i - \mu)$. The eigenvalue closest to the
    shift $\mu$ becomes by far the largest, so power iteration on
    $(A - \mu I)^{-1}$, called **inverse iteration**, finds *any* eigenvalue
    we aim at, at rate $|\lambda_\text{near} - \mu| / |\lambda_\text{next} -
    \mu|$. Nobody inverts: $A - \mu I$ is LU-factored once (Chapter 4) and
    every step is two triangular solves. That $A - \mu I$ is nearly singular
    is no problem but the point: the solve error lies almost entirely along
    the wanted eigenvector.
    """),
            mech_shift_fig,
            mo.md(rf"""
    One $5 \times 5$ matrix, one shift $\mu = {mech_shift["mu"]:g}$. Power
    iteration on $A - \mu I$ finds ${mech_shift["far"]:g}$ at rate
    {mech_shift["rate_far"]:.3f} in {mech_shift["steps_far"]} steps; inverse
    iteration finds ${mech_shift["near"]:g}$ at rate
    {mech_shift["rate_near"]:.3f} in {mech_shift["steps_near"]} steps.
    Sections 3.1 and 3.2 move $\mu$ live.
    """),
            mo.callout(
                mo.md(
                    "**Key idea.** The shift chooses the eigenvalue: without "
                    "inversion the farthest one (only the two ends of the "
                    "spectrum), with inversion the nearest one (any of them)."
                ),
                kind="info",
            ),
            mo.md(r"""
    **Rayleigh quotient iteration (RQI)** updates the shift in every step
    with the current Rayleigh quotient. Better vector, better shift, better
    vector: for symmetric $A$ the error is cubed in every step. The price is
    a new LU per step, and the eigenvalue it lands on is decided by the
    start vector, not by us.
    """),
            mo.accordion(
                {
                    "RQI or inverse iteration? Count the flops": mo.md(rf"""
    One LU costs $\tfrac23 n^3$ flops, a pair of triangular solves $2n^2$:
    a new factorisation is as expensive as $n/3$ steps with the old one.
    Inverse iteration factors once, RQI in every step. On a symmetric
    matrix with $n = {mech_duel["n"]}$ and the eigenvalues
    $1, 2, \dots, {mech_duel["n"]}$, with the same start vector and the
    residual tolerance {mech_duel["tol"]:.0e}:

    | method | steps | flops | finds $\lambda$ = |
    |---|---|---|---|
{_duel_rows}

    With its {_rqi_steps} factorisations the RQI run costs as much as inverse
    iteration with about {mech_duel["break_even"]:.0f} steps, more than even
    the poorest shift in the table needs. So a decent
    guess $\mu$ is worth more than cubic convergence, and it also decides
    which eigenvalue comes out. RQI pays off when no such guess exists and
    any eigenpair will do, or as a last step or two that polishes an almost
    converged pair.
    """)
                }
            ),
            mo.md(rf"""
    The better the shift, the fewer steps inverse iteration needs. The best
    shifts are eigenvalues that another method has already computed, and
    this is a common way to get eigenvectors after the QR iteration below:
    with the computed eigenvalues of
    a $6 \times 6$ matrix as shifts, inverse iteration needed at most
    {mech_after_qr["steps"]} step(s) per eigenvector, and the vectors agree
    with the accumulated rotations of `qr_iteration` to
    {mech_after_qr["dev"]:.0e}.

    **QR iteration: all eigenvalues at once.** Factor $A_k = Q_k R_k$ and
    multiply in reverse order, $A_{{k+1}} = R_k Q_k = Q_k^\top A_k Q_k$. Each
    $A_k$ is similar to $A$ (same eigenvalues) and stays symmetric, and it is
    secretly power iteration on all columns at once: if all moduli differ,
    the entries below the diagonal decay like $|\lambda_{{i+1}} / \lambda_i|^k$,
    so $A_k$ tends to a diagonal matrix with the eigenvalues on its diagonal,
    sorted by modulus (two eigenvalues of equal modulus, such as $\pm 1$,
    never separate without a shift).

    Two tricks make it fast. A **shift** $\mu$ close to an eigenvalue
    ($A_k - \mu I = Q R$, $A_{{k+1}} = R Q + \mu I$) makes the last row
    vanish within a few steps; the Wilkinson shift, the eigenvalue of the
    trailing $2 \times 2$ block nearer to the corner, converges almost always
    cubically and at least quadratically.
    **Deflation** then cuts off the last row $m$ of the active block as soon
    as its off-diagonal entries are negligible next to the diagonal (our
    test: all below $\varepsilon\,(|a_{{mm}}| + |a_{{m-1,m-1}}|)$, with a
    floor of $\varepsilon^2 \lVert A \rVert_F$ for zero eigenvalues) and
    continues on the smaller block.
    """),
            mech_qr_fig,
            mo.md(rf"""
    Eigenvalues {", ".join(f"{_v:g}" for _v in mech_qr["spec"])}, after
    the Householder reduction. Without a shift each entry below the diagonal
    follows its own ratio ({", ".join(f"{_r:.2f}" for _r in mech_qr["ratios"])},
    dashed), and the slowest one needs {mech_qr["plain"]} steps. With the
    Wilkinson shift the bottom entry collapses within a few steps, the
    block shrinks, and {mech_qr["wilk"]} steps finish all of them (right:
    entries below $10^{{-16}}$ drawn at $10^{{-16}}$, deflated ones left out).
    """),
            mo.md(r"""
    **Givens rotations and tridiagonal form.** A Givens rotation acts on two
    rows (`givens_qr` uses neighbouring ones) and zeroes one entry below the
    diagonal. A dense
    matrix needs $n(n-1)/2$ of them per QR step, $O(n^3)$ work. A
    *tridiagonal* matrix has a single entry below the diagonal per column, so
    $n - 1$ rotations suffice, and $R Q$ is tridiagonal again. Each rotation
    then changes only a few entries: a QR step costs $O(n)$ if only the
    three diagonals are stored (our `qr_iteration` stores the full matrix
    and spends $O(n^2)$, which is also the cost when eigenvectors are
    accumulated). The rotations are applied to the rows and columns
    directly; forming each $G$ as an $n \times n$ matrix and multiplying
    would cost $O(n^3)$ per rotation: $O(n^4)$ per step for a tridiagonal
    matrix, $O(n^5)$ for a dense one.
    """),
            mech_givens_fig,
            mo.md(rf"""
    Each number is the rotation of `givens_qr` that zeroes this entry, using
    the row above it (a replay of its loop, same $R$
    {"exactly" if mech_givens["dev"] == 0 else f"to {mech_givens['dev']:.0e}"}).
    For $n = {mech_givens["n"]}$: {mech_givens["dense"]} rotations, column
    by column from the bottom up, against {mech_givens["tridiagonal"]} for
    the tridiagonal matrix, whose zeros below the diagonal are never
    touched.
    """),
            mo.accordion(
                {
                    "In which order the rotations go": mo.md(rf"""
    A rotation of rows $p$ and $q$ replaces both by combinations of the
    two, so an entry stays zero if it is zero in both rows. Clear the
    columns from left to right and rotate only rows $k$ to $n$ for column
    $k$: these rows already have zeros in columns $1, \dots, k - 1$, so no
    rotation can refill them. Within the column the order is free.

    One choice rotates each row $i > k$ against the diagonal row $k$, top
    to bottom. `givens_qr` rotates neighbouring rows from the bottom up
    instead, and skips the rows below the last nonzero entry, so a
    tridiagonal matrix needs one rotation per column. For a full
    $5 \times 5$ matrix both orders use {mech_order["count"]} rotations
    and give the same $R$ up to the signs of its rows (difference
    {mech_order["dev"]:.0e}).
    """)
                }
            ),
            mo.md(rf"""
    In practice $A$ is first reduced once to tridiagonal form by
    **Householder reflections** $H = I - 2 v v^\top$ (defined and drawn in
    Chapter 2, section 4.5b, with both choices of the mirror). Step $k$
    reflects the part of column $k$ below the diagonal onto its top entry
    with $H = \operatorname{{diag}}(I_k, H')$ and forms $H A H$, a similarity
    transform.

    $H$ must leave row $k$ alone: otherwise the multiplication
    from the right would refill the zeros, which is why the result is
    tridiagonal and not diagonal (section 4.8 shows it step by step). The
    $n - 2$ steps cost $\tfrac43 n^3$ flops when the symmetry is exploited;
    our `householder_tridiagonal` uses two one-sided updates and spends
    about $\tfrac{{10}}{{3}} n^3$. After that every QR step is cheap, and
    `qr_iteration` does this reduction by default. ($H'$ could also be
    built from $n - k - 1$ Givens rotations; one reflection zeroes the
    whole column at once.)

    **QR for linear systems.** The same rotations solve $A x = b$: they
    turn $A$ into $R$ and, applied to $b$ as they go, $b$ into $Q^\top b$;
    back substitution in $R x = Q^\top b$ finishes (`givens_solve`, the
    square case of Chapter 2's least squares). No pivoting is needed,
    because rotations are orthogonal and cannot blow entries up. The price:
    counted along the loops for $n = {mech_flops["n"]}$, the rotations cost
    {mech_flops["givens"]:.2f} $n^3$ flops, {mech_flops["ratio"]:.1f} times
    as much as LU; afterwards each right-hand side costs $O(n^2)$, as with
    LU.
    """),
            mo.accordion(
                {
                    "What each method costs": mo.md(rf"""
    | method | finds | once | per step |
    |---|---|---|---|
    | power iteration | largest $\lvert\lambda\rvert$ | – | $O(n^2)$: one $A x$ |
    | inverse iteration | $\lambda$ next to $\mu$ | LU, $O(n^3)$ | $O(n^2)$: 2 solves |
    | RQI | $\lambda$ near the start | – | $O(n^3)$: a new LU |
    | QR, full $A$ | all | – | $O(n^3)$: $n(n-1)/2$ rotations |
    | QR, tridiagonal | all | Householder, $O(n^3)$ | $O(n)$: $n - 1$ rotations |

    Every per-step cost falls with the number of nonzeros: on a
    tridiagonal matrix the product, the LU and the QR step all cost $O(n)$
    (with band storage; our dense `qr_iteration` spends $O(n^2)$). Hence
    the plan: once, make $A$ similar to a sparse matrix, then iterate.

    The reduction itself must not form its matrices. Building each $H$ as
    an $n \times n$ matrix and multiplying costs $O(n^3)$ per reflection,
    $O(n^4)$ in all (`householder_steps` does it for the film in 4.8);
    applied as $A - 2 v (v^\top A)$, a reflection costs $O(n^2)$ and the
    reduction $O(n^3)$. Reflections can also triangularise $A$ ($n - 1$
    of them give $A = QR$, Chapter 2), but inside every QR step that costs
    $O(n^3)$ again. For a single solve $A x = b$: LU about $\tfrac23 n^3$
    flops, Householder QR $\tfrac43 n^3$, Givens QR
    {mech_flops["givens"]:.2f} $n^3$ (counted above).
    """)
                }
            ),
            mo.md(r"""
    **Gershgorin discs** locate eigenvalues without computing them: every
    eigenvalue lies in the union of the discs with centres $a_{ii}$ and
    radii $r_i = \sum_{j \ne i} |a_{ij}|$. (Take an eigenvector with
    largest entry $|x_i|$; row $i$ of $Ax = \lambda x$ gives
    $|\lambda - a_{ii}| \le r_i$.) This works for any matrix. For a
    symmetric matrix whose discs all keep away from 0 it also bounds the
    condition number, $\kappa_2 = |\lambda|_{\max} / |\lambda|_{\min}
    \le \max_i (|a_{ii}| + r_i) / \min_i (|a_{ii}| - r_i)$
    (`gershgorin_condition_bound`). Section 4.4 draws the discs live.

    **Conditioning.** For symmetric $A$ and any perturbation $E$, every
    eigenvalue of $A + E$ lies within $\lVert E \rVert_2$ of an eigenvalue
    of $A$ (Bauer–Fike with an orthogonal eigenbasis; for symmetric $E$,
    Weyl's theorem even gives
    $|\lambda_i(A + E) - \lambda_i(A)| \le \lVert E \rVert_2$ for each $i$
    in sorted order). Symmetric eigenvalues are
    perfectly conditioned. For a non-symmetric matrix the bound carries the
    condition number of the eigenvector matrix, which can be huge. The
    eigen*vectors* are another matter: they turn by about
    $\lVert E \rVert_2 / \text{gap}$ (section 4.5).
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(dc, eg, inspect, mo):
    _funcs = [eg.power_iteration, eg.qr_iteration, dc.givens_solve, eg.pagerank]
    mo.vstack(
        [
            mo.md("""
    ## 3. Implementation

    All algorithms are implemented from scratch in the package `numprog`
    (`src/numprog/part1/ch07_eigenvalues/`) and tested in
    `tests/part1/ch07_eigenvalues/`.
    """),
            mo.accordion(
                {
                    f"`{_f.__module__.rsplit('.', 1)[-1]}.{_f.__name__}`": mo.md(
                        f"```python\n{inspect.getsource(_f)}```"
                    )
                    for _f in _funcs
                }
            ),
        ]
    )
    return


@app.cell
def _(eg, mo, np, sym_with_spectrum):
    SHIFT_SPECTRUM = np.array([-2.7, -0.9, 0.6, 2.2, 4.1, 6.5])
    SHIFT_A, _ = sym_with_spectrum(SHIFT_SPECTRUM, seed=11)
    # step counts with mu right next to (0.05 away from) and on an eigenvalue
    _d = 0.05
    _gaps = np.abs(SHIFT_SPECTRUM[:, None] - SHIFT_SPECTRUM[None, :])
    np.fill_diagonal(_gaps, np.inf)
    SHIFT_CLOSE = {
        "dist": _d,
        "rate": float(np.max(_d / (_gaps.min(axis=1) - _d))),
        "steps": [
            len(eg.inverse_iteration(SHIFT_A, _l + _s, maxiter=200).values)
            for _l in SHIFT_SPECTRUM
            for _s in (-_d, _d)
        ],
        "on": [
            len(eg.inverse_iteration(SHIFT_A, _l, maxiter=200).values)
            for _l in SHIFT_SPECTRUM
        ],
    }
    shift_mu = mo.ui.slider(
        start=-3.7,
        stop=7.5,
        step=0.05,
        value=1.9,
        label="shift μ",
        show_value=True,
    )
    mo.md(r"""
    ### 3.1 The shift picks the eigenvalue

    A fixed symmetric $6 \times 6$ matrix with eigenvalues
    $-2.7, -0.9, 0.6, 2.2, 4.1, 6.5$ (built as $Q \Lambda Q^\top$, so they
    are known exactly). Inverse iteration with shift $\mu$, always from the
    same random start vector. **Move the slider**: the eigenvalue nearest to
    $\mu$ is found, and the closer $\mu$ sits, the faster.
    """)
    return SHIFT_A, SHIFT_CLOSE, SHIFT_SPECTRUM, shift_mu


@app.cell(hide_code=True)
def _(FLOOR, SHIFT_A, SHIFT_CLOSE, SHIFT_SPECTRUM, eg, mo, np, plt, shift_mu, viz):
    _mu = shift_mu.value
    _res = eg.inverse_iteration(SHIFT_A, _mu, maxiter=200, keep_vectors=True)
    _X = _res.vectors[1:]
    _rho = np.einsum("ij,jk,ik->i", _X, SHIFT_A, _X)
    _resid = np.maximum(
        np.linalg.norm(_X @ SHIFT_A - _rho[:, None] * _X, axis=1), FLOOR
    )

    _dist = np.abs(SHIFT_SPECTRUM - _mu)
    _near, _next = np.argsort(_dist, kind="stable")[:2]
    _predicted = _dist[_near] / _dist[_next]
    # mu halfway between two eigenvalues: no eigenvalue is nearest
    _tie = bool(np.isclose(_dist[_near], _dist[_next]))
    # measured: median residual ratio above the rounding floor
    _ok = _resid[:-1] > 1e-11
    _ratios = _resid[1:][_ok] / _resid[:-1][_ok]
    _measured = float(np.median(_ratios[1:])) if _ratios.size > 2 else None

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(9, 3.4), width_ratios=[1, 1.2])
    # at a tie the two equally near eigenvalues are marked, neither as found
    _colors = [
        viz.COLORS["series_2"]
        if _tie and _i in (_near, _next)
        else viz.COLORS["eigenvalue"]
        if _i == _near and not _tie
        else viz.COLORS["reference"]
        for _i in range(len(SHIFT_SPECTRUM))
    ]
    if _tie and _res.converged:
        _found = f"{_res.value:.6f} (tie, converged after all)"
        _title = f"found λ = {_res.value:.6f} although μ is halfway"
    elif _tie:
        _found = "none (tie)"
        _title = (
            f"no eigenvalue found: μ is halfway between "
            f"{SHIFT_SPECTRUM[min(_near, _next)]:g} and "
            f"{SHIFT_SPECTRUM[max(_near, _next)]:g}"
        ).replace("-", "−")
    elif not _res.converged:
        _found = f"{_res.value:.6f} (not converged)"
        _title = f"estimate λ ≈ {_res.value:.6f}, not converged"
    else:
        _found = f"{_res.value:.6f}"
        _title = f"found λ = {_found}"
    _ax1.scatter(SHIFT_SPECTRUM, np.zeros(6), s=70, color=_colors, zorder=3)
    _ax1.axvline(_mu, color=viz.TEXT, linewidth=1.2, linestyle="--")
    _ax1.annotate(
        f"μ = {_mu:.2f}",
        (_mu, 0.75),
        xytext=(4, 0),
        textcoords="offset points",
        color=viz.TEXT,
        fontsize=9,
    )
    _ax1.set_title(
        _title,
        color=viz.TEXT if _tie else viz.COLORS["eigenvalue"],
        fontsize=10,
    )
    _ax1.set(xlim=(-4, 8), ylim=(-1, 1), yticks=[], xlabel="eigenvalues of A")
    _ax1.grid(False)
    _ax1.spines["left"].set_visible(False)

    _k = np.arange(1, len(_resid) + 1)
    _ax2.semilogy(
        _k,
        _resid,
        "o-",
        markersize=4,
        color=viz.COLORS["inverse_iteration"],
        label="residual ‖Ax − ρx‖",
    )
    _ax2.semilogy(
        _k,
        np.maximum(_resid[0] * _predicted ** (_k - 1), FLOOR),
        "--",
        linewidth=1.2,
        color=viz.COLORS["reference"],
        label=f"predicted rate {_predicted:.3f} per step",
    )
    _ax2.set(xlabel="iteration k", ylim=(FLOOR / 3, 10), xlim=(0, max(12, len(_k) + 1)))
    _ax2.legend(fontsize=8, loc="best")
    _fig.tight_layout()

    _rate_text = (
        f"measured rate {_measured:.3f} per step"
        if _measured is not None
        else "converged too fast to measure a rate"
    )
    _why = (
        "the rate is 1: μ is exactly halfway between two eigenvalues"
        if _tie
        else "the rate is close to 1: μ is almost halfway between two eigenvalues"
    )
    _status = (
        f"converged in {len(_resid)} steps"
        if _res.converged
        else f"**not converged** in {len(_resid)} steps ({_why})"
    )
    if _tie:
        _pair = (
            f"{SHIFT_SPECTRUM[min(_near, _next)]:.1f} and "
            f"{SHIFT_SPECTRUM[max(_near, _next)]:.1f} are equally near, "
            f"{_dist[_near]:.2f} away"
        )
    else:
        _pair = (
            f"Nearest eigenvalue {SHIFT_SPECTRUM[_near]:.1f}, next "
            f"{SHIFT_SPECTRUM[_next]:.1f}"
        )
    _on = max(SHIFT_CLOSE["on"])
    _on_text = f"{_on} step does" if _on == 1 else f"{_on} steps do"
    viz.experiment(
        [shift_mu],
        _fig,
        mo.md(f"""
    {_pair}:
    predicted rate $|\\lambda_\\text{{near}} - \\mu| / |\\lambda_\\text{{next}} - \\mu|$
    = {_predicted:.3f}, {_rate_text}; {_status}.

    The shift alone decides *which* eigenvalue comes out.
    With $\\mu$ only {SHIFT_CLOSE["dist"]:.2f} away from an eigenvalue the
    rate is at most {SHIFT_CLOSE["rate"]:.3f} and {min(SHIFT_CLOSE["steps"])}
    to {max(SHIFT_CLOSE["steps"])} steps reach the stopping tolerance;
    exactly on an eigenvalue {_on_text}. Halfway
    between two eigenvalues the rate
    is 1 and nothing converges.
    """),
        readout=("found λ", _found),
    )
    return


@app.cell
def _(eg, mo, np, sym_with_spectrum):
    PSHIFT_SPECTRUM = np.array([-3.0, -0.5, 1.5, 4.0])
    PSHIFT_A, PSHIFT_Q = sym_with_spectrum(PSHIFT_SPECTRUM, seed=12)
    # equal parts of all four eigenvectors in the start vector
    PSHIFT_X0 = PSHIFT_Q @ np.ones(4)
    # the best shift towards the largest eigenvalue sits in the middle of
    # the rest of the spectrum
    _best = (PSHIFT_SPECTRUM[0] + PSHIFT_SPECTRUM[-2]) / 2
    PSHIFT_STEPS = {
        _m: len(eg.power_iteration(PSHIFT_A, x0=PSHIFT_X0, shift=_m).values)
        for _m in (0.0, _best)
    }
    pshift_mu = mo.ui.slider(
        start=-3.0,
        stop=4.0,
        step=0.25,
        value=-1.0,
        label="shift μ",
        show_value=True,
    )
    _eigs = ", ".join(f"{_v:g}" for _v in PSHIFT_SPECTRUM)
    _mid = (PSHIFT_SPECTRUM[0] + PSHIFT_SPECTRUM[-1]) / 2
    mo.md(f"""
    ### 3.2 Shifting the power iteration

    The same idea without the inversion: power iteration on $A - \\mu I$ for
    a symmetric $4 \\times 4$ matrix with eigenvalues ${_eigs}$,
    from a start vector with equal parts of all eigenvectors. The shifted
    eigenvalues are $\\lambda_i - \\mu$, so the eigenvalue *farthest* from
    $\\mu$ wins. **Move the slider** across the midpoint ${_mid:g}$ of the
    spectrum.
    """)
    return PSHIFT_A, PSHIFT_SPECTRUM, PSHIFT_STEPS, PSHIFT_X0, pshift_mu


@app.cell(hide_code=True)
def _(
    FLOOR,
    PSHIFT_A,
    PSHIFT_SPECTRUM,
    PSHIFT_STEPS,
    PSHIFT_X0,
    eg,
    mo,
    np,
    plt,
    pshift_mu,
    viz,
):
    _mu = pshift_mu.value
    _maxiter = 300
    _res = eg.power_iteration(
        PSHIFT_A, x0=PSHIFT_X0, shift=_mu, maxiter=_maxiter, keep_vectors=True
    )
    _X = _res.vectors[1:]
    _rho = np.einsum("ij,jk,ik->i", _X, PSHIFT_A, _X)
    _resid = np.maximum(
        np.linalg.norm(_X @ PSHIFT_A - _rho[:, None] * _X, axis=1), FLOOR
    )
    _dist = np.abs(PSHIFT_SPECTRUM - _mu)
    _far, _second = np.argsort(_dist, kind="stable")[::-1][:2]
    _rate = _dist[_second] / _dist[_far]
    _tie = bool(np.isclose(_dist[_far], _dist[_second]))

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(9, 3.4), width_ratios=[1, 1.2])
    _colors = [
        viz.COLORS["eigenvalue"]
        if _i == _far and not _tie
        else viz.COLORS["power"]
        if _i in (_far, _second)
        else viz.COLORS["faint"]
        for _i in range(4)
    ]
    _ax1.bar(PSHIFT_SPECTRUM, _dist, width=0.35, color=_colors)
    _ax1.axvline(_mu, color=viz.TEXT, linewidth=1.2, linestyle="--")
    _ax1.axvline(
        (PSHIFT_SPECTRUM[0] + PSHIFT_SPECTRUM[-1]) / 2,
        color=viz.COLORS["guide"],
        linewidth=1,
        linestyle=":",
    )
    _ax1.annotate(
        f"μ = {_mu:.2f}",
        (_mu, 7.2),
        xytext=(4, 0),
        textcoords="offset points",
        color=viz.TEXT,
        fontsize=9,
    )
    _ax1.set(
        xlim=(-4, 5),
        ylim=(0, 8),
        xlabel="eigenvalue λ of A (dotted: midpoint)",
        ylabel="|λ − μ|",
    )
    _ax1.grid(False)

    _k = np.arange(1, len(_resid) + 1)
    _ax2.semilogy(
        _k,
        _resid,
        "-",
        color=viz.COLORS["power"],
        label="residual ‖Ax − ρx‖",
    )
    _ax2.semilogy(
        _k,
        np.maximum(_resid[0] * _rate ** (_k - 1), FLOOR),
        "--",
        linewidth=1.2,
        color=viz.COLORS["reference"],
        label=f"predicted rate {_rate:.3f} per step",
    )
    _ax2.set(xlabel="iteration k", ylim=(FLOOR / 3, 10), xlim=(0, _maxiter))
    _ax2.legend(fontsize=8, loc="upper right")
    _fig.tight_layout()

    if _tie:
        _status = (
            f"μ = {_mu:.2f} is the midpoint: {PSHIFT_SPECTRUM[0]:g} and "
            f"{PSHIFT_SPECTRUM[-1]:g} are both {_dist[_far]:.2f} away, the "
            f"shifted eigenvalues ±{_dist[_far]:.2f} have equal modulus, and "
            f"after {len(_resid)} steps the iteration has "
            f"{'converged after all' if _res.converged else 'not converged'}"
        )
        _found = "none (tie)"
    else:
        _status = (
            f"the farthest eigenvalue {PSHIFT_SPECTRUM[_far]:g} is found "
            f"({_res.value:.6f}) in {len(_resid)} steps at the predicted rate "
            f"{_dist[_second]:.2f} / {_dist[_far]:.2f} = {_rate:.3f}"
        )
        _found = f"{_res.value:.6f}"
    _steps0, _steps_best = PSHIFT_STEPS.values()
    _best = list(PSHIFT_STEPS)[1]
    _inner = " or ".join(f"${_v:g}$" for _v in PSHIFT_SPECTRUM[1:-1])
    viz.experiment(
        [pshift_mu],
        _fig,
        mo.md(f"""
    Right now {_status}.

    Left of the midpoint the iteration finds the largest eigenvalue, right
    of it the smallest: a shift without inversion only reaches the two ends
    of the spectrum, never {_inner}; inverse iteration (as in 3.1) reaches
    interior eigenvalues at will. Its use is speed. Unshifted, the largest eigenvalue
    needs {_steps0} steps; with $\\mu = {_best:g}$, the middle of the rest
    of the spectrum, the runner-ups ${PSHIFT_SPECTRUM[0]:g}$ and
    ${PSHIFT_SPECTRUM[-2]:g}$ are equally close and {_steps_best} steps
    suffice. Near the midpoint the rate approaches 1.
    """),
        readout=("reaches λ", _found),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Experiments

    Unless a section says otherwise, the symmetric test matrices with a
    prescribed spectrum (in 4.1–4.3 and 4.5) are built as
    $Q \Lambda Q^\top$ with a seeded random orthogonal $Q$ (from
    `givens_qr`), so true eigenvalues and eigenvectors are known exactly. Errors below
    $10^{-16}$ are drawn at $10^{-16}$.
    """)
    return


@app.cell(hide_code=True)
def _(FLOOR, eg, mo, np, plt, sym_with_spectrum, viz):
    _ratios = [0.5, 0.8, 0.9, 0.99]
    _iters = 60
    _tans = {}
    _fig, _ax = plt.subplots(figsize=(7.5, 4.2))
    for _j, _r in enumerate(_ratios):
        _A, _Q = sym_with_spectrum([1.0, _r, 0.3 * _r, 0.1], seed=21)
        # equal parts of all four eigenvectors in the start vector
        _x0 = _Q @ np.ones(4)
        # r = 0.99 runs longer, only to count the steps the note quotes
        _res = eg.power_iteration(
            _A,
            x0=_x0,
            tol=0.0,
            maxiter=_iters if _r < 0.99 else 4000,
            keep_vectors=True,
        )
        # tan = |part orthogonal to u1| / |part along u1|, accurate down to eps
        _along = _res.vectors @ _Q[:, 0]
        _ortho = np.linalg.norm(_res.vectors - np.outer(_along, _Q[:, 0]), axis=1)
        _tans[_r] = _ortho / np.abs(_along)
        _tan = _tans[_r][: _iters + 1]
        # the run may stop early once the residual is exactly 0
        _k = np.arange(len(_tan))
        _color = viz.COLORS[f"series_{_j + 1}"]
        _ax.semilogy(
            _k,
            np.maximum(_tan, FLOOR),
            "-",
            color=_color,
            label=f"|λ₂/λ₁| = {_r}",
        )
        _ax.semilogy(
            _k,
            np.maximum(_tan[0] * _r**_k, FLOOR),
            "--",
            linewidth=1.0,
            color=_color,
            alpha=0.7,
        )
    _ax.set(
        xlabel="iteration k",
        ylabel="tan of the angle to u₁",
        ylim=(FLOOR / 3, 10),
    )
    _ax.legend(fontsize=8, loc="lower left")
    _fig.tight_layout()
    _floor_half = int(np.argmax(_tans[0.5] < 1e-15))
    # 60 steps after the start-up, once only the r part is left
    _k_start = 20
    _digits_slow = float(
        np.log10(_tans[0.99][_k_start] / _tans[0.99][_k_start + _iters])
    )
    # how far each curve sits below its dashed line after the start-up
    _below = float(_tans[0.5][_k_start] / (_tans[0.5][0] * 0.5**_k_start))
    _to_1e12 = int(np.argmax(_tans[0.99] <= 1e-12))

    mo.vstack(
        [
            mo.md(r"""
    ### 4.1 Power iteration: the slope is $\log|\lambda_2 / \lambda_1|$

    Four $4 \times 4$ matrices with eigenvalues $1, r, 0.3r, 0.1$ for
    $r = |\lambda_2/\lambda_1| \in \{0.5, 0.8, 0.9, 0.99\}$, the same start
    vector (equal parts of all eigenvectors). The error measure is
    $\tan \angle(x_k, u_1)$, which shrinks by exactly $r$ per step once the
    $0.3r$ and $0.1$ parts have died out. Dashed: $r^k$.
    """),
            _fig,
            mo.md(rf"""
    **What to notice:** after a short start, in which the $0.3r$ and $0.1$
    parts still count, every curve runs parallel to its dashed line, a
    factor {_below:.3f} below it, so the slope on the log scale is exactly
    $\log r$. With $r = 0.5$ the floor comes after
    {_floor_half} steps; with $r = 0.99$, {_iters} steps after the start-up
    (from step {_k_start} to {_k_start + _iters}) gain only
    {_digits_slow:.2f} digits, and the same run continued reaches
    $10^{{-12}}$ only after {_to_1e12} steps. Power iteration is only as
    good as the gap between the two largest eigenvalues.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(FLOOR, eg, mo, np, plt, sym_with_spectrum, viz):
    _spectrum = np.array([-3.0, -1.2, 0.4, 1.0, 2.5, 3.1, 4.4, 6.0])
    _A, _Q = sym_with_spectrum(_spectrum, seed=31)
    _x0 = np.random.default_rng(32).standard_normal(8)
    _mu = 2.2  # near 2.5, next 3.1: rate 0.3 / 0.9 = 1/3 for the vector

    _inv = eg.inverse_iteration(_A, _mu, x0=_x0, tol=0.0, maxiter=30, keep_vectors=True)
    _rqi = eg.rayleigh_quotient_iteration(_A, x0=_x0, keep_vectors=True)
    _inv_target = _spectrum[np.argmin(np.abs(_spectrum - _mu))]
    rqi_target = _spectrum[np.argmin(np.abs(_spectrum - _rqi.value))]
    _inv_err = np.maximum(np.abs(_inv.values - _inv_target), FLOOR)
    _rqi_err = np.maximum(np.abs(_rqi.values - rqi_target), FLOOR)
    rqi_steps = int(np.argmax(_rqi_err <= 1e-14)) + 1

    def _vector_errors(res, value):
        # distance of each iterate to the true eigenvector's line
        _u = _Q[:, int(np.argmin(np.abs(_spectrum - value)))]
        _X = res.vectors
        return np.linalg.norm(_X - np.outer(_X @ _u, _u), axis=1)

    _e_rqi = _vector_errors(_rqi, rqi_target)
    _ok = (_e_rqi[1:] > 1e-14) & (_e_rqi[:-1] < 0.5)
    _cubic = (_e_rqi[1:] / _e_rqi[:-1] ** 3)[_ok]
    _e_inv = _vector_errors(_inv, _inv_target)
    _lin = float(np.median((_e_inv[1:] / _e_inv[:-1])[3:12]))
    _val = float(np.median((_inv_err[1:] / _inv_err[:-1])[3:12]))

    _fig, _ax = plt.subplots(figsize=(7.5, 4.0))
    _ax.semilogy(
        np.arange(1, len(_inv_err) + 1),
        _inv_err,
        "o-",
        markersize=4,
        color=viz.COLORS["inverse_iteration"],
        label=f"inverse iteration, fixed μ = {_mu}",
    )
    _ax.semilogy(
        np.arange(1, len(_rqi_err) + 1),
        _rqi_err,
        "s-",
        markersize=5,
        color=viz.COLORS["rqi"],
        label="Rayleigh quotient iteration",
    )
    _ax.set(
        xlabel="iteration k",
        ylabel="eigenvalue error |ρ_k − λ|",
        ylim=(FLOOR / 3, 10),
    )
    _ax.legend(fontsize=8)
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(r"""
    ### 4.2 Inverse iteration vs. Rayleigh quotient iteration: linear vs. cubic

    A symmetric $8 \times 8$ matrix, one random start vector for both.
    Inverse iteration keeps $\mu = 2.2$ (nearest eigenvalue 2.5, next 3.1);
    RQI takes the current Rayleigh quotient as its shift in every step.
    """),
            _fig,
            mo.md(rf"""
    **What to notice:** inverse iteration is a straight line, linear
    convergence; its eigenvalue error drops by $(0.3/0.9)^2 = 1/9$ per step,
    the square of the vector rate, because the Rayleigh quotient doubles the
    digits. RQI is a cliff: the number of correct digits roughly triples
    per step and it hits machine precision after {rqi_steps} steps. But it
    picked the eigenvalue {rqi_target:g} on its own, chosen by the start
    vector; inverse iteration went where $\mu$ told it to.
    """),
            mo.accordion(
                {
                    "Order or rate? Two ways of counting the same speed": mo.md(rf"""
    The *order* says how the new error depends on the old one
    ($e_{{k+1}} \approx C e_k^p$), the *rate* is the factor $C$ when $p = 1$.
    Measured on this run:

    - inverse iteration, vector error: $e_{{k+1}}/e_k \approx$ {_lin:.3f}
      (linear, rate $1/3$); eigenvalue error: ratio {_val:.3f}, linear again
      with rate $1/9$. Some texts call the eigenvalue convergence of the
      power iteration "quadratic" because its error is the *square* of the
      vector error. The order is still 1; what squares is the rate.
    - RQI, vector error: $e_{{k+1}}/e_k^3 =$
      {", ".join(f"{_c:.2f}" for _c in _cubic)}, of size one, while the
      error falls from {_e_rqi[0]:.1e} to machine precision. For symmetric
      $A$ the *vectors* converge cubically, not just the eigenvalue
      estimates. Statements that RQI vectors converge only linearly do not
      describe the symmetric case: the measured ratios to $e_k^3$ stay
      bounded.
    """)
                }
            ),
        ]
    )
    return


@app.cell
def _(eg, mo, np, sym_with_spectrum):
    FILM_SPECTRUM = np.array([6.0, 5.0, 3.0, 2.0, 1.0, 0.5])
    FILM_A, _ = sym_with_spectrum(FILM_SPECTRUM, seed=41)
    # the full dense matrix, without the Householder reduction, to see it all
    FILM = eg.qr_iteration(
        FILM_A, shift=False, keep_iterates=True, tridiagonalize=False
    )
    film_k = mo.ui.slider(
        start=0,
        stop=FILM.iterations,
        step=1,
        value=8,
        label="QR step k",
        show_value=True,
    )
    mo.md(r"""
    ### 4.3 QR iteration as a film

    A symmetric $6 \times 6$ matrix with eigenvalues $6, 5, 3, 2, 1, 0.5$,
    unshifted QR iteration $A_{k+1} = R_k Q_k$. Colour: $\log_{10}|a_{ij}|$.
    **Move the slider** through the iterates.
    """)
    return FILM, FILM_SPECTRUM, film_k


@app.cell(hide_code=True)
def _(eg, np):
    # Golub-Welsch matrix of gauss_legendre (chapter 3): zero diagonal, so its
    # eigenvalues, the Gauss nodes, come in pairs +-x of equal modulus
    _n = 20
    _j = np.arange(1, _n)
    _b = _j / np.sqrt(4.0 * _j**2 - 1.0)
    _J = np.diag(_b, 1) + np.diag(_b, -1)
    _plain = eg.qr_iteration(_J, shift=False, maxiter=1000)
    FILM_GAUSS = {
        "n": _n,
        "per_eig": eg.qr_iteration(_J, shift=True).iterations / _n,
        "plain_maxiter": 1000,
        "plain_converged": _plain.converged,
        "plain_steps": _plain.iterations,
    }
    return (FILM_GAUSS,)


@app.cell(hide_code=True)
def _(FILM, FILM_GAUSS, FILM_SPECTRUM, FLOOR, film_k, mo, np, plt, viz):
    from fractions import Fraction as _Fraction

    _k = film_k.value
    _M = FILM.iterates[_k]
    _n = _M.shape[0]
    _log = np.log10(np.where(_M == 0, np.nan, np.abs(_M)))

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(9.5, 4.0), width_ratios=[1, 1.15])
    _im = _ax1.imshow(np.ma.masked_invalid(_log), cmap="viridis", vmin=-16, vmax=1)
    for _i in range(_n):
        for _j in range(_n):
            if _M[_i, _j] != 0:
                _ax1.text(
                    _j,
                    _i,
                    f"{_M[_i, _j]:.1g}"
                    if abs(_M[_i, _j]) < 1e-3
                    else f"{_M[_i, _j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color=viz.TEXT if _log[_i, _j] > -6 else viz.SURFACE,
                )
    _ax1.set_xticks(range(_n))
    _ax1.set_yticks(range(_n))
    _ax1.grid(False)
    _ax1.set_title(f"A_k after k = {_k} steps")
    _fig.colorbar(_im, ax=_ax1, label="log10 |entry|", shrink=0.85)

    _below = [np.max(np.abs(np.tril(_A, -1))) for _A in FILM.iterates]
    _steps = np.arange(len(_below))
    _ax2.semilogy(
        _steps,
        np.maximum(_below, FLOOR),
        color=viz.COLORS["qr"],
        label="max |entry below the diagonal|",
    )
    _ax2.semilogy(
        _steps,
        np.maximum(_below[0] * (5 / 6) ** _steps, FLOOR),
        "--",
        linewidth=1.2,
        color=viz.COLORS["reference"],
        label="(5/6)^k, the slowest ratio λ₂/λ₁",
    )
    _ax2.axvline(_k, color=viz.TEXT_SECONDARY, linewidth=1)
    _ax2.set(xlabel="QR step k", ylim=(FLOOR / 3, 10))
    _ax2.legend(fontsize=8, loc="upper right")
    _fig.tight_layout()

    # row i (counted from 1) left of the diagonal decays like
    # (lambda_i / lambda_{i-1})^k; the step at which it drops below 1e-8
    _rates = [
        _Fraction(float(_a / _b)).limit_denominator(100)
        for _a, _b in zip(FILM_SPECTRUM[1:], FILM_SPECTRUM[:-1], strict=True)
    ]
    _hits = [
        int(np.argmax([np.max(np.abs(_A[_i, :_i])) < 1e-8 for _A in FILM.iterates]))
        for _i in range(1, _n)
    ]
    _order = np.argsort(_hits, kind="stable")
    _rate_txt = ", ".join(f"${_q}$ for row {_i + 2}" for _i, _q in enumerate(_rates))
    _hit_txt = ", ".join(f"row {_i + 2} at step {_hits[_i]}" for _i in _order)
    _plain = (
        "would never finish there (after "
        f"{FILM_GAUSS['plain_maxiter']} steps it has not converged): the "
        "nodes come in pairs $\\pm x_i$ of equal modulus, which never separate "
        "without a shift (section 2)."
        if not FILM_GAUSS["plain_converged"]
        else f"needs {FILM_GAUSS['plain_steps']} steps there."
    )

    viz.experiment(
        [film_k],
        _fig,
        mo.md(f"""
    Diagonal after {_k} steps: {", ".join(f"{_d:.4f}" for _d in np.diag(_M))}.
    The method stops after {FILM.iterations} steps, when everything below
    the diagonal is below eps · ‖A‖_F.

    Each row below the diagonal fades at its own rate: row $i$ decays like
    $(\\lambda_i / \\lambda_{{i-1}})^k$, which is {_rate_txt}. So the rows
    do not fade in order: they drop below $10^{{-8}}$ in the order
    {_hit_txt}. The diagonal turns into the spectrum, sorted by size.

    A shift close to an eigenvalue makes such a ratio tiny, which is why
    `gauss_legendre` (chapter 3) uses the shifted version: for
    {FILM_GAUSS["n"]} nodes about {FILM_GAUSS["per_eig"]:.1f} steps per
    eigenvalue. The unshifted iteration {_plain}
    """),
        readout=("max below diagonal", f"{_below[_k]:.1e}"),
    )
    return


@app.cell
def _(mo, np):
    GERSH_D = np.diag([1.0, 4.0, 6.0, 9.0])
    GERSH_E = np.array(
        [
            [0.0, 1.2, -0.8, 0.5],
            [0.9, 0.0, 1.5, -0.6],
            [-0.4, 1.1, 0.0, 1.3],
            [0.7, -1.0, 0.9, 0.0],
        ]
    )
    gersh_t = mo.ui.slider(
        start=0.0, stop=1.0, step=0.05, value=0.4, label="t", show_value=True
    )
    mo.md(r"""
    ### 4.4 Gershgorin discs

    $A(t) = D + t E$ with $D = \operatorname{diag}(1, 4, 6, 9)$ and a fixed
    non-symmetric $E$ with zero diagonal. The discs have centres $a_{ii}$
    and radii $r_i = t \sum_{j \ne i} |e_{ij}|$. Dots: the true eigenvalues
    (`np.linalg.eigvals`, only to measure; the matrix is not symmetric).
    **Move the slider.**
    """)
    return GERSH_D, GERSH_E, gersh_t


@app.cell(hide_code=True)
def _(GERSH_D, GERSH_E, dc, eg, gersh_t, mo, np, plt, viz):
    from matplotlib.patches import Circle

    _t = gersh_t.value
    _A = GERSH_D + _t * GERSH_E
    _c, _r = eg.gershgorin_discs(_A)
    _lam = np.linalg.eigvals(_A)

    _fig, _ax = plt.subplots(figsize=(7.5, 3.6))
    for _ci, _ri in zip(_c, _r, strict=True):
        _ax.add_patch(
            Circle(
                (_ci.real, _ci.imag),
                max(_ri, 0.04),
                facecolor=viz.COLORS["gershgorin"],
                alpha=0.15,
                edgecolor="none",
            )
        )
        _ax.add_patch(
            Circle(
                (_ci.real, _ci.imag),
                max(_ri, 0.04),
                fill=False,
                edgecolor=viz.COLORS["gershgorin"],
                linewidth=1.5,
            )
        )
    _ax.plot(
        _lam.real,
        _lam.imag,
        "o",
        color=viz.COLORS["eigenvalue"],
        markersize=6,
        zorder=3,
        label="eigenvalues",
    )
    _ax.set(
        xlim=(-2.5, 12.5),
        ylim=(-3.6, 3.6),
        xlabel="real part",
        ylabel="imaginary part",
        aspect="equal",
    )
    _ax.legend(fontsize=8, loc="upper right")
    _fig.tight_layout()

    # discs that touch no other disc: each must hold exactly one eigenvalue
    _dist = np.abs(_c[:, None] - _c[None, :])
    _touch = (_dist <= _r[:, None] + _r[None, :]) & ~np.eye(4, dtype=bool)
    _isolated = [_i for _i in range(4) if not _touch[_i].any()]
    _counts = [int(np.sum(np.abs(_lam - _c[_i]) <= _r[_i] + 1e-12)) for _i in _isolated]
    _inside = all(np.any(np.abs(_l - _c) <= _r + 1e-12) for _l in _lam)
    # the symmetric part D + t (E + E^T) / 2: a condition bound from its discs
    _S = GERSH_D + _t * (GERSH_E + GERSH_E.T) / 2
    try:
        _bound = dc.gershgorin_condition_bound(_S)
        _kappa_text = (
            "For the symmetric part $D + t\\,(E + E^\\top)/2$ its own "
            "Gershgorin discs (not drawn) give $\\kappa_2 \\le$ "
            f"{_bound:.2f}; the true value is "
            f"{np.linalg.cond(_S):.2f} (valid, but loose when a disc comes "
            "close to 0)."
        )
    except ValueError:
        _bound = None
        _kappa_text = (
            "For the symmetric part $D + t\\,(E + E^\\top)/2$ one of its own "
            "Gershgorin discs (not drawn) now contains 0, so they give no "
            "bound for $\\kappa_2$ (true "
            f"value {np.linalg.cond(_S):.2f})."
        )
    viz.experiment(
        [gersh_t],
        _fig,
        mo.md(f"""
    t = {_t:.2f}: {len(_isolated)} isolated disc(s), holding
    {", ".join(map(str, _counts)) or "–"} eigenvalue(s) each; every eigenvalue
    in the union of the discs: **{_inside}**. {_kappa_text}

    At $t = 0$ the discs are points on the eigenvalues.
    As $t$ grows they grow, the eigenvalues wander inside them (here they
    stay real for every $t$, but a non-symmetric matrix may also have
    complex pairs, which is why the discs are discs and not intervals), and
    the discs merge. Every eigenvalue always lies in the union, and a disc
    that touches no other contains exactly one eigenvalue. That is a cheap,
    guaranteed localisation, for example a proof that a *strictly* diagonally
    dominant matrix ($|a_{{ii}}| > r_i$ in every row) is invertible (no disc
    contains 0). For a symmetric matrix its Gershgorin discs bound the
    condition number from above, $\\kappa_2 \\le \\max_i (|a_{{ii}}| + r_i) /
    \\min_i (|a_{{ii}}| - r_i)$: use the outer ends of the discs, not the
    centres.
    """),
        readout=(
            "κ₂ bound (symmetric part)",
            "none" if _bound is None else f"{_bound:.2f}",
        ),
    )
    return


@app.cell(hide_code=True)
def _(mo, np, plt, sym_with_spectrum, viz):
    _lam = np.arange(1.0, 11.0)
    _S, _ = sym_with_spectrum(_lam, seed=51)
    _N = np.diag(_lam) + np.diag(np.full(9, 10.0), 1)
    _rng = np.random.default_rng(52)
    _dev = {"symmetric": [], "nonsymmetric": []}
    for _ in range(200):
        _E = _rng.standard_normal((10, 10))
        _E *= 1e-8 / np.linalg.norm(_E)  # ||E||_F = 1e-8, so ||E||_2 <= 1e-8
        for _key, _M in (("symmetric", _S), ("nonsymmetric", _N)):
            _ev = np.linalg.eigvals(_M + _E)
            # deviation of each perturbed eigenvalue from the nearest true one
            _near = _lam[np.argmin(np.abs(_ev[:, None] - _lam[None, :]), axis=1)]
            _dev[_key].append(_ev - _near)
    _dev = {_k: np.concatenate(_v) for _k, _v in _dev.items()}
    cond_max = {_k: float(np.max(np.abs(_v))) for _k, _v in _dev.items()}

    _lim = 1.15 * cond_max["nonsymmetric"]
    _fig, _axes = plt.subplots(1, 2, figsize=(9, 4.0), sharex=True, sharey=True)
    _titles = {
        "symmetric": "symmetric S + E",
        "nonsymmetric": "non-symmetric N + E",
    }
    # axes in units of 10^e, so no offset text crowds the titles
    _e = int(np.floor(np.log10(_lim)))
    _unit = f"$10^{{{_e}}}$"
    for _ax, _key in zip(_axes, ["symmetric", "nonsymmetric"], strict=True):
        _ax.plot(
            _dev[_key].real / 10.0**_e,
            _dev[_key].imag / 10.0**_e,
            ".",
            markersize=3,
            alpha=0.5,
            color=viz.COLORS[_key],
        )
        _ax.set(
            title=f"{_titles[_key]}: max |Δλ| = {cond_max[_key]:.1e}",
            xlabel=f"Re(λ̃ − λ) in units of {_unit}",
            xlim=(-_lim / 10.0**_e, _lim / 10.0**_e),
            ylim=(-_lim / 10.0**_e, _lim / 10.0**_e),
            aspect="equal",
        )
    _axes[0].set_ylabel(f"Im(λ̃ − λ) in units of {_unit}")
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(r"""
    ### 4.5 Conditioning: symmetric vs. non-symmetric

    Two matrices with the same eigenvalues $1, \dots, 10$: a symmetric $S$
    (built as $Q \Lambda Q^\top$) and an upper triangular $N$ with
    $1, \dots, 10$ on the diagonal and 10 on the superdiagonal. 200 random
    perturbations $E$ with $\lVert E \rVert_F = 10^{-8}$ each; shown is how
    far every eigenvalue of $M + E$ lies from the nearest true one, both
    panels on the same scale (eigenvalues measured with `np.linalg.eigvals`).
    """),
            _fig,
            mo.md(rf"""
    **What to notice:** the symmetric cloud is a dot at the origin. Its
    largest shift is {cond_max["symmetric"]:.1e}, below $\lVert E \rVert_2
    \le 10^{{-8}}$ as Bauer–Fike promises. The non-symmetric eigenvalues
    move by up to {cond_max["nonsymmetric"]:.1e}, about
    {cond_max["nonsymmetric"] / cond_max["symmetric"]:.0e} times more,
    because the eigenvectors of $N$ are nearly
    parallel. Symmetric eigen*values* are well conditioned (in the
    absolute sense: errors of size $\varepsilon \lVert A \rVert$); that is
    why this chapter can trust its eigenvalues to machine precision.
    Eigenvectors are a different matter: they are only as well determined
    as their eigenvalue is separated from the others.
    """),
        ]
    )
    return


@app.cell
def _(mo):
    evec_gap = mo.ui.slider(
        start=-6.0,
        stop=0.0,
        step=0.5,
        value=-3.0,
        label="gap δ = 10^",
        show_value=True,
    )
    evec_eta = mo.ui.slider(
        start=-8.0,
        stop=0.0,
        step=0.25,
        value=-4.0,
        label="perturbation η = 10^",
        show_value=True,
    )
    mo.md(r"""
    **Eigenvectors need a gap.** The eigenvalues are safe, the eigenvectors
    are not. Take $A = \operatorname{diag}(1, 1 + \delta)$, with
    eigenvectors $e_1$ and $e_2$, and perturb it by
    $E = \eta \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}$,
    $\lVert E \rVert_2 = \eta$. The eigenvalues of $A + E$ move by
    $\tfrac12 \bigl(\sqrt{\delta^2 + 4\eta^2} - \delta\bigr) \le \eta$; the
    eigenvectors turn by an angle $\varphi$ with
    $\tan 2\varphi = 2\eta/\delta$. Both are computed below with
    `qr_iteration` for a sweep of $\eta$ at the chosen gap.
    """)
    return evec_eta, evec_gap


@app.cell(hide_code=True)
def _(eg, evec_eta, evec_gap, mo, np, plt, viz):
    _delta = 10.0**evec_gap.value

    def _perturbed(eta):
        _r = eg.qr_iteration(
            np.array([[1.0, eta], [eta, 1.0 + _delta]]), compute_vectors=True
        )
        _move = float(np.max(np.abs(_r.eigenvalues - np.array([1.0, 1.0 + _delta]))))
        _v = _r.eigenvectors[:, 0]  # the eigenvector that was e_1
        return _move, float(np.arctan2(abs(_v[1]), abs(_v[0])))

    _etas = np.logspace(-8, 0, 65)
    _moves, _angles = np.array([_perturbed(_e) for _e in _etas]).T
    _eta = 10.0**evec_eta.value
    _move, _angle = _perturbed(_eta)

    _fig, _ax = plt.subplots(figsize=(7.5, 3.8))
    _ax.loglog(
        _etas,
        np.maximum(_moves, 1e-17),
        color=viz.COLORS["eigenvalue"],
        label="eigenvalue move |Δλ|",
    )
    _ax.loglog(
        _etas, _etas, "--", lw=1, color=viz.COLORS["reference"], label="η = ‖E‖₂"
    )
    _ax.loglog(
        _etas,
        _angles,
        color=viz.COLORS["power"],
        label="eigenvector angle φ [rad]",
    )
    _ax.axhline(np.pi / 4, color=viz.COLORS["guide"], lw=1, ls=":")
    _ax.annotate("45°", (1.5e-8, np.pi / 4 * 1.3), fontsize=8, color=viz.TEXT_SECONDARY)
    _ax.axvline(_delta, color=viz.COLORS["guide"], lw=1, ls=":")
    _ax.plot([_eta, _eta], [max(_move, 1e-17), _angle], "o", color=viz.TEXT, ms=5)
    _ax.set(xlabel="perturbation η", ylim=(1e-17, 3), xlim=(1e-8, 1))
    _ax.legend(fontsize=8, loc="lower right")
    _fig.tight_layout()

    _ratio = _eta / _delta
    viz.experiment(
        [evec_gap, evec_eta],
        _fig,
        mo.md(f"""
    Right now $\\eta/\\delta$ = {_ratio:.2g}: the eigenvalues moved by
    {_move:.2e} (at most $\\eta$ = {_eta:.1e}), the eigenvectors turned by
    {np.degrees(_angle):.3g}°. The orange curve never crosses the dashed
    line, whatever the gap. The blue one rises like $\\eta/\\delta$ and,
    once $\\eta$ passes the gap (dotted vertical line), saturates at 45°:
    the eigenvectors of $A + E$ have nothing to do with $e_1$ and $e_2$
    any more. So where $\\delta$ and $\\eta$ both go to 0, the limit of the
    eigenvectors depends on how $\\eta/\\delta$ behaves: at a double
    eigenvalue they are not continuous in $A$, although the eigenvalues
    are.
    """),
        readout=("angle φ", f"{np.degrees(_angle):.3g}°"),
    )
    return


@app.cell(hide_code=True)
def _(eg, mo, np, sym_with_spectrum, viz):
    # first-order perturbation: lambda(eps) of A + eps B against the tangent
    _A, _Q = sym_with_spectrum([-1.0, 0.5, 2.0, 3.5, 5.0], seed=61)
    _M = np.random.default_rng(62).standard_normal((5, 5))
    _B = (_M + _M.T) / 2
    _u = _Q[:, 3]  # eigenvector of 3.5
    _slope = float(_u @ _B @ _u)
    _eps = np.logspace(-1, -4, 7)
    _lam = np.array(
        [
            eg.qr_iteration(_A + _e * _B).eigenvalues[3]  # ascending: the 3.5
            for _e in _eps
        ]
    )
    _gap = np.abs(_lam - (3.5 + _eps * _slope))
    _order = viz.empirical_order(_eps, _gap)
    _norm_b = float(np.max(np.abs(np.linalg.eigvalsh(_B))))
    _rows = "\n".join(
        f"    | {_e:.0e} | {_l:.10f} | {_g:.2e} |"
        for _e, _l, _g in zip(_eps, _lam, _gap, strict=True)
    )

    # a defective eigenvalue: the 3 x 3 Jordan block of 2 with eps in the
    # bottom-left corner has the eigenvalues 2 + eps^(1/3) (cube roots of 1)
    _J = np.diag([2.0, 2.0, 2.0]) + np.diag([1.0, 1.0], 1)
    _eps_j = np.logspace(-3, -9, 4)
    _move_j = []
    for _e in _eps_j:
        _Je = _J.copy()
        _Je[2, 0] = _e
        _move_j.append(float(np.max(np.abs(np.linalg.eigvals(_Je) - 2.0))))
    _move_j = np.array(_move_j)
    _order_j = viz.empirical_order(_eps_j, _move_j)
    _rows_j = "\n".join(
        f"    | {_e:.0e} | {_m:.3e} | {_m / _e:.1e} |"
        for _e, _m in zip(_eps_j, _move_j, strict=True)
    )
    mo.vstack(
        [
            mo.accordion(
                {
                    "First-order perturbation: λ'(0) = uᵀBu": mo.md(rf"""
    Let $A u = \lambda u$ with $\lVert u \rVert = 1$ and differentiate
    $(A + \varepsilon B)\,x(\varepsilon) = \lambda(\varepsilon)\,x(\varepsilon)$
    at $\varepsilon = 0$: $B u + A x' = \lambda' u + \lambda x'$.
    Multiplying by $u^\top$ from the left removes the $x'$ terms
    ($u^\top A = \lambda u^\top$), so
    $$\lambda'(0) = \frac{{u^\top B u}}{{u^\top u}},$$
    a Rayleigh quotient of $B$. It lies between the extreme eigenvalues of
    $B$, so $|\lambda'(0)| \le \lVert B \rVert_2$: to first order no
    eigenvalue moves by more than $|\varepsilon|\,\lVert B \rVert_2$, the
    well-conditioning of section 2 once more.

    Checked on a symmetric $5 \times 5$ matrix with eigenvalue $3.5$ and a
    random symmetric $B$ ($\lVert B \rVert_2$ = {_norm_b:.3f},
    $u^\top B u$ = {_slope:.4f}):

    | $\varepsilon$ | $\lambda(\varepsilon)$ | distance to the tangent |
    |---|---|---|
{_rows}

    ($\lambda(\varepsilon)$ from `qr_iteration`, the tangent is
    $3.5 + \varepsilon\,u^\top B u$.) The distance to the tangent shrinks
    with slope {_order:.2f}: the remainder is $O(\varepsilon^2)$.
    """),
                    "Non-symmetric: a change of ε can move λ by ε^(1/3)": mo.md(rf"""
    Without symmetry there is no such bound, and at a *defective*
    eigenvalue (too few eigenvectors) the move is not even proportional to
    the change. Take the $3 \times 3$ Jordan block with eigenvalue 2 (ones
    on the superdiagonal) and put $\varepsilon$ into the bottom-left
    corner. The characteristic polynomial becomes
    $(2 - \lambda)^3 + \varepsilon$, so the triple eigenvalue splits into
    $2 + \varepsilon^{{1/3}}$ times the three cube roots of unity:

    | $\varepsilon$ | largest $\lvert\lambda - 2\rvert$ | ratio to $\varepsilon$ |
    |---|---|---|
{_rows_j}

    (`np.linalg.eigvals`, only to measure.) The log-log slope is
    {_order_j:.3f}, so a change of $10^{{-9}}$ moves the eigenvalues by
    {_move_j[-1]:.0e}. A $k \times k$ block gives $\varepsilon^{{1/k}}$.
    Close but distinct eigenvalues behave the same way once the change
    dominates their gap: for a $2 \times 2$ block with gap $\delta$, once
    $\varepsilon \gg \delta^2$.
    """),
                }
            ),
            mo.callout(
                mo.md(
                    "**Key idea.** Symmetric eigenvalues are always well "
                    "conditioned ($|\\Delta\\lambda| \\le \\lVert E \\rVert_2$); "
                    "an eigenvector is only as stable as the gap to its "
                    "neighbours."
                ),
                kind="info",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(eg, np):
    def web_graph_with_link_farm():
        """random_web_graph(40) plus a link farm on pages 34-39.

        Pages 34-36 link to 37-39 and back, nothing else; 5 links from the
        rest of the web point into the farm. A surfer inside alternates
        between the two halves (period 2), which gives S an eigenvalue -1.
        """
        _adj = eg.random_web_graph(40, links_per_page=3, seed=7)
        _adj[34:] = 0.0
        _adj[34:37, 37:40] = 1.0
        _adj[37:40, 34:37] = 1.0
        return _adj, np.arange(34, 40)

    WEB, FARM = web_graph_with_link_farm()
    ALPHAS = [0.5, 0.85, 0.95, 0.99]
    RANKS = {_a: eg.pagerank(WEB, alpha=_a, maxiter=10_000) for _a in ALPHAS}
    return ALPHAS, FARM, RANKS, WEB


@app.cell(hide_code=True)
def _(ALPHAS, FARM, RANKS, WEB, FLOOR, mo, np, plt, viz):
    from matplotlib.collections import LineCollection

    _n = WEB.shape[0]
    _phi = 2 * np.pi * np.arange(_n) / _n
    _pos = np.column_stack([np.cos(_phi), np.sin(_phi)])
    _ranks = RANKS[0.85].ranks
    _top = np.argsort(_ranks)[::-1][:5]
    _is_farm = np.isin(np.arange(_n), FARM)

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(10, 4.6), width_ratios=[1, 1.25])
    _src, _dst = np.nonzero(WEB)
    _ax1.add_collection(
        LineCollection(
            np.stack([_pos[_src], _pos[_dst]], axis=1),
            colors=viz.COLORS["faint"],
            linewidths=0.6,
            zorder=1,
        )
    )
    _ax1.scatter(
        _pos[:, 0],
        _pos[:, 1],
        s=4000 * _ranks,
        c=np.where(_is_farm, viz.COLORS["link_farm"], viz.COLORS["page"]),
        edgecolors=viz.SURFACE,
        linewidths=0.8,
        zorder=2,
    )
    for _i in _top:
        _ax1.annotate(
            str(_i),
            1.13 * _pos[_i],
            ha="center",
            va="center",
            fontsize=9,
            color=viz.TEXT,
        )
    _ax1.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3), aspect="equal")
    _ax1.text(
        0,
        -1.28,
        "node size ∝ rank at α = 0.85",
        ha="center",
        fontsize=9,
        color=viz.TEXT_SECONDARY,
    )
    _ax1.axis("off")

    for _j, _a in enumerate(ALPHAS):
        _ch = np.maximum(RANKS[_a].changes, FLOOR)
        _k = np.arange(1, len(_ch) + 1)
        _color = viz.COLORS[f"series_{_j + 1}"]
        _ax2.semilogy(_k, _ch, color=_color, label=f"α = {_a} ({len(_ch)} steps)")
        _ax2.semilogy(
            # 3x above the last change: the tail runs exactly parallel to alpha^k
            _k,
            3 * _ch[-1] * _a ** (_k - _k[-1]),
            "--",
            linewidth=1.0,
            color=_color,
            alpha=0.7,
        )
    _ax2.set(
        xlabel="iteration k",
        ylabel=r"change $\|x_{k+1} - x_k\|_1$",
        ylim=(1e-11, 2),
        xlim=(0, 2100),
    )
    _ax2.legend(fontsize=8, loc="upper right")
    _fig.tight_layout()

    def _top5(alpha):
        _r = RANKS[alpha].ranks
        return [(int(_i), float(_r[_i])) for _i in np.argsort(_r)[::-1][:5]]

    def _name(i):
        return f"**{i}** (farm)" if i in FARM else str(i)

    _rows = "\n".join(
        f"    | {_p + 1} | {_name(_a[0])} ({_a[1]:.3f}) "
        f"| {_name(_b[0])} ({_b[1]:.3f}) |"
        for _p, (_a, _b) in enumerate(zip(_top5(0.85), _top5(0.99), strict=True))
    )
    _share = {_a: float(RANKS[_a].ranks[FARM].sum()) for _a in ALPHAS}
    mo.vstack(
        [
            mo.md(r"""
    ### 4.6 ★ PageRank: the convergence rate is α

    A self-generated web of 40 pages: each links to 3 others, preferring
    low page numbers (so hubs emerge), and pages 34–39 form a *link farm*
    (orange): two groups of three that only link to each other's group.
    A random surfer follows a link with probability $\alpha$ and jumps to
    a random page otherwise. PageRank is
    the stationary distribution of that walk, the dominant eigenvector of
    the Google matrix $G = \alpha S^\top + (1 - \alpha)\,\tfrac1n \mathbf
    1 \mathbf 1^\top$ (eigenvalue 1).

    Here $S$ is the row-stochastic link
    matrix: row $i$ spreads page $i$'s weight evenly over its outgoing
    links, and a page without links spreads it evenly over all $n$ pages
    (so $G$ is column-stochastic and $x = Gx$). PageRank is computed by
    power iteration without
    ever forming $G$. Left: node size ∝ rank, top 5 labelled. Right: change
    per step, dashed $\alpha^k$ (shifted up by a factor 3 to stay visible).
    """),
            _fig,
            mo.md(f"""
    | place | α = 0.85 | α = 0.99 |
    |---|---|---|
{_rows}

    Rank held by the link farm: {_share[0.5]:.0%} (α = 0.5),
    {_share[0.85]:.0%} (α = 0.85), {_share[0.95]:.0%} (α = 0.95),
    {_share[0.99]:.0%} (α = 0.99).

    **What to notice:** every eigenvalue of $G$ except the 1 is $\\alpha$
    times an eigenvalue of $S$. A surfer trapped in the farm alternates
    between its two halves, which gives $S$ the eigenvalue $-1$, so here the
    second eigenvalue of $G$ has modulus exactly $\\alpha$ and the tails run
    parallel to $\\alpha^k$: α → 1 means power iteration with a ratio near 1,
    {len(RANKS[0.99].changes)} steps for α = 0.99. And the damping changes *what* is
    computed, not just how fast: the closer α is to 1, the more of the rank
    the farm traps, until it owns the top of the list. Google's α = 0.85 is a
    compromise between both effects.
    """),
        ]
    )
    return


@app.cell
def _(mo):
    pca_angle = mo.ui.slider(
        0, 175, step=5, value=30, label="angle [°]", show_value=True
    )
    pca_ratio = mo.ui.slider(
        1, 10, step=0.5, value=4, label="axis ratio", show_value=True
    )
    mo.md(r"""
    ### 4.7 ★ SVD and PCA from the symmetric eigensolver

    For any $A \in \mathbb{R}^{m \times n}$ the matrix $A^T A$ is symmetric
    positive semidefinite with eigenvalues $\sigma_i^2$: the squared
    **singular values** of $A$. Its eigenvectors are the right singular
    vectors $v_i$, and $u_i = A v_i / \sigma_i$. So the QR iteration of
    this chapter gives the SVD (`svd_via_eig`).

    **PCA** is the same computation on data: centre the $m$ samples (rows
    of $X \in \mathbb{R}^{m \times n}$), form the covariance
    $C = X_c^T X_c / (m-1)$ and diagonalise it
    (`pca`). The eigenvectors are the directions of largest variance, the
    eigenvalues the variances. Left: a generated point cloud; move the
    sliders and the principal axes follow.
    """)
    return pca_angle, pca_ratio


@app.cell(hide_code=True)
def _(eg, np):
    from numprog.part1.ch02_interpolation import fourier as ft

    # PCA of all 8 x 8 patches of chapter 2's test image (64 features)
    _img = ft.sample_image(256)
    pca_patches = _img.reshape(32, 8, 32, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    pca_patch_res = eg.pca(pca_patches)

    # singular values from 1 down to 1e-14: own route vs. a library SVD
    _rng = np.random.default_rng(5)
    pca_sigma = np.logspace(0, -14, 15)
    _U, _ = np.linalg.qr(_rng.standard_normal((40, 15)))
    _V, _ = np.linalg.qr(_rng.standard_normal((15, 15)))
    _A = _U @ np.diag(pca_sigma) @ _V.T
    pca_err_own = np.abs(eg.svd_via_eig(_A).s - pca_sigma) / pca_sigma
    pca_err_lib = np.abs(np.linalg.svd(_A, compute_uv=False) - pca_sigma) / pca_sigma
    return pca_err_lib, pca_err_own, pca_patch_res, pca_sigma


@app.cell(hide_code=True)
def _(
    FLOOR,
    eg,
    mo,
    np,
    pca_angle,
    pca_err_lib,
    pca_err_own,
    pca_patch_res,
    pca_ratio,
    pca_sigma,
    plt,
    viz,
):
    _th = np.deg2rad(pca_angle.value)
    _R = np.array([[np.cos(_th), -np.sin(_th)], [np.sin(_th), np.cos(_th)]])
    _Z = np.random.default_rng(6).standard_normal((400, 2))
    _X = (_Z * [pca_ratio.value, 1.0]) @ _R.T + [2.0, 1.0]
    _res = eg.pca(_X)

    _fig, _axes = plt.subplots(1, 3, figsize=(13, 4.0))
    _ax = _axes[0]
    _ax.scatter(_X[:, 0], _X[:, 1], s=6, color=viz.COLORS["reference"], alpha=0.5)
    for _i, _role in enumerate(("series_1", "series_2")):
        _v = _res.components[_i] * 2 * np.sqrt(_res.explained_variance[_i])
        _ax.annotate(
            "",
            xy=_res.mean + _v,
            xytext=_res.mean,
            arrowprops={"arrowstyle": "-|>", "color": viz.COLORS[_role], "lw": 2.5},
        )
    _lim = 3.2 * pca_ratio.value + 2
    _ax.set(
        xlim=(_res.mean[0] - _lim, _res.mean[0] + _lim),
        ylim=(_res.mean[1] - _lim, _res.mean[1] + _lim),
        aspect="equal",
        xlabel="feature 1",
        ylabel="feature 2",
        title=f"PC 1 explains {100 * _res.explained_variance_ratio[0]:.0f} %",
    )

    _cum = np.cumsum(pca_patch_res.explained_variance_ratio)
    _k95 = int(np.searchsorted(_cum, 0.95)) + 1
    _axes[1].plot(
        np.arange(1, 65), _cum, "o-", color=viz.COLORS["series_2"], markersize=3
    )
    _axes[1].axhline(0.95, color=viz.COLORS["reference"], linestyle="--", lw=1.2)
    _axes[1].axvline(_k95, color=viz.COLORS["reference"], linestyle="--", lw=1.2)
    _axes[1].set(
        xlabel="components kept",
        ylabel="cumulative explained variance",
        title="PCA of 8 × 8 image patches",
        ylim=(0, 1.02),
    )

    _axes[2].loglog(
        pca_sigma,
        np.maximum(pca_err_own, FLOOR),
        "o-",
        color=viz.COLORS["normal"],
        label="eigenvalues of AᵀA (own)",
    )
    _axes[2].loglog(
        pca_sigma,
        np.maximum(pca_err_lib, FLOOR),
        "o-",
        color=viz.COLORS["qr"],
        label="library SVD (works on A)",
    )
    viz.loglog_reference(
        _axes[2], pca_sigma, -2, (1.0, 2.2e-16), label="ε σ_max² / σ² (slope −2)"
    )
    # dotted, so the two reference slopes can be told apart
    viz.loglog_reference(
        _axes[2], pca_sigma, -1, (1.0, 2.2e-16), label="ε σ_max / σ (slope −1)"
    ).set_linestyle(":")
    _axes[2].set(
        xlabel="singular value σ",
        ylabel="relative error",
        ylim=(1e-17, 1e3),
        title="Forming AᵀA squares the condition",
    )
    _axes[2].invert_xaxis()
    _axes[2].legend(fontsize=8, loc="upper left")
    _fig.tight_layout()

    _lost = pca_sigma[pca_err_own > 1e-2]
    viz.experiment(
        [pca_angle, pca_ratio],
        _fig,
        mo.md(rf"""
    The arrows are the eigenvectors of the 2 × 2
    covariance, scaled by two standard deviations; they turn with the cloud
    and the first one explains more the more elongated the cloud is.

    The 8 × 8 patches of chapter 2's test image have 64 pixels, but
    {_k95} components already hold 95 % of the variance: most patches are
    flat or smooth, neighbouring pixels are strongly correlated, and the
    data lives near a low-dimensional subspace. This is the data-adapted
    cousin of the DCT compression in chapter 2: the basis is learned from
    the data instead of fixed in advance.

    Right: the price of the shortcut. $A^T A$ has condition
    $\kappa(A)^2$, and its eigenvalues $\sigma^2$ are only accurate to
    about $\varepsilon\,\sigma_{{\max}}^2$. Every singular value below
    $\sqrt{{\varepsilon}}\,\sigma_{{\max}} \approx 10^{{-8}}$ is lost
    completely (here σ ≤ {_lost.max() if _lost.size else 0:.0e}: relative
    error above 1 %). A library SVD never forms $A^T A$; it is backward
    stable, accurate to $\varepsilon\,\sigma_{{\max}}$ in absolute terms, so its
    relative error grows only like $\varepsilon/\sigma$ (slope −1) instead
    of $\varepsilon/\sigma^2$ (slope −2). Same lesson as the normal
    equations in chapter 2 (4.5): fine for the PCA of a covariance you need
    anyway, wrong when small singular values matter.
    """),
        readout=(
            "PC 1 explains",
            f"{100 * _res.explained_variance_ratio[0]:.0f} %",
        ),
    )
    return


@app.cell(hide_code=True)
def _(eg, mo, np, plt, viz):
    # the SVD as rotation, stretch, rotation: the unit circle and its image
    _M = np.array([[1.6, 0.9], [0.4, 1.1]])
    _svd = eg.svd_via_eig(_M)
    _t = np.linspace(0, 2 * np.pi, 200)
    _circle = np.stack([np.cos(_t), np.sin(_t)])
    _image = _M @ _circle
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(8.5, 3.6))
    _ax1.plot(*_circle, color=viz.COLORS["guide"])
    _ax2.plot(*_image, color=viz.COLORS["guide"])
    for _i, _role in enumerate(("series_1", "series_2")):
        _v, _u = _svd.Vt[_i], _svd.U[:, _i] * _svd.s[_i]
        for _ax, _w, _lab in (
            (_ax1, _v, f"v{_i + 1}"),
            (_ax2, _u, f"σ{_i + 1} u{_i + 1}"),
        ):
            _ax.annotate(
                "",
                xy=_w,
                xytext=(0, 0),
                arrowprops={"arrowstyle": "-|>", "color": viz.COLORS[_role], "lw": 2},
            )
            _ax.annotate(_lab, 1.08 * _w, color=viz.COLORS[_role], fontsize=9)
    for _ax, _title in ((_ax1, "unit circle, v₁ and v₂"), (_ax2, "its image under A")):
        _ax.set(aspect="equal", xlim=(-2.3, 2.3), ylim=(-2.3, 2.3), title=_title)
    _fig.tight_layout()
    mo.accordion(
        {
            "The geometry of the SVD, and what is not unique": mo.vstack(
                [
                    mo.md(rf"""
    $A = U \Sigma V^\top$ reads from right to left: $V^\top$ rotates (or
    reflects) the right singular vectors $v_i$ onto the axes, $\Sigma$
    stretches axis $i$ by $\sigma_i$, and $U$ turns the axes into the left
    singular vectors $u_i$. So $A$ maps the unit circle to an ellipse with
    semi-axes $\sigma_i u_i$; here $\sigma_1$ = {_svd.s[0]:.3f} and
    $\sigma_2$ = {_svd.s[1]:.3f} for
    $A = \begin{{pmatrix}} 1.6 & 0.9 \\ 0.4 & 1.1 \end{{pmatrix}}$.

    Not unique: each pair $(u_i, v_i)$ may flip its sign together
    ($u_i \sigma_i v_i^\top$ is unchanged), and for equal singular values
    any orthonormal basis of their subspace works. The order is fixed by
    convention, $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$; `svd_via_eig`
    also fixes the signs (the largest entry of each $v_i$ is positive), so
    its output is reproducible. Keeping only the $r$ nonzero $\sigma_i$
    gives the compact form $A = \sum_{{i \le r}} \sigma_i u_i v_i^\top$.
    """),
                    _fig,
                ]
            )
        }
    )
    return


@app.cell(hide_code=True)
def _(eg, mo):
    from numprog.part1.ch02_interpolation import fourier as _ft

    # the SVD of chapter 2's test image, computed once; the slider truncates
    SVD_IMAGE = _ft.sample_image(128)
    SVD_FULL = eg.svd_via_eig(SVD_IMAGE)
    svd_rank = mo.ui.slider(
        start=1, stop=32, step=1, value=8, label="rank k", show_value=True
    )
    mo.md(r"""
    **Low-rank approximation.** Cutting the SVD after $k$ terms,
    $A_k = \sum_{i \le k} \sigma_i u_i v_i^\top$
    (`low_rank_approximation`), gives the best matrix of rank $k$
    (Eckart–Young): $\lVert A - A_k \rVert_2 = \sigma_{k+1}$ and
    $\lVert A - A_k \rVert_F^2 = \sigma_{k+1}^2 + \dots + \sigma_r^2$. It
    stores $k(m + n + 1)$ numbers instead of $mn$. Below, the
    $128 \times 128$ test image of chapter 2 as a matrix.
    """)
    return SVD_FULL, SVD_IMAGE, svd_rank


@app.cell(hide_code=True)
def _(SVD_FULL, SVD_IMAGE, mo, np, plt, svd_rank, viz):
    _k = svd_rank.value
    _s = SVD_FULL.s
    _Ak = (SVD_FULL.U[:, :_k] * _s[:_k]) @ SVD_FULL.Vt[:_k]
    _m, _n = SVD_IMAGE.shape
    _err2 = float(np.linalg.norm(SVD_IMAGE - _Ak, 2))
    _errf = float(np.linalg.norm(SVD_IMAGE - _Ak))
    _tail = float(np.sqrt(np.sum(_s[_k:] ** 2)))
    _store = _k * (_m + _n + 1)
    # numerical rank: the singular values above 1e-6 sigma_1. svd_via_eig
    # resolves those reliably; below sqrt(eps) sigma_1 it returns the noise
    # of A^T A (right panel of 4.7), so they are not drawn
    _thresh = 1e-6
    _rank = int(np.sum(_s > _thresh * _s[0]))
    _floor = float(np.sqrt(np.finfo(float).eps) * _s[0])

    _fig, _axes = plt.subplots(1, 3, figsize=(11, 3.6), width_ratios=[1, 1, 1.3])
    for _ax, _img, _title in (
        (_axes[0], SVD_IMAGE, f"original (numerical rank {_rank})"),
        (_axes[1], _Ak, f"rank {_k}"),
    ):
        _ax.imshow(_img, cmap="gray", vmin=0, vmax=1)
        _ax.set(title=_title, xticks=[], yticks=[])
        _ax.grid(False)
    _j = np.arange(1, _rank + 1)
    _axes[2].semilogy(
        _j, _s[:_rank], "o-", ms=3, color=viz.COLORS["svd"], label="σⱼ > 10⁻⁶ σ₁"
    )
    _axes[2].axhline(
        _thresh * _s[0], color=viz.COLORS["guide"], lw=1, ls="--", label="10⁻⁶ σ₁"
    )
    _axes[2].semilogy(
        [_k + 1], [_err2], "o", ms=8, color=viz.COLORS["error"], label="‖A − A_k‖₂"
    )
    _axes[2].axvline(_k + 0.5, color=viz.COLORS["guide"], lw=1, ls=":")
    _axes[2].set(
        xlabel="index j",
        xlim=(0, 41),
        ylim=(0.1 * _thresh * _s[0], 2e2),
        title="singular values",
    )
    _axes[2].legend(fontsize=8, loc="upper right")
    _fig.tight_layout()

    viz.experiment(
        [svd_rank],
        _fig,
        mo.md(f"""
    Rank {_k}: $\\lVert A - A_k \\rVert_2$ = {_err2:.4g}, and
    $\\sigma_{{{_k + 1}}}$ = {_s[_k]:.4g}; the Frobenius error
    {_errf:.4g} equals $\\sqrt{{\\sigma_{{{_k + 1}}}^2 + \\dots}}$ =
    {_tail:.4g}. Storage {_store} numbers instead of {_m * _n}
    ({100 * _store / (_m * _n):.0f} %). The large, smooth shapes appear
    with the first few terms; edges and the fine stripes need many more,
    because each term is a product of one column and one row pattern.
    Unlike the DCT of chapter 2, the basis is computed from this very
    image, and no other rank-{_k} matrix is closer.

    The numerical rank {_rank} counts the $\\sigma_j$ above $10^{{-6}}\\sigma_1$.
    `svd_via_eig` works on $A^\\top A$ and cannot resolve singular values
    below $\\sqrt{{\\varepsilon}}\\,\\sigma_1 \\approx$ {_floor:.0e}, and
    those close to it only roughly (4.7, right panel), so the plot shows
    only the values above the threshold.
    """),
        readout=("storage", f"{100 * _store / (_m * _n):.0f} %"),
    )
    return


@app.cell
def _(dc, eg, mo, np):
    _rng = np.random.default_rng(81)
    _B = _rng.integers(-4, 5, size=(6, 6)).astype(float)
    HH_A = np.triu(_B) + np.triu(_B, 1).T  # a symmetric 6 x 6 matrix
    HH_STEPS = dc.householder_steps(HH_A)
    # the step-by-step film ends where the rank-1 update version ends
    HH_MATCH = float(np.max(np.abs(HH_STEPS[-1] - eg.householder_tridiagonal(HH_A)[0])))
    hh_k = mo.ui.slider(
        start=0,
        stop=len(HH_STEPS) - 1,
        step=1,
        value=1,
        label="step k",
        show_value=True,
    )
    mo.md(r"""
    ### 4.8 Householder reduction, step by step

    A symmetric $6 \times 6$ matrix with small integer entries, reduced to
    tridiagonal form by $n - 2 = 4$ reflections (`householder_steps`, which
    forms each $H = \operatorname{diag}(I_k, H')$ explicitly). Step $k$
    takes the part of column $k$ below the diagonal (outlined for the next
    step), reflects it onto its top entry, the sub-diagonal, and applies
    $H$ from both sides. Colour: $\log_{10}|a_{ij}|$, rows and columns
    counted from 1. **Move the slider.**
    """)
    return HH_A, HH_MATCH, HH_STEPS, hh_k


@app.cell(hide_code=True)
def _(HH_A, HH_MATCH, HH_STEPS, hh_k, mo, np, plt, viz):
    from matplotlib.patches import Rectangle

    _k = hh_k.value
    _M = HH_STEPS[_k]
    _n = _M.shape[0]
    _clean = np.where(np.abs(_M) < 1e-13 * np.max(np.abs(_M)), 0.0, _M)
    _log = np.log10(np.where(_clean == 0, np.nan, np.abs(_clean)))

    _fig, _ax = plt.subplots(figsize=(5.6, 4.4))
    _im = _ax.imshow(np.ma.masked_invalid(_log), cmap="viridis", vmin=-1, vmax=1.5)
    for _i in range(_n):
        for _j in range(_n):
            if _clean[_i, _j] != 0:
                _ax.text(
                    _j,
                    _i,
                    f"{_clean[_i, _j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color=viz.TEXT if _log[_i, _j] > 0.7 else viz.SURFACE,
                )
    if _k < _n - 2:
        # the column part that the next reflection maps onto one entry
        _ax.add_patch(
            Rectangle(
                (_k - 0.5, _k + 0.5),
                1,
                _n - _k - 1,
                fill=False,
                edgecolor=viz.COLORS["householder"],
                linewidth=2.5,
            )
        )
    _ax.set_xticks(range(_n), [str(_i + 1) for _i in range(_n)])
    _ax.set_yticks(range(_n), [str(_i + 1) for _i in range(_n)])
    _ax.grid(False)
    _ax.set_title(f"A_k after k = {_k} reflection(s)")
    _fig.colorbar(_im, ax=_ax, label="log10 |entry| (empty: 0)", shrink=0.85)
    _fig.tight_layout()

    _drift = float(np.max(np.abs(np.linalg.eigvalsh(_M) - np.linalg.eigvalsh(HH_A))))
    _outside = float(np.max(np.abs(np.tril(_M, -2)[:, :_k]), initial=0.0))
    viz.experiment(
        [hh_k],
        _fig,
        mo.md(f"""
    After {_k} step(s) the first {_k} column(s) are zero below the
    sub-diagonal (largest leftover {_outside:.0e}), and by symmetry the
    same rows to the right of the super-diagonal. The eigenvalues moved by
    {_drift:.0e}: each step is a similarity transform with an orthogonal
    $H$. The reflection of step $k + 1$ acts on rows and columns $k + 2$ to
    $n$ only. It cannot touch row $k + 1$, so the sub-diagonal entry
    survives: one reflection per column can make the matrix tridiagonal,
    never diagonal (a direct method for the eigenvalues cannot exist for
    $n \\ge 5$, which is why the QR iteration must take over). The last
    matrix agrees with `householder_tridiagonal`, which uses rank-1
    updates instead of forming $H$, to {HH_MATCH:.0e}.
    """),
        readout=("zero columns", f"{_k} of {_n - 2}"),
    )
    return


@app.cell(hide_code=True)
def _(cond_max, mo):
    mo.md(rf"""
    ## 5. Three takeaways

    1. **Never via the characteristic polynomial: iterate.** Power iteration
       is the simplest method and converges at rate $|\lambda_2/\lambda_1|$;
       a shift $A - \mu I$ speeds it up but only reaches the two ends of the
       spectrum. Shift-and-invert targets the eigenvalue next to $\mu$, and Rayleigh
       quotient iteration converges cubically, to an eigenpair decided by
       its start vector (usually the eigenvalue nearest the first Rayleigh
       quotient).
    2. **QR iteration with shifts and deflation gets all eigenvalues of a
       symmetric matrix**, about two steps per eigenvalue, and after the
       one-time reduction to tridiagonal form each step needs only $n - 1$
       rotations ($O(n)$ work with band storage, $O(n^2)$ in our dense
       implementation). That is fast enough that our
       own Gauss–Legendre nodes now come from it.
    3. **Symmetric eigenvalues are well conditioned, non-symmetric ones may
       not be.** A perturbation $E$ moves symmetric eigenvalues by at most
       $\lVert E \rVert_2$; the non-symmetric matrix with the same
       spectrum scattered about
       {cond_max["nonsymmetric"] / cond_max["symmetric"]:.0e} times more.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Connections to other chapters

    - **Chapter 3, quadrature.** Golub–Welsch turns Gauss quadrature into a
      symmetric tridiagonal eigenproblem, and `gauss_legendre` now solves it
      with this chapter's shifted QR iteration: our own nodes come from our
      own eigenvalues (matching `leggauss` to about $10^{-15}$).
    - **Chapter 4, direct solvers.** Inverse iteration factors $A - \mu I$
      once with the chapter 4 LU and then only substitutes; RQI refactors in
      every step. Both run the LU with the singularity check off, because
      $A - \mu I$ is meant to be nearly singular. `givens_solve` is the
      orthogonal alternative to LU for $A x = b$: no pivoting, about three
      times the flops. In the 2-norm, the condition number in chapter 4's
      residual-versus-error bound is, for symmetric $A$, the eigenvalue
      ratio $\kappa_2 = |\lambda|_{\max} / |\lambda|_{\min}$: a small
      residual only guarantees a small error if no eigenvalue is tiny
      next to the largest.
    - **Chapter 5, ODEs.** For $y' = Ay$ the eigenvalues of $A$ (of the
      Jacobian for nonlinear $f$) decide stability and stiffness: the
      fastest eigenvalue limits the step size of explicit methods, and a
      large spread (stiffness) makes that limit expensive.
    - **Chapter 6, iterative methods.** Jacobi, Gauss–Seidel and SOR
      converge exactly when the spectral radius of their iteration matrix is
      below 1, and CG's speed depends on the condition number
      $\lambda_{\max}/\lambda_{\min}$.
    - **Machine learning.** PageRank is power iteration; PCA takes the top
      eigenvectors of a covariance matrix (symmetric, so everything here
      applies).
    - **[Bonus: Large and Non-Symmetric Eigenproblems](../07_bonus_eigenvalues/).**
      It covers randomized SVD and deflation, the Krylov methods Lanczos
      and Arnoldi (whose step GMRES in the chapter 6 bonus shares) with
      spectral clustering, and the QR algorithm for non-symmetric matrices,
      with the Jacobi method and the pseudoinverse as asides.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    from numprog import exercises

    practice_kind = mo.ui.dropdown(
        options=exercises.names(7),
        value=exercises.names(7)[0],
        label="exercise",
    )
    practice_new = mo.ui.button(
        value=0, on_click=lambda count: count + 1, label="new numbers"
    )
    mo.md(r"""
    ## 7. Practice

    Solve the exercise on paper, then type your results into the boxes:
    they are checked as you type (integers and fractions like `3/4`
    exactly, decimals rounded to at least four significant digits). "New
    numbers" draws a fresh exercise of the same kind. The
    answers come from the same tested functions this notebook uses, and a
    typical mistake (a diagonal entry counted in a Gershgorin radius, a
    forgotten division by $x^\top x$, ...) gets a hint instead of just a
    cross.
    "Printable worksheet" downloads a PDF with six exercises and a
    separate solution page, ready to print. Besides the iterations and
    rotations, the exercises cover eigenpairs and eigenvector sensitivity of
    $2 \times 2$ matrices, Rayleigh quotient bounds, Gershgorin discs
    tightened by a diagonal scaling, QR as a solver, one Householder step and the
    truncated SVD.

    The Jacobi rotation exercise uses the Jacobi method, explained in the
    aside of section 5 of the [bonus notebook](../07_bonus_eigenvalues/).
    """)
    return exercises, practice_kind, practice_new


@app.cell(hide_code=True)
def _(exercises, mo, practice_new):
    # Typeset once per "new numbers" (not on every change of the exercise),
    # as bytes in the page, so the download also works under WebAssembly.
    practice_sheet = mo.download(
        data=exercises.worksheet_pdf([7], count=6, seed=practice_new.value),
        filename="worksheet_chapter_7.pdf",
        mimetype="application/pdf",
        label="Printable worksheet (PDF)",
    )
    return (practice_sheet,)


@app.cell(hide_code=True)
def _(exercises, mo, practice_kind, practice_new, practice_sheet):
    practice_ex = exercises.make(practice_kind.value, seed=practice_new.value)
    practice_inputs = mo.ui.dictionary(
        {_f.name: mo.ui.text(label=_f.label) for _f in practice_ex.fields}
    )
    mo.vstack(
        [
            mo.hstack(
                [practice_kind, practice_new, practice_sheet], justify="start", gap=1
            ),
            mo.md(f"**{practice_ex.title}.** {practice_ex.question}"),
            practice_inputs,
        ]
    )
    return practice_ex, practice_inputs


@app.cell(hide_code=True)
def _(mo, practice_ex, practice_inputs):
    mo.vstack(
        [
            mo.md(practice_ex.feedback_markdown(practice_inputs.value)),
            mo.accordion(
                {
                    "Show the solution step by step": mo.md(
                        practice_ex.solution_markdown()
                    )
                }
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
