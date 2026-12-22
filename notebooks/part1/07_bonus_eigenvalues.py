import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="Ch. 7 - Bonus: Large and Non-Symmetric Eigenproblems",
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
    from numprog.part1.ch07_eigenvalues import eigen as eg
    from numprog.part1.ch07_eigenvalues import spectral as sp

    return eg, mo, sp, viz


@app.cell
def _(eg, viz):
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

    return FLOOR, np, plt, sym_with_spectrum


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 7 · Bonus: Large and Non-Symmetric Eigenproblems

    The course core of [Chapter 7](../07_eigenvalues/) finds the eigenvalues
    of a dense symmetric matrix with power, inverse and QR iteration. This
    notebook goes beyond it: low-rank SVDs from random samples, Krylov
    methods that need only matrix-vector products, a graph cut from an
    eigenvector, and the QR algorithm for non-symmetric matrices. It builds
    on the chapter's power iteration, Rayleigh quotient, QR iteration and
    SVD via $A^\top A$.

    *Move the sliders, all plots update live.*
    """)
    return


@app.cell(hide_code=True)
def _(eg, mo, np, plt, viz):
    # a 400 x 300 matrix with singular values 1/j
    _rng = np.random.default_rng(0)
    _U, _ = np.linalg.qr(_rng.standard_normal((400, 300)))
    _V, _ = np.linalg.qr(_rng.standard_normal((300, 300)))
    _s = 1 / np.arange(1, 301)
    _A = _U @ np.diag(_s) @ _V.T
    _ks = np.arange(2, 41, 2)
    _best = np.array([np.sqrt(np.sum(_s[k:] ** 2)) for k in _ks])
    _fig, (_ax, _ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    _worst = {}
    for _q, _c in (
        (0, viz.COLORS["naive"]),
        (1, viz.COLORS["pairwise"]),
        (2, viz.COLORS["stable"]),
    ):
        _err = []
        for _k in _ks:
            _r = eg.randomized_svd(_A, int(_k), power_iters=_q)
            _err.append(np.linalg.norm(_A - _r.U @ np.diag(_r.s) @ _r.Vt))
        _worst[_q] = float(np.max(np.array(_err) / _best))
        _ax.semilogy(
            _ks, _err, "o-", color=_c, markersize=3, label=f"randomized, q = {_q}"
        )
        _ax2.plot(_ks, np.array(_err) / _best, "o-", color=_c, markersize=3)
    # drawn last: the q = 1 and q = 2 curves lie almost on top of it
    _ax.semilogy(
        _ks,
        _best,
        "--",
        color=viz.COLORS["reference"],
        lw=1.5,
        zorder=4,
        label="best rank k (Eckart–Young)",
    )
    _ax.set(
        xlabel="rank k",
        ylabel="‖A − A_k‖_F",
        title="Randomized SVD of a 400 × 300 matrix",
    )
    _ax.legend(fontsize=8)
    _ax2.axhline(1.0, color=viz.COLORS["reference"], ls="--", lw=1.5)
    _ax2.set(
        xlabel="rank k",
        ylabel="error / best rank-k error",
        title="how far from optimal",
    )
    _fig.tight_layout()
    mo.vstack(
        [
            mo.md(r"""
    ## 1. Randomized SVD

    For a large matrix whose top $k$ singular values are wanted, multiply it
    by a random $n \times (k + 10)$ Gaussian matrix: the columns of
    $Y = A\Omega$ are random mixtures of $A$'s columns, dominated by the top
    singular directions. An orthonormal basis $Q$ of $Y$ captures them, and
    the SVD of the small matrix $Q^T A$ gives the triplets
    (`randomized_svd`, Halko–Martinsson–Tropp). Each power iteration
    $Y \leftarrow A(A^T Y)$ raises the singular values to a higher power and
    sharpens the separation. The cost is a few passes over $A$, which is why
    PCA of huge data sets and low-rank compression of neural-network weights
    use it.
    """),
            _fig,
            mo.md(rf"""
    **What to notice:** without power iterations the error is within a
    factor {_worst[0]:.2f} of the best possible rank-$k$ error (right
    panel, worst $k$); one power iteration brings it to {_worst[1]:.3f},
    two to {_worst[2]:.3f}, practically optimal, at the cost of two more
    passes over $A$ each.
    """),
            mo.accordion(
                {
                    "Aside: the pseudoinverse": mo.md(r"""
    `nonsymmetric.pinv` turns the SVD of chapter 7 (4.7) into the
    pseudoinverse $A^+ = V \Sigma^+ U^\top$: $A^+ b$ is the least squares
    solution of minimal norm, also for rank-deficient $A$ (chapter 2, least
    squares).
    """)
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(FLOOR, eg, mo, np, plt, sym_with_spectrum, viz):
    _spec = np.array([8.0, 4.0, 3.8, 1.9, 0.1])
    _A, _ = sym_with_spectrum(_spec, 7)
    _res = eg.deflated_power_iteration(_A, 3)

    _fig, _ax = plt.subplots(figsize=(7.5, 4.0))
    _roles = ("series_1", "series_2", "series_3")
    for _j, (_hist, _role) in enumerate(zip(_res.histories, _roles, strict=True)):
        _err = np.maximum(np.abs(_hist - _spec[_j]), FLOOR)
        _k = np.arange(1, len(_err) + 1)
        _ratio = _spec[_j + 1] / _spec[_j]
        _ax.semilogy(
            _k,
            _err,
            color=viz.COLORS[_role],
            label=f"pair {_j + 1}: λ = {_spec[_j]:g}, ratio {_ratio:.2f}",
        )
        _ax.semilogy(
            _k,
            _err[0] * _ratio ** (2 * (_k - 1)),
            "--",
            color=viz.COLORS[_role],
            lw=1,
        )
    _ax.set(
        xlabel="iteration",
        ylabel="|Rayleigh quotient − λ|",
        ylim=(1e-17, 1e2),
        title="Deflation: one power iteration per eigenpair",
    )
    _ax.legend(fontsize=8)
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(r"""
    ## 2. Deflation: more than one eigenpair

    Once the power iteration has found $(\lambda_1, u_1)$, **Hotelling's
    deflation** removes it: $A_2 = A - \lambda_1 u_1 u_1^T$ has the same
    eigenvectors, with $\lambda_1$ replaced by 0. The next power iteration
    on $A_2$ finds $\lambda_2$, and so on (`deflated_power_iteration`).
    Spectrum here: 8, 4, 3.8, 1.9, 0.1. The dashed lines are the predicted
    rates $|\lambda_{j+1}/\lambda_j|^{2k}$ (squared, because the Rayleigh
    quotient error is the square of the vector error).
    """),
            _fig,
            mo.md(rf"""
    Iterations per pair: {", ".join(str(_i) for _i in _res.iterations)}.

    **What to notice:** each pair has its own speed, set only by the gap
    to the *next* eigenvalue. Pair 2 (4 vs. 3.8, ratio 0.95) needs many
    times more steps than pairs 1 and 3 (ratio 0.5). Every deflation uses
    the computed $u_j$, so its error is inherited by all later pairs: fine
    for the first few principal components (chapter 7, 4.7), but for many
    eigenpairs the QR iteration (chapter 7, 4.3) or block methods are the
    tools of choice.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Lanczos: the whole Krylov space, not just its last vector

    The power iteration keeps only $A^k x_0$ and throws away
    $x_0, Ax_0, \dots, A^{k-1}x_0$. **Lanczos** keeps an orthonormal basis
    $Q_k$ of that whole *Krylov space*. Symmetry makes it a three-term
    recurrence,
    $\beta_j q_{j+1} = A q_j - \alpha_j q_j - \beta_{j-1} q_{j-1}$, one
    matvec per step, and $T_k = Q_k^\top A Q_k$ comes out tridiagonal. Its
    eigenvalues (*Ritz values*, computed with our `qr_iteration`)
    approximate the extremal eigenvalues of $A$ long before $k = n$.

    Left: the largest eigenvalue of the matrix-free Poisson operator of
    chapter 6 ($N = 30$, $n = 900$), error over matvecs. Right: a
    $30 \times 30$ test matrix (Strakoš: eigenvalues crowded near 0, sparse
    near 100), run for 60 steps with and without reorthogonalisation. The
    plain recurrence loses orthogonality in floating point as soon as a
    Ritz value converges.
    """)
    return


@app.cell(hide_code=True)
def _(eg, mo, np, plt, viz):
    from numprog.part1.ch06_iterative_methods.iterative import poisson_2d as _poisson_2d

    _P = _poisson_2d(30)
    _lam_max = _P.eigenvalue_bounds()[1]
    _ks = np.arange(2, 101, 3)
    _lz = eg.lanczos(_P, int(_ks[-1]))
    _T = _lz.tridiagonal()

    # T_k is the leading k x k block of T: Ritz values after k steps
    def _lz_rel(k):
        return abs(eg.qr_iteration(_T[:k, :k]).eigenvalues[-1] - _lam_max) / _lam_max

    _lz_err = [_lz_rel(int(_k)) for _k in _ks]
    _pw = eg.power_iteration(_P.to_dense(), tol=1e-14, maxiter=600)
    _pw_err = np.abs(_pw.values - _lam_max) / _lam_max

    _n_s = 30
    _i = np.arange(_n_s)
    _lam = 0.1 + _i / (_n_s - 1) * (100 - 0.1) * 0.9 ** (_n_s - 1 - _i)
    _A = np.diag(_lam)
    _steps = 60
    _copies = {}
    _orth = {}
    for _reorth in (False, True):
        _res = eg.lanczos(_A, _steps, reorthogonalize=_reorth)
        _T2 = _res.tridiagonal()
        _copies[_reorth] = [
            int(np.sum(np.abs(eg.qr_iteration(_T2[:_k, :_k]).eigenvalues - 100) < 1e-6))
            for _k in range(1, _res.steps + 1)
        ]
        _Qn = _res.Q[:_n_s]
        _orth[_reorth] = np.max(np.abs(_Qn @ _Qn.T - np.eye(len(_Qn))))

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    _ax1.semilogy(
        np.arange(1, len(_pw_err) + 1),
        _pw_err,
        color=viz.COLORS["power"],
        label="power iteration",
    )
    _ax1.semilogy(
        _ks,
        np.maximum(_lz_err, 1e-16),
        "o-",
        color=viz.COLORS["lanczos"],
        markersize=3,
        label="Lanczos (largest Ritz value)",
    )
    _ax1.set(
        xlabel="matrix-vector products",
        ylabel="relative error of λ_max",
        ylim=(1e-15, 1),
        title="λ_max of the 2D Poisson operator",
    )
    _ax1.legend(loc="upper right")
    _ax2.step(
        np.arange(1, len(_copies[False]) + 1),
        _copies[False],
        where="post",
        color=viz.COLORS["naive"],
        label="plain recurrence",
    )
    _ax2.step(
        np.arange(1, len(_copies[True]) + 1),
        _copies[True],
        where="post",
        color=viz.COLORS["stable"],
        linewidth=2,
        label="full reorthogonalisation",
    )
    _ax2.axvline(_n_s, color=viz.COLORS["guide"], linestyle=":", linewidth=1)
    _ax2.text(_n_s + 0.5, 0.2, "k = n", color=viz.TEXT_SECONDARY)
    _ax2.set(
        xlabel="Lanczos step k",
        ylabel="copies of λ = 100 among the Ritz values",
        xlim=(0, _steps + 1),
        title="ghost eigenvalues (Strakoš matrix, n = 30)",
    )
    _ax2.legend(loc="upper left")
    _fig.tight_layout()

    # first k with error < 1e-8: the coarse grid brackets it, the largest
    # Ritz value grows monotonically with k (interlacing), so only the k
    # between the last coarse point above and the first below are checked
    _c = int(np.argmax(np.array(_lz_err) < 1e-8))
    _lo = int(_ks[_c - 1]) + 1 if _c > 0 else 1
    _hit = next(_k for _k in range(_lo, int(_ks[_c]) + 1) if _lz_rel(_k) < 1e-8)
    _pw_final = _pw_err[-1]
    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    Lanczos reaches a relative error of $10^{{-8}}$ after {_hit} matvecs; the
    power iteration is still at {_pw_final:.0e} after 600. On the right,
    after 60 plain steps the eigenvalue 100 appears {_copies[False][-1]}
    times among the Ritz values and the first 30 basis vectors have
    $\max|Q^\top Q - I| =$ {_orth[False]:.1f}; with reorthogonalisation
    it appears once and $\max|Q^\top Q - I| =$ {_orth[True]:.0e}.

    **What to notice:** the power iteration converges at the rate
    $|\lambda_2/\lambda_1|$ of the two largest eigenvalues (squared for the
    eigenvalue error shown), which is $1 - O(h^2)$ on this grid: slow.
    Lanczos optimises over the whole Krylov space, like CG does for linear
    systems, and its error falls off a cliff instead (the rate depends on
    the square root of the gap, as CG's on $\sqrt{{\kappa}}$).

    Without reorthogonalisation, the converged value 100 keeps being
    "found again":
    the basis vectors are not orthogonal any more, and **ghost** copies of
    the same eigenvalue appear (the first one already before $k = n = 30$;
    the recurrence then simply runs on past $n$)
    (Paige's theory: orthogonality is lost exactly in the direction of
    converged Ritz vectors). With full reorthogonalisation every value
    appears once, and the process stops at $k = n$ because the basis is
    complete. The price is $O(nk)$ extra work per step.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(eg, np, sp):
    # the two moons, their graph Laplacian and a start vector orthogonal to
    # the constant vector; computed once, the slider only picks k
    SC_K_MAX = 100
    _X, _labels = sp.two_moons(300, noise=0.08, seed=0)
    _L = sp.graph_laplacian(sp.similarity_graph(_X, k=10))
    _x0 = np.random.default_rng(0).standard_normal(len(_X))
    _x0 -= _x0.mean()

    def sc_fiedler(k):
        """Ritz value, Ritz vector and residual after k Lanczos steps."""
        _vals, _vecs = eg.lanczos(_L, k, _x0).ritz(compute_vectors=True)
        _v = _vecs[:, 0]
        _res = np.linalg.norm(_L @ _v - _vals[0] * _v) / np.linalg.norm(_v)
        return _vals[0], _v, _res

    _, _v_max, _resid_max = sc_fiedler(SC_K_MAX)
    SC = {
        "X": _X,
        "labels": _labels,
        "line": (eg.pca(_X, 1).scores[:, 0] > 0).astype(int),
        "v_max": _v_max,
        "resid_max": _resid_max,
    }
    return SC, SC_K_MAX, sc_fiedler


@app.cell
def _(SC_K_MAX, mo):
    sc_steps = mo.ui.slider(
        5, SC_K_MAX, step=5, value=60, label="Lanczos steps k", show_value=True
    )
    mo.vstack(
        [
            mo.md(r"""
    ## 4. Spectral clustering: an eigenvector cuts a graph

    300 points in two interleaved half moons. No straight line separates
    them, so splitting along the first principal component (PCA, chapter
    7, 4.7) fails. Instead, connect every point to its 10 nearest
    neighbours with weights $w_{ij} = e^{-|x_i - x_j|^2 / 2\sigma^2}$
    (`similarity_graph`) and form the graph Laplacian $L = D - W$. Since
    $x^\top L x = \tfrac12 \sum_{ij} w_{ij}(x_i - x_j)^2$, a small
    $x^\top L x$ means: strongly connected points get similar values. The
    smallest eigenvalue is 0 with the constant vector; the eigenvector of
    the **second** smallest, the *Fiedler vector*, is the smoothest
    non-constant function on the graph, and its sign cuts the graph where
    only few, weak edges cross. It is computed with Lanczos started
    orthogonal to the constant vector, so 0 never shows up.
    """),
            sc_steps,
        ]
    )
    return (sc_steps,)


@app.cell(hide_code=True)
def _(SC, SC_K_MAX, mo, np, plt, sc_fiedler, sc_steps, viz):
    _X, _labels = SC["X"], SC["labels"]

    def _acc(pred):
        return max(np.mean(pred == _labels), np.mean(pred != _labels))

    def _wrong(pred):
        return int(round(len(pred) * (1 - _acc(pred))))

    _lam2, _v, _resid = sc_fiedler(sc_steps.value)
    _spec = (_v > 0).astype(int)
    _line = SC["line"]
    # the largest k of the slider, for comparison
    _k_max = SC_K_MAX
    _resid_max = SC["resid_max"]
    _wrong_max = _wrong((SC["v_max"] > 0).astype(int))

    _cmap = np.array([viz.COLORS["series_1"], viz.COLORS["series_2"]])
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 4))
    _ax1.scatter(_X[:, 0], _X[:, 1], c=_cmap[_line], s=10)
    _ax1.set(title=f"split along the first principal component: {_acc(_line):.1%}")
    _ax2.scatter(_X[:, 0], _X[:, 1], c=_cmap[_spec], s=10)
    _ax2.set(
        title=f"sign of the Fiedler vector, k = {sc_steps.value}: {_acc(_spec):.1%}"
    )
    for _ax in (_ax1, _ax2):
        _ax.set_aspect("equal")
        _ax.set_xticks([])
        _ax.set_yticks([])
    _fig.tight_layout()

    mo.vstack(
        [
            _fig,
            mo.md(rf"""
    After $k = {sc_steps.value}$ Lanczos steps: $\lambda_2 \approx$
    {_lam2:.5f}, residual $\|Lv - \lambda_2 v\| =$ {_resid:.1e}, and
    {_wrong(_spec)} of {len(_X)} points are on the wrong side.

    **What to notice:** with too few steps the Ritz vector is still a blend
    of several smooth eigenvectors and the cut goes the wrong way. As the
    residual drops the cut settles: at $k = {_k_max}$ (residual
    {_resid_max:.0e}) {_wrong_max} of {len(_X)} points are on the wrong
    side. The PCA line stays at {_acc(_line):.1%}, whatever you do. The
    small eigenvalues of $L$ are crowded near 0 relative to its spread, so
    Lanczos needs more steps for them than for $\lambda_{{\max}}$ on the left
    of section 3, but still far fewer than a dense eigensolver:
    $k \ll n = 300$.
    The same idea partitions meshes for parallel computing and finds
    communities in social networks.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(np):
    from numprog.part1.ch07_eigenvalues import nonsymmetric as ns

    def hess_test_matrix(ratio, pair, n=8, seed=3):
        """V D V^-1 with eigenvalues 10 ratio^i, i = 0 .. n-1.

        With pair=True the 4th and 5th eigenvalues become a complex
        conjugate pair with the modulus of the 4th (a 2 x 2 rotation-scaling
        block in D). V is a seeded random, non-orthogonal matrix, so A is
        far from symmetric while its spectrum stays known exactly.
        """
        lam = 10.0 * ratio ** np.arange(n)
        D = np.diag(lam)
        if pair:
            a, b = lam[3] * np.cos(0.6), lam[3] * np.sin(0.6)
            D[3:5, 3:5] = [[a, b], [-b, a]]
        V = np.random.default_rng(seed).standard_normal((n, n))
        return V @ D @ np.linalg.inv(V)

    return hess_test_matrix, ns


@app.cell(hide_code=True)
def _(mo, np, sym_with_spectrum):
    from numprog.part1.ch07_eigenvalues import jacobi as _jc

    # cyclic Jacobi on the symmetric matrix of the QR film (chapter 7, 4.3)
    _A, _ = sym_with_spectrum(np.array([6.0, 5.0, 3.0, 2.0, 1.0, 0.5]), 41)
    _jac = _jc.jacobi_eigenvalue(_A)
    # off(A) after k sweeps, measured independently from M = V^T A V
    _offs = []
    for _k in range(_jac.sweeps + 1):
        _V = _jc.jacobi_eigenvalue(_A, sweeps=_k).eigenvectors
        _M = _V.T @ _A @ _V
        _offs.append(np.linalg.norm(_M - np.diag(np.diag(_M))))
    _off = ", ".join(f"{_v:.0e}" for _v in _offs)
    mo.md(rf"""
    ## 5. Non-symmetric matrices: Hessenberg form and Francis shifts

    Everything so far used symmetry. A real non-symmetric matrix may have
    complex eigenvalues, always in conjugate pairs, and its eigenvectors
    need not be orthogonal. What does the QR iteration converge to then,
    and how fast?

    It converges to the **real Schur form** $A = Z T Z^\top$: $Z$
    orthogonal, $T$ upper triangular except for one $2 \times 2$ block on
    the diagonal per complex pair. `nonsymmetric.qr_iteration_general`
    gets there in two phases:

    1. **Hessenberg form.** Householder reflections bring $A$ once to
       upper Hessenberg form $H$ (zeros below the subdiagonal,
       `hessenberg`), at a cost of $O(n^3)$. A QR step keeps this form and
       then costs only $O(n^2)$: the non-symmetric counterpart of the
       tridiagonal form.
    2. **QR steps on $H$.** Without a shift the subdiagonal entry
       $h_{{i+1,i}}$ decays like $|\lambda_{{i+1}}/\lambda_i|^k$, as in
       chapter 7 (4.3). **Francis's double shift** uses both eigenvalues of
       the trailing $2 \times 2$ block as shifts, real or a complex pair, and
       applies them implicitly in real arithmetic, so the bottom entries
       decay quadratically. An entry below $\varepsilon$ times its
       diagonal neighbours is set to zero: the matrix splits, and the
       iteration continues on the smaller block (deflation). A block of
       size 2 needs no more QR steps: it is solved directly (rotated to
       triangular form if its two eigenvalues are real, kept as a block if
       they are a complex pair), so the entry inside it stops wherever it
       is.

    The test matrix is $8 \times 8$, $A = V D V^{{-1}}$ with a random $V$,
    eigenvalues $10\,r^i$ ($i = 0, \dots, 7$), so every neighbouring ratio
    is $r$. The checkbox replaces $\lambda_4, \lambda_5$ by a complex pair
    of equal modulus. One curve per subdiagonal entry; a curve ends where
    its entry is set to zero or its $2 \times 2$ block is split off.

    *Aside, symmetric matrices only:* the older **Jacobi method**
    (`jacobi.jacobi_eigenvalue`) needs no Hessenberg phase. Each rotation
    zeroes one off-diagonal pair $a_{{pq}}$, later rotations partly refill
    it, and a sweep visits all pairs. On the matrix of chapter 7 (4.3),
    $\operatorname{{off}}(A) = \lVert A - \operatorname{{diag}}(A)\rVert_F$
    goes {_off} in {_jac.sweeps} sweeps: linear at first, at least
    quadratic at the end, down to rounding level. It is slower than shifted
    QR, but rotations on disjoint pairs can run in parallel.
    """)
    return


@app.cell
def _(mo):
    hess_ratio = mo.ui.slider(
        0.5, 0.95, step=0.05, value=0.8, label="eigenvalue ratio r", show_value=True
    )
    hess_pair = mo.ui.checkbox(value=False, label="complex pair λ₄, λ₅")
    return hess_pair, hess_ratio


@app.cell(hide_code=True)
def _(hess_pair, hess_ratio, hess_test_matrix, mo, np, ns, plt, viz):
    _r = hess_ratio.value
    _pair = hess_pair.value
    _A = hess_test_matrix(_r, _pair)
    _runs = {_s: ns.qr_iteration_general(_A, shift=_s) for _s in ("none", "francis")}
    _titles = {"none": "no shift", "francis": "Francis double shift"}
    _sub = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")

    def _entry(i):
        # subdiagonal index i (from 0) is the entry h_{i+2, i+1}
        return f"h{f'{i + 2}{i + 1}'.translate(_sub)}"

    # the complex pair stays a 2 x 2 block of T; each run may put it in
    # other rows, so its entry is the nonzero subdiagonal entry of the final T
    _pair_i = {}
    for _s, _res in _runs.items():
        _nz = np.flatnonzero(np.diag(_res.T, -1))
        _pair_i[_s] = int(_nz[0]) if _pair and _nz.size else None

    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
    for _ax, (_s, _res) in zip(_axes, _runs.items(), strict=True):
        _S = _res.subdiagonals
        _k = np.arange(len(_S))
        for _i in range(_S.shape[1]):
            _y = np.where(_S[:, _i] == 0, np.nan, _S[:, _i])
            _inside = _i == _pair_i[_s]
            _ax.semilogy(
                _k,
                _y,
                color=viz.COLORS["nonsymmetric" if _inside else "qr"],
                lw=2.2 if _inside else 1.2,
                alpha=1.0 if _inside else 0.7,
                zorder=3 if _inside else 2,
                label=f"{_entry(_i)}, inside the complex pair"
                if _inside
                else ("|h_{i+1,i}|, one curve each" if _i == 0 else None),
            )
        _ax.set(
            xlabel="QR step k",
            title=f"{_titles[_s]}: {_res.iterations} steps",
            ylim=(1e-18, 1e2),
        )
    _k0 = np.arange(len(_runs["none"].subdiagonals))
    _axes[0].semilogy(
        _k0,
        np.max(_runs["none"].subdiagonals[0]) * _r**_k0,
        "--",
        lw=1.2,
        color=viz.COLORS["reference"],
        label=f"r^k = {_r:.2f}^k",
    )
    _axes[0].set_ylabel("|subdiagonal entry|")
    for _ax in _axes:
        _ax.legend(fontsize=8, loc="lower left")
    _fig.tight_layout()

    # measured decay of the bottom entry without shift (fit between 1e-2, 1e-12)
    _bottom = _runs["none"].subdiagonals[:, -1]
    _ok = (_bottom > 1e-12) & (_bottom < 1e-2)
    _rate = float(np.exp(np.polyfit(_k0[_ok], np.log(_bottom[_ok]), 1)[0]))
    # the entry Francis deflates first: its last values before the zero
    _F = _runs["francis"].subdiagonals
    _zero_at = np.where((_F == 0).any(axis=0), (_F == 0).argmax(axis=0), len(_F))
    _first = int(np.argmin(_zero_at))
    _tail = _F[:, _first][_F[:, _first] > 0][-4:]
    _tail_txt = ", ".join(f"{_v:.0e}" for _v in _tail)
    _per_eig = _runs["francis"].iterations / _A.shape[0]
    # Francis curves that stop far above the deflation level eps |h_ii|:
    # entries inside a 2 x 2 block that was solved directly
    _early = []
    for _i in range(_F.shape[1]):
        _nonzero = _F[:, _i][_F[:, _i] > 0]
        if _i != _pair_i["francis"] and _nonzero.size and _nonzero[-1] > 1e-10:
            _early.append((_entry(_i), _nonzero[-1]))
    if _early:
        _list = ", ".join(f"{_name} at {_v:.0e}" for _name, _v in _early)
        _early_txt = (
            f"In the right panel {len(_early)} curve(s) stop above "
            "$10^{-10}$, far above the deflation level, inside a block of "
            f"size 2: {_list}."
        )
    else:
        _early_txt = (
            "This time no curve of the right panel stops above $10^{-10}$ "
            "inside a block of size 2."
        )
    # without a shift the pair stays where its modulus puts it: rows 4 and 5
    _left = 3 if _pair_i["none"] is None else _pair_i["none"]
    if _pair:
        _p = _pair_i["francis"]
        _pair_txt = (
            f"In the right panel the pair ends up in rows {_p + 1} and "
            f"{_p + 2}, so there the orange curve is {_entry(_p)}."
        )
    else:
        _pair_txt = "Tick the box to see it."

    viz.experiment(
        [hess_ratio, hess_pair],
        _fig,
        mo.md(rf"""
    Without a shift (and without the complex pair) every blue curve is a
    straight line on the log scale. The bottom entry, below any pair,
    shrinks by a factor {_rate:.3f} per step, against the
    predicted $r = {_r:.2f}$, and the whole matrix needs
    {_runs["none"].iterations} steps. Move $r$ towards 1 and the count
    explodes, as in chapter 7 (4.3).

    Francis's shifts need
    {_runs["francis"].iterations} steps, about {_per_eig:.1f} per
    eigenvalue, whatever $r$ is: the entry it deflates first goes
    {_tail_txt} in its last steps, the exponent
    roughly doubling each time (quadratic convergence). {_early_txt}

    With the complex pair, the orange entry of the left panel,
    {_entry(_left)}, never decays without a shift:
    QR steps cannot separate two eigenvalues of equal modulus. It only
    disappears when the entries around it are gone and its $2 \times 2$
    block is split off and solved directly. The curves above the pair
    pause meanwhile, because only the active bottom block is iterated
    while the block below them is finished. Francis's two shifts may
    themselves be a complex pair, so for them the pair is an eigenvalue
    like any other. {_pair_txt}
    """),
        readout=(
            "QR steps, none / Francis",
            f"{_runs['none'].iterations} / {_runs['francis'].iterations}",
        ),
    )
    return


@app.cell
def _(mo):
    arn_k = mo.ui.slider(1, 40, value=12, label="Arnoldi step k", show_value=True)
    return (arn_k,)


@app.cell(hide_code=True)
def _(np, ns):
    # 200 x 200, Q D Q^T: 196 eigenvalues uniform in the unit disc (98 pairs)
    # and four outside it: 3, 2.2 and the pair 1.4 +- 1.4i
    _n = 200
    _rng = np.random.default_rng(0)
    _m = (_n - 4) // 2
    _bulk = np.sqrt(_rng.uniform(0, 1, _m)) * np.exp(1j * _rng.uniform(0, np.pi, _m))
    _D = np.zeros((_n, _n))
    for _j, _z in enumerate([*_bulk, 1.4 + 1.4j]):
        _D[2 * _j : 2 * _j + 2, 2 * _j : 2 * _j + 2] = [
            [_z.real, _z.imag],
            [-_z.imag, _z.real],
        ]
    _D[_n - 2, _n - 2], _D[_n - 1, _n - 1] = 3.0, 2.2
    _Q, _ = np.linalg.qr(_rng.standard_normal((_n, _n)))
    arn_eigs = np.concatenate([_bulk, _bulk.conj(), [1.4 + 1.4j, 1.4 - 1.4j, 3.0, 2.2]])
    arn_targets = {
        "λ = 3": 3.0,
        "λ = 2.2": 2.2,
        "λ = 1.4 + 1.4i": 1.4 + 1.4j,
        "edge of the disc": _bulk[np.argmax(np.abs(_bulk))],
    }
    arn_res = ns.arnoldi(_Q @ _D @ _Q.T, 40)
    arn_err = {
        _name: np.array([np.min(np.abs(_th - _lam)) for _th in arn_res.ritz_values])
        for _name, _lam in arn_targets.items()
    }
    return arn_eigs, arn_err, arn_res


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Arnoldi: Ritz values of a non-symmetric matrix

    For a large matrix one rarely wants all eigenvalues, only the few at
    the edge of the spectrum: the largest real part decides whether
    $y' = Ay$ grows, the largest modulus how fast an iteration converges.

    **Arnoldi** is Lanczos (section 3) without symmetry: each new Krylov
    vector $A q_k$ is orthogonalised against *all* previous ones, since there
    is no three-term recurrence. The coefficients form a Hessenberg matrix,
    $A Q_k = Q_{k+1} H_k$ with $H_k$ of size $(k+1) \times k$: the Krylov
    version of the Hessenberg reduction in section 5, stopped after $k$
    columns. The eigenvalues of its square part, the **Ritz values**, come
    from `qr_iteration_general`, complex pairs included
    (`nonsymmetric.arnoldi`). GMRES in the
    [chapter 6 bonus](../06_bonus_iterative_methods/) runs exactly this
    process (`arnoldi_step` is shared) and minimises the residual instead.

    The test matrix: $200 \times 200$, orthogonally similar to a matrix
    with 196 eigenvalues spread over the unit disc and four outside it,
    $3$, $2.2$ and $1.4 \pm 1.4i$. The Ritz values of all 40 steps are
    computed once; the slider only picks the step.
    """)
    return


@app.cell(hide_code=True)
def _(arn_eigs, arn_err, arn_k, arn_res, mo, np, plt, viz):
    _k = arn_k.value
    _theta = arn_res.ritz_values[_k - 1]
    _roles = ("series_1", "series_2", "series_3", "series_4")

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 4.3), width_ratios=[1, 1.25])
    _t = np.linspace(0, 2 * np.pi, 200)
    _ax1.plot(np.cos(_t), np.sin(_t), color=viz.COLORS["guide"], lw=1)
    _ax1.scatter(
        arn_eigs.real,
        arn_eigs.imag,
        s=10,
        color=viz.COLORS["reference"],
        alpha=0.6,
        label="eigenvalues",
    )
    _ax1.scatter(
        _theta.real,
        _theta.imag,
        s=40,
        marker="x",
        color=viz.COLORS["eigenvalue"],
        label=f"Ritz values, k = {_k}",
    )
    _ax1.set(
        aspect="equal",
        xlim=(-1.3, 3.3),
        ylim=(-1.8, 1.8),
        xlabel="Re λ",
        ylabel="Im λ",
        title="spectrum and Ritz values",
    )
    _ax1.legend(fontsize=8, loc="upper left")

    _steps = np.arange(1, len(arn_res.ritz_values) + 1)
    for (_name, _err), _role in zip(arn_err.items(), _roles, strict=True):
        _ax2.semilogy(
            _steps,
            np.maximum(_err, 1e-16),
            "o-",
            markersize=3,
            color=viz.COLORS[_role],
            label=_name,
        )
    _ax2.axvline(_k, color=viz.COLORS["guide"], lw=1)
    _ax2.set(
        xlabel="Arnoldi step k (matrix-vector products)",
        ylabel="distance to the nearest Ritz value",
        ylim=(1e-16, 10),
        title="the outer eigenvalues converge first",
    )
    _ax2.legend(fontsize=8, loc="lower left")
    _fig.tight_layout()

    def _first_below(err, tol=1e-8):
        _hit = np.nonzero(err < tol)[0]
        return int(_hit[0]) + 1 if _hit.size else None

    _hits = {_name: _first_below(_e) for _name, _e in arn_err.items()}
    _found = sorted(
        (_h, _name)
        for _name, _h in _hits.items()
        if _h is not None and _name != "edge of the disc"
    )
    _outer = ", ".join(f"{_name} after {_h} steps" for _h, _name in _found)
    _edge = arn_err["edge of the disc"][-1]
    _err3 = arn_err["λ = 3"][_k - 1]

    viz.experiment(
        [arn_k],
        _fig,
        mo.md(rf"""
    The outliers are found to $10^{{-8}}$ in this order: {_outer}. Each
    error falls geometrically (a straight line on the log scale), the
    isolated $\lambda = 3$ fastest, and the complex pair converges as a
    pair, both Ritz values at once. The eigenvalue at
    the edge of the disc, with the bulk right next to it, is still off by
    {_edge:.0e} after all 40 steps. The Ritz values inside the disc do not
    approximate anything yet: they spread over the region where the
    eigenvalues are (move $k$ and watch them), and only $k$ close to
    $n = 200$ would resolve the interior. 40 matrix-vector products and a
    few small Hessenberg eigenproblems replace a dense $O(n^3)$ QR
    algorithm on the whole matrix.
    """),
        readout=("error of λ = 3", f"{_err3:.1e}"),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Takeaways

    1. **Krylov methods keep the whole history.** Lanczos and Arnoldi find
       the outer eigenvalues of a large matrix in a few dozen matrix-vector
       products, where the power iteration crawls; the plain Lanczos
       recurrence needs reorthogonalisation, or converged values come back
       as ghosts.
    2. **Non-symmetric matrices take the same QR route.** Hessenberg form
       makes each step cheap, and Francis's double shift needs a few steps
       per eigenvalue whatever the eigenvalue ratios are, with complex
       pairs split off as $2 \times 2$ blocks.
    3. **A few eigenpairs can be cheaper than all of them.** Deflated power
       iteration finds them one by one, each at the rate of its own gap,
       and a randomized SVD with one or two power iterations is practically
       as good as the best rank-$k$ approximation.
    """)
    return


if __name__ == "__main__":
    app.run()
