"""Further practice generators of chapter 5 (see the package docstring).

Hand calculations around initial value problems: solving simple equations
by separating the variables, the condition of a problem, Euler against Heun
with the same number of evaluations, classical Runge-Kutta, implicit Euler, the
midpoint rule and a predictor-corrector pair, local versus global error, paying
off a loan as Euler's method, the closed-form iterates on a stiff test problem,
and telling an ill-conditioned problem from too large a step or an unstable
method.

The numbers are drawn so every answer is a small exact fraction. Where the
package has a solver for the task, the answer is its result (converted with
_frac) and the worked steps are recomputed in exact Fraction arithmetic; the
tests check that both agree.
"""

import hashlib
from collections.abc import Callable
from fractions import Fraction

import numpy as np

from numprog.exercises.core import Exercise, Field, _frac, _near, _pick, _pr, _show
from numprog.part1.ch05_odes import ode

F = Fraction

# Instances that appear in exercises and worked examples elsewhere
# (an equation, a parameter set, a computed sequence). Only SHA-256 digests
# (first 16 hex digits) of their keys are stored; a generator that draws one
# of them draws again.
_PUBLISHED = frozenset({"bc3b991decebbf71", "5ae0f9e8b0269fae", "4d0ed59470e79d62"})


def _published(kind: str, values) -> bool:
    """True if the key kind:values (exact fractions) is an excluded instance."""
    key = kind + ":" + ",".join(str(F(v)) for v in values)
    return hashlib.sha256(key.encode()).hexdigest()[:16] in _PUBLISHED


def _term(coef: Fraction, sym: str, first: bool) -> str:
    """One term of a sum in LaTeX, with its sign (empty for a zero coefficient)."""
    if coef == 0:
        return ""
    sign = "-" if coef < 0 else ("" if first else "+")
    mag = abs(coef)
    if sym:
        body = sym if mag == 1 else f"{_frac_tex(mag)}\\,{sym}"
    else:
        body = _frac_tex(mag)
    return f"{sign}{body}" if first else f" {sign} {body}"


def _frac_tex(x: Fraction) -> str:
    """A Fraction in LaTeX: 3, -3, \\frac{3}{4}, -\\frac{3}{4}."""
    x = F(x)
    if x.denominator == 1:
        return str(x.numerator)
    sign = "-" if x < 0 else ""
    return f"{sign}\\frac{{{abs(x.numerator)}}}{{{x.denominator}}}"


def _sum_tex(terms: list[tuple[Fraction, str]]) -> str:
    """'2y - 3t + 1' from [(2, 'y'), (-3, 't'), (1, '')] (zero terms dropped)."""
    out = ""
    for coef, sym in terms:
        out += _term(F(coef), sym, first=(out == ""))
    return out or "0"


def _lin(terms: list[tuple[Fraction, str]]) -> str:
    """Plain-text sum for the worked steps: '1/2 t² − t + 3' (zero terms dropped)."""
    out = ""
    for coef, sym in terms:
        coef = F(coef)
        if coef == 0:
            continue
        mag = abs(coef)
        body = (sym if mag == 1 else f"{_show(mag)} {sym}") if sym else _show(mag)
        if not out:
            out = ("−" if coef < 0 else "") + body
        else:
            out += (" − " if coef < 0 else " + ") + body
    return out or "0"


def _vec_text(v) -> str:
    return ", ".join(_show(x) for x in v)


# --------------------------------------------------------------------------
# solving by hand: separation of variables, condition of the problem
# --------------------------------------------------------------------------


def separable_ivp(seed: int) -> Exercise:
    """Solve an IVP by separating the variables (linear or quadratic decay)."""
    rng = np.random.default_rng(seed)
    if int(rng.integers(0, 2)) == 0:
        while True:
            alpha = F(_pick(rng, [-3, -2, -1, 1, 2, 3]))
            beta = F(_pick(rng, [-2, -1, 0, 1, 2]))
            if not _published("sep", (alpha, beta)):
                break
        y0 = F(_pick(rng, [-2, 1, 2, 3, 5]))
        rate = _sum_tex([(alpha, "t"), (beta, "")])
        a, b = alpha / 2, beta
        return Exercise(
            kind="separable_ivp",
            title="Separating the variables",
            data={"variant": "linear", "alpha": alpha, "beta": beta, "y0": y0},
            question=f"Solve $y' = ({rate})\\,y$ with $y(0) = {_show(y0)}$ by "
            "separating the variables. Write the solution as "
            "$y(t) = C\\,e^{a t^2 + b t}$ and give $C$, $a$ and $b$.",
            fields=(
                Field(
                    "C",
                    "C",
                    y0,
                    mistakes=(
                        (
                            F(1),
                            "The constant comes from the initial value: "
                            "y(0) = C e⁰ = C.",
                        ),
                    ),
                ),
                Field(
                    "a",
                    "a",
                    a,
                    mistakes=(
                        (alpha, "An antiderivative of α t is α t²/2, not α t²."),
                    ),
                ),
                Field(
                    "b",
                    "b",
                    b,
                    mistakes=((-b, "Check the sign: ln|y| = ∫ (α t + β) dt."),),
                ),
            ),
            steps=(
                f"For y ≠ 0 divide by y: y'/y = {_lin([(alpha, 't'), (beta, '')])}. "
                "(y ≡ 0 is also a solution; it does not meet this initial value.)",
                f"Integrate both sides in t: ln|y| = {_lin([(a, 't²'), (b, 't')])} "
                "+ K with one integration constant K.",
                f"Exponentiate: y = C e^({_lin([(a, 't²'), (b, 't')])}) with "
                "C = ±e^K; the sign of y never changes, because a solution "
                "cannot cross the zero solution.",
                f"y(0) = C = {_show(y0)}.",
            ),
            seed=seed,
        )
    c = F(_pick(rng, [1, 2, 3]))
    y0 = F(_pick(rng, [1, 2, 3, 4]), _pick(rng, [1, 2]))
    t0 = F(_pick(rng, [0, 1]))
    t1 = t0 + _pick(rng, [1, 2, 3])
    exact = 1 / (c * (t1 - t0) + 1 / y0)
    flipped = 1 / y0 - c * (t1 - t0)  # 1/y with the sign of c flipped
    # flipped = 0: the sign error divides by zero, there is no value to hint at
    sign_mistake = (
        [
            (
                1 / flipped,
                "An antiderivative of y⁻² is −1/y: the minus sign turns −c into +c.",
            )
        ]
        if flipped != 0
        else []
    )
    c_tex = "" if c == 1 else _show(c) + "\\,"
    return Exercise(
        kind="separable_ivp",
        title="Separating the variables",
        data={"variant": "quadratic", "c": c, "y0": y0, "t0": t0, "t1": t1},
        question=f"Solve $y' = -{c_tex}y^2$ with "
        f"$y({_show(t0)}) = {_frac_tex(y0)}$ by separating the variables, and "
        f"give $y({_show(t1)})$.",
        fields=(
            Field(
                "y",
                f"y({_show(t1)})",
                exact,
                mistakes=(
                    *sign_mistake,
                    (
                        1 / (c * (t1 - t0)) + y0,
                        "Fix the constant inside 1/y = c t + K, not after inverting.",
                    ),
                    (
                        1 / (c * t1 + 1 / y0),
                        f"The initial time is t = {_show(t0)}, not 0.",
                    ),
                ),
            ),
        ),
        steps=(
            f"For y ≠ 0: −y'/y² = {_show(c)}, i.e. (1/y)' = {_show(c)}.",
            f"Integrate: 1/y = {_lin([(c, 't')])} + K.",
            f"Initial value: K = 1/y₀ − {_show(c)}·{_show(t0)} = "
            f"{_show(1 / y0 - c * t0)}.",
            f"y({_show(t1)}) = 1 / ({_show(c)}·{_show(t1)} + "
            f"{_pr(1 / y0 - c * t0)}) = {_show(exact)}. The solution "
            "decays like 1/t, much slower than an exponential.",
        ),
        seed=seed,
    )


def ivp_condition(seed: int) -> Exercise:
    """How a perturbed initial value develops for y' = (alpha + beta t) y."""
    rng = np.random.default_rng(seed)
    while True:
        alpha = F(_pick(rng, [-2, -1, 1, 2]))
        beta = F(_pick(rng, [-2, -1, 1, 2]))
        T = F(_pick(rng, [1, 2, 3, 4]))
        g = alpha * T + beta * T * T / 2
        if g != 0:
            break
    larger = "larger" if g > 0 else "smaller"
    long_run = "yes" if beta < 0 else "no"
    rate = _sum_tex([(alpha, ""), (beta, "t")])
    return Exercise(
        kind="ivp_condition",
        title="Condition of an initial value problem",
        data={"alpha": alpha, "beta": beta, "T": T},
        question=f"The initial value of $y' = ({rate})\\,y$, $y(0) = y_0$ is "
        "disturbed: $\\tilde y(0) = y_0 + \\varepsilon$. The difference "
        "$\\delta(t) = \\tilde y(t) - y(t)$ satisfies "
        "$\\delta(t) = \\varepsilon\\,e^{g(t)}$. Give $g(T)$ for "
        f"$T = {_show(T)}$, say whether $|\\delta(T)|$ is larger or smaller "
        "than $|\\varepsilon|$ (larger/smaller), and whether every perturbation "
        "dies out "
        "as $t \\to \\infty$ (yes/no).",
        fields=(
            Field(
                "g",
                f"g({_show(T)})",
                g,
                mistakes=(
                    (alpha * T + beta * T * T, "∫₀ᵀ β t dt = β T²/2."),
                    (alpha + beta * T, "g is the integral of the rate, not its value."),
                ),
            ),
            Field(
                "larger",
                "|δ(T)| vs |ε| (larger/smaller)",
                larger,
                "choice",
                mistakes=(
                    (
                        "smaller" if larger == "larger" else "larger",
                        "e^g > 1 exactly when g > 0; only the value at T "
                        "counts, not what δ does on the way.",
                    ),
                ),
                options=("larger", "smaller"),
            ),
            Field(
                "dies",
                "dies out as t → ∞? (yes/no)",
                long_run,
                "choice",
                mistakes=(
                    (
                        "no" if long_run == "yes" else "yes",
                        "For large t the term β t²/2 dominates g(t).",
                    ),
                ),
                options=("yes", "no"),
            ),
        ),
        steps=(
            "The equation is linear, so the difference of two solutions "
            f"solves the same equation: δ' = ({_lin([(alpha, ''), (beta, 't')])}) δ, "
            "δ(0) = ε.",
            f"Separating the variables: δ(t) = ε e^g(t) with "
            f"g(t) = {_lin([(alpha, 't'), (beta / 2, 't²')])}.",
            f"g({_show(T)}) = {_show(g)}, so |δ({_show(T)})| = e^{_pr(g)} |ε| is "
            f"{larger} than |ε|"
            + (
                " (δ is not monotone here: the rate α + β t changes sign at "
                f"t = {_show(-alpha / beta)})."
                if 0 < -alpha / beta < T
                else "."
            ),
            f"As t → ∞, g(t) → {'−∞' if beta < 0 else '+∞'}: "
            + (
                "the problem is well-conditioned for long times."
                if beta < 0
                else "the problem is ill-conditioned for long times; no "
                "method can deliver more accuracy than the data allow."
            ),
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# one-step methods by hand
# --------------------------------------------------------------------------


def rk4_step(seed: int) -> Exercise:
    """One step of classical Runge-Kutta: the four slopes T1 .. T4."""
    rng = np.random.default_rng(seed)
    while True:
        lam, dt = _pick(
            rng,
            [(-2, F(1, 2)), (-1, F(1, 2)), (1, F(1, 2)), (2, F(1, 2)), (-1, F(1))],
        )
        lam = F(lam)
        g = F(_pick(rng, [-2, -1, 1, 2]))
        y0 = F(_pick(rng, [-1, 1, 2, 3]))

        def f(t, y, lam=lam, g=g):
            return lam * y + g * t

        T1 = f(0, y0)
        T2 = f(dt / 2, y0 + dt / 2 * T1)
        T3 = f(dt / 2, y0 + dt / 2 * T2)
        T4 = f(dt, y0 + dt * T3)
        y1 = y0 + dt / 6 * (T1 + 2 * T2 + 2 * T3 + T4)
        quarter = y0 + dt / 4 * (T1 + T2 + T3 + T4)  # the mistakes of y1
        no_dt = y0 + (T1 + 2 * T2 + 2 * T3 + T4) / 6
        # a mistake that typed as a decimal would pass for y1: draw again
        if not (_near(quarter, y1) or _near(no_dt, y1)):
            break
    y1_lib = _frac(
        ode.explicit_rk(ode.RK4)(
            lambda t, y: float(lam) * y + float(g) * t, 0.0, np.array([float(y0)]), dt
        )[0]
    )
    rhs = _sum_tex([(lam, "y"), (g, "t")])
    return Exercise(
        kind="rk4_step",
        title="One step of classical Runge–Kutta",
        data={"lam": lam, "g": g, "y0": y0, "dt": dt},
        question=f"For $y' = {rhs}$, $y(0) = {_show(y0)}$ compute one step of "
        f"the classical Runge–Kutta method with $\\delta t = {_frac_tex(dt)}$: "
        "the slopes $T_1 = f(t_0, y_0)$, "
        "$T_2 = f(t_0 + \\frac{\\delta t}{2}, y_0 + \\frac{\\delta t}{2} T_1)$, "
        "$T_3 = f(t_0 + \\frac{\\delta t}{2}, y_0 + \\frac{\\delta t}{2} T_2)$, "
        "$T_4 = f(t_0 + \\delta t, y_0 + \\delta t\\,T_3)$ and "
        "$y_1 = y_0 + \\frac{\\delta t}{6}(T_1 + 2T_2 + 2T_3 + T_4)$.",
        fields=(
            Field("T1", "T₁", T1),
            Field(
                "T2",
                "T₂",
                T2,
                mistakes=(
                    (
                        f(dt / 2, y0 + dt * T1),
                        "T₂ goes half a step: y₀ + (δt/2) T₁.",
                    ),
                    (f(dt / 2, y0), "T₂ is evaluated at y₀ + (δt/2) T₁, not at y₀."),
                ),
            ),
            Field(
                "T3",
                "T₃",
                T3,
                mistakes=((f(dt / 2, y0 + dt / 2 * T1), "T₃ uses T₂, not T₁."),),
            ),
            Field(
                "T4",
                "T₄",
                T4,
                mistakes=(
                    (f(dt, y0 + dt / 2 * T3), "T₄ goes a full step: y₀ + δt T₃."),
                ),
            ),
            Field(
                "y1",
                "y₁",
                y1_lib,
                mistakes=(
                    (quarter, "The weights are 1/6, 2/6, 2/6, 1/6, not 1/4 each."),
                    (no_dt, "The averaged slope is multiplied by δt."),
                ),
            ),
        ),
        steps=(
            f"T₁ = f(0, {_show(y0)}) = {_show(T1)}.",
            f"T₂ = f({_show(dt / 2)}, {_show(y0)} + {_show(dt / 2)}·{_pr(T1)}) "
            f"= f({_show(dt / 2)}, {_show(y0 + dt / 2 * T1)}) = {_show(T2)}.",
            f"T₃ = f({_show(dt / 2)}, {_show(y0)} + {_show(dt / 2)}·{_pr(T2)}) "
            f"= f({_show(dt / 2)}, {_show(y0 + dt / 2 * T2)}) = {_show(T3)}.",
            f"T₄ = f({_show(dt)}, {_show(y0)} + {_show(dt)}·{_pr(T3)}) "
            f"= f({_show(dt)}, {_show(y0 + dt * T3)}) = {_show(T4)}.",
            f"y₁ = {_show(y0)} + {_pr(dt)}/6·({_show(T1)} + 2·{_pr(T2)} + "
            f"2·{_pr(T3)} + {_pr(T4)}) = {_show(y1)}. For y' = f(t) alone the "
            "weights 1/6, 4/6, 1/6 are Simpson's rule.",
        ),
        seed=seed,
    )


def ode_several_steps(seed: int) -> Exercise:
    """Two Heun steps against four Euler steps: the same number of evaluations."""
    rng = np.random.default_rng(seed)
    while True:
        a = F(_pick(rng, [-4, -3, -2, 2, 3]))  # a = 1 or -1: Heun is exact
        s = F(_pick(rng, [1, 2, 3, 4]))
        h = F(_pick(rng, [1, 1, 2]))
        y0 = F(_pick(rng, [1, 2, 3, 4, 5, 6]))
        T = 2 * h

        def f(t, y, a=a, s=s):
            return a * y / (t + s)

        heun, slopes = [y0], []
        for k in range(2):
            t = k * h
            k1 = f(t, heun[-1])
            k2 = f(t + h, heun[-1] + h * k1)
            slopes.append((k1, k2))
            heun.append(heun[-1] + h / 2 * (k1 + k2))
        euler, factors = [y0], []
        for k in range(4):
            factors.append(1 + h / 2 * a / (k * h / 2 + s))
            euler.append(euler[-1] * factors[-1])
        exact = y0 * (1 + T / s) ** int(a)
        err_h, err_e = abs(heun[-1] - exact), abs(euler[-1] - exact)
        if (
            0 not in euler  # an Euler run that is stuck at 0 shows nothing
            and err_h != err_e
            and all(v.denominator <= 1000 for v in (*heun, *euler, exact))
        ):
            break

    def run(tab, dt):
        _, Y = ode.integrate(
            ode.explicit_rk(tab),
            lambda t, y: float(a) * y / (t + float(s)),
            (0.0, float(T)),
            float(y0),
            float(dt),
        )
        return tuple(_frac(v) for v in Y[1:, 0])

    h_lib, e_lib = run(ode.HEUN, h), run(ode.EULER, h / 2)
    closer = "Heun" if err_h < err_e else "Euler"
    other = "Euler" if closer == "Heun" else "Heun"
    # typical slips: no predictor in Heun, Euler with the slope at the new time
    no_predictor, new_time, big_steps = [y0], [y0], [y0]
    for k in range(2):
        y = no_predictor[-1]
        no_predictor.append(y + h / 2 * (f(k * h, y) + f((k + 1) * h, y)))
    for k in range(4):
        new_time.append(new_time[-1] + h / 2 * f((k + 1) * h / 2, new_time[-1]))
        big_steps.append(big_steps[-1] + h * f(k * h, big_steps[-1]))
    t_tex = "t" if s == 1 else f"t/{_show(s)}"
    y0_tex = "" if y0 == 1 else f"{_show(y0)}\\,"
    return Exercise(
        kind="ode_several_steps",
        title="Euler and Heun at equal cost",
        data={"a": a, "s": s, "h": h, "y0": y0},
        question=f"The problem $y' = \\frac{{{_show(a)}\\,y}}{{t + {_show(s)}}}$, "
        f"$y(0) = {_show(y0)}$ has the solution "
        f"$y(t) = {y0_tex}(1 + {t_tex})^{{{_show(a)}}}$. You may evaluate the "
        f"right-hand side four times on the way to $T = {_show(T)}$. Spend them "
        f"on two steps of Heun's method with $\\delta t = {_show(h)}$, or on "
        f"four steps of explicit Euler with $\\delta t = {_frac_tex(h / 2)}$. "
        f"Compute both runs and $y({_show(T)})$. Which run ends closer to the "
        "exact value (Heun/Euler)?",
        fields=(
            Field(
                "heun",
                "Heun y₁, y₂",
                h_lib,
                "vector",
                mistakes=(
                    (
                        tuple(no_predictor[1:]),
                        "T₂ = f(t_k + δt, y_k + δt T₁) uses the Euler predictor, "
                        "not y_k.",
                    ),
                ),
            ),
            Field(
                "euler",
                "Euler y₁, …, y₄",
                e_lib,
                "vector",
                mistakes=(
                    (
                        tuple(new_time[1:]),
                        "Euler takes the slope at the old point: f(t_k, y_k), "
                        "and t₀ = 0.",
                    ),
                    (
                        tuple(big_steps[1:]),
                        "Euler has four steps to reach T, so its step is half "
                        "of Heun's.",
                    ),
                ),
            ),
            Field(
                "exact",
                f"y({_show(T)})",
                exact,
                mistakes=(
                    (
                        y0 * (1 + T / s) ** int(-a),
                        f"The exponent is {_show(a)}, with its sign.",
                    ),
                ),
            ),
            Field(
                "closer",
                "closer to the exact value (Heun/Euler)",
                closer,
                "choice",
                mistakes=(
                    (
                        other,
                        "Compare the two distances to the exact value; the "
                        "higher order decides only for small steps.",
                    ),
                ),
                options=("Heun", "Euler"),
            ),
        ),
        steps=(
            "Heun: T₁ = f(t_k, y_k), T₂ = f(t_k + δt, y_k + δt T₁), "
            "y_(k+1) = y_k + δt/2 (T₁ + T₂). "
            + " ".join(
                f"Step {i}: T₁ = {_show(k1)}, T₂ = {_show(k2)}, "
                f"y{'₁₂'[i - 1]} = {_show(heun[i])}."
                for i, (k1, k2) in enumerate(slopes, start=1)
            ),
            f"Euler: y_(k+1) = (1 + δt·{_pr(a)}/(t_k + {_show(s)})) y_k. The "
            f"four factors are {_vec_text(factors)}, giving "
            f"{_vec_text(euler[1:])}.",
            f"Exact: y({_show(T)}) = {_show(y0)}·{_pr(1 + T / s)}^{_pr(a)} = "
            f"{_show(exact)}.",
            f"Distances to it: Heun {float(err_h):.4g}, Euler {float(err_e):.4g}, "
            f"so {closer} ends closer. "
            + (
                "Two evaluations per step buy order 2 instead of order 1, "
                "which is worth more here than Euler's smaller step."
                if closer == "Heun"
                else "Order 2 pays off only once the step is small. Here "
                "δt/(t + s) is too large at the start, and Heun's second slope "
                "comes from a poor predictor."
            ),
        ),
        seed=seed,
    )


def implicit_euler_step(seed: int) -> Exercise:
    """One implicit Euler step: a linear equation, or a quadratic with one root."""
    rng = np.random.default_rng(seed)
    if int(rng.integers(0, 2)) == 0:
        while True:
            lam = F(_pick(rng, [-6, -4, -3, -2, 1]))
            # lam * dt != 1 for every draw, so the implicit step is solvable
            dt = F(_pick(rng, [F(1, 2), F(1, 4)]))
            g = F(_pick(rng, [-2, -1, 0, 1, 2]))
            y0 = F(_pick(rng, [-1, 1, 2, 4]))
            # lam y0 + g = 0: y0 is a steady state, both steps give y0
            if lam * y0 + g != 0 and not _published("lin", (lam, g, y0)):
                break
        explicit = y0 + dt * (lam * y0 + g)
        implicit = (y0 + dt * g) / (1 - lam * dt)
        _, Y = ode.implicit_euler(
            float(lam), (0.0, float(dt)), float(y0), float(dt), g=lambda t: float(g)
        )
        rhs = _sum_tex([(lam, "y"), (g, "")])
        return Exercise(
            kind="implicit_euler_step",
            title="One implicit Euler step",
            data={"variant": "linear", "lam": lam, "g": g, "y0": y0, "dt": dt},
            question=f"For $y' = {rhs}$, $y(0) = {_show(y0)}$ and "
            f"$\\delta t = {_frac_tex(dt)}$ compute $y_1$ with one explicit "
            "Euler step and with one implicit Euler step "
            "$y_1 = y_0 + \\delta t\\,f(t_1, y_1)$.",
            fields=(
                Field("explicit", "explicit y₁", explicit),
                Field(
                    "implicit",
                    "implicit y₁",
                    _frac(Y[1, 0]),
                    mistakes=(
                        *(
                            [
                                (
                                    (y0 + dt * g) / (1 + lam * dt),
                                    "Bring δt λ y₁ to the left: "
                                    "(1 − λ δt) y₁ = y₀ + δt g.",
                                )
                            ]
                            if 1 + lam * dt != 0
                            else []
                        ),
                        (explicit, "That is explicit Euler; the slope is taken at y₁."),
                    ),
                ),
            ),
            steps=(
                f"Explicit: y₁ = y₀ + δt f(0, y₀) = {_show(explicit)}.",
                f"Implicit: y₁ = y₀ + δt ({_lin([(lam, 'y₁'), (g, '')])}), so "
                f"(1 − {_pr(lam)}·{_show(dt)}) y₁ = "
                + (f"{_show(y0)} + {_show(dt)}·{_pr(g)}." if g else f"{_show(y0)}."),
                f"y₁ = {_show(y0 + dt * g)} / {_pr(1 - lam * dt)} = {_show(implicit)}. "
                "For a linear f the implicit step is one linear equation.",
            ),
            seed=seed,
        )
    # y' = -c y^2: the implicit step is a quadratic; 1 + 4 c dt y0 a square
    c = F(_pick(rng, [1, 2]))
    q = F(_pick(rng, [F(1, 2), F(1), F(2)]))  # q = c dt
    s = _pick(rng, [3, 5, 7])
    dt = q / c
    y0 = F(s * s - 1) / (4 * q)
    if y0 > 12:
        s, y0 = 3, F(8) / (4 * q)
    explicit = y0 - dt * c * y0 * y0
    implicit = F(s - 1) / (2 * q)
    negative = F(-1 - s) / (2 * q)
    exact = y0 / (1 + q * y0)
    _, Y = ode.implicit_euler_newton(
        lambda t, y: -float(c) * y**2,
        (0.0, float(dt)),
        float(y0),
        float(dt),
        jac=lambda t, y: np.array([[-2 * float(c) * y[0]]]),
    )
    c_tex = "" if c == 1 else _show(c) + "\\,"
    return Exercise(
        kind="implicit_euler_step",
        title="One implicit Euler step (nonlinear)",
        data={"variant": "quadratic", "c": c, "y0": y0, "dt": dt},
        question=f"For $y' = -{c_tex}y^2$, $y(0) = {_frac_tex(y0)}$ and "
        f"$\\delta t = {_frac_tex(dt)}$ compute $y_1$ with one explicit Euler "
        "step, with one implicit Euler step (solve the quadratic equation for "
        "$y_1$ and keep the admissible root), and the exact "
        f"$y({_frac_tex(dt)})$.",
        fields=(
            Field("explicit", "explicit y₁", explicit),
            Field(
                "implicit",
                "implicit y₁",
                _frac(Y[1, 0]),
                mistakes=(
                    (
                        negative,
                        "Keep the root that tends to y₀ as δt → 0; the negative "
                        "root has no meaning here.",
                    ),
                    (explicit, "That is explicit Euler; the slope is taken at y₁."),
                ),
            ),
            Field(
                "exact",
                f"exact y({_show(dt)})",
                exact,
                mistakes=(
                    (1 / (1 / y0 - c * dt), "An antiderivative of y⁻² is −1/y."),
                ),
            ),
        ),
        steps=(
            f"Explicit: y₁ = {_show(y0)} − {_show(dt)}·{_show(c)}·{_pr(y0)}² = "
            f"{_show(explicit)}: the step overshoots far below the solution.",
            f"Implicit: y₁ = y₀ − {_lin([(q, 'y₁²')])}, i.e. "
            f"{_lin([(q, 'y₁²'), (1, 'y₁'), (-y0, '')])} = 0.",
            f"Discriminant 1 + 4·{_pr(q)}·{_pr(y0)} = {s * s} = {s}². Roots "
            + (f"(−1 ± {s}) / {_pr(2 * q)}" if 2 * q != 1 else f"−1 ± {s}")
            + f": {_show(implicit)} and {_show(negative)}.",
            f"Only {_show(implicit)} tends to y₀ as δt → 0 (and is positive like "
            "the exact solution); Newton's method started at y₀ also finds it.",
            f"Exact: 1/y = 1/y₀ + {_show(c)} t, y({_show(dt)}) = {_show(exact)}.",
        ),
        seed=seed,
    )


def trapezoid_predictor_corrector(seed: int) -> Exercise:
    """Implicit trapezoid rule versus its predictor-corrector version (Heun)."""
    rng = np.random.default_rng(seed)
    while True:
        lam = F(_pick(rng, [-3, -2, -1, 1, 2]))
        dt = F(_pick(rng, [F(1, 2), F(1, 4)]))
        g = F(_pick(rng, [-2, -1, 1, 2]))
        y0 = F(_pick(rng, [-1, 1, 2, 3]))
        # not the steady state (every value would be y0), not excluded
        if lam * y0 + g != 0 and not _published("lin", (lam, g, y0)):
            break

    def f(y):
        return lam * y + g

    trap = (y0 + dt / 2 * f(y0) + dt / 2 * g) / (1 - lam * dt / 2)
    pred = y0 + dt * f(y0)
    pc1 = y0 + dt / 2 * (f(y0) + f(pred))
    pc2 = y0 + dt / 2 * (f(y0) + f(pc1))

    def lib(m):
        _, Y = ode.predictor_corrector(
            lambda t, y: float(lam) * y + float(g),
            (0.0, float(dt)),
            float(y0),
            float(dt),
            "trapezoid",
            m,
        )
        return _frac(Y[1, 0])

    rhs = _sum_tex([(lam, "y"), (g, "")])
    return Exercise(
        kind="trapezoid_predictor_corrector",
        title="Trapezoid rule and predictor-corrector",
        data={"lam": lam, "g": g, "y0": y0, "dt": dt},
        question=f"Integrating $y' = {rhs}$ from $t_0 = 0$ to $t_1 = \\delta t$ "
        "with the trapezoid rule gives the implicit formula "
        "$y_1 = y_0 + \\frac{\\delta t}{2}(f(y_0) + f(y_1))$. For "
        f"$y_0 = {_show(y0)}$ and $\\delta t = {_frac_tex(dt)}$ compute: the "
        "implicit $y_1$ (solve the linear equation), the predictor-corrector "
        "value with an explicit Euler predictor and one correction, and the "
        "value after a second correction.",
        fields=(
            Field(
                "trap",
                "implicit trapezoid y₁",
                trap,
                mistakes=(
                    (
                        (y0 + dt / 2 * f(y0)) / (1 - lam * dt / 2),
                        "f(y₁) = λ y₁ + g: the constant g of the new slope stays "
                        "on the right.",
                    ),
                ),
            ),
            Field(
                "pc1",
                "one correction",
                lib(1),
                mistakes=(
                    (
                        y0 + dt * f(pred),
                        "The corrector averages both slopes: δt/2 (f(y₀) + f(ỹ₁)).",
                    ),
                    (pred, "That is only the predictor (explicit Euler)."),
                ),
            ),
            Field("pc2", "two corrections", lib(2)),
        ),
        steps=(
            f"Implicit: (1 − {_pr(lam * dt / 2)}) y₁ = y₀ + δt/2 f(y₀) + δt/2·g, "
            f"y₁ = {_show(trap)}.",
            f"Predictor (Euler): ỹ₁ = y₀ + δt f(y₀) = {_show(pred)}.",
            f"First correction: y₀ + δt/2 (f(y₀) + f(ỹ₁)) = {_show(pc1)}. This "
            "is exactly Heun's method.",
            f"Second correction (insert {_show(pc1)}): {_show(pc2)}. Each "
            "correction is one more evaluation of f; the iteration approaches "
            f"the implicit value only while |λ δt/2| = {_show(abs(lam * dt / 2))} < 1, "
            "and the method stays explicit, with a bounded stability region.",
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# multistep: midpoint rule with an Euler starter
# --------------------------------------------------------------------------


def midpoint_steps(seed: int) -> Exercise:
    """Explicit midpoint rule with an Euler starter: watch the parasitic mode."""
    rng = np.random.default_rng(seed)
    while True:
        lam = F(_pick(rng, [-1, -2, -3]))
        dt = F(_pick(rng, [F(1), F(1, 2), F(1, 4)]))
        g = F(_pick(rng, [0, 1, 2, -1]))
        y0 = F(_pick(rng, [0, 1, 2, 3]))
        star = -g / lam
        if y0 == star:
            continue
        ys = [y0, y0 + dt * (lam * y0 + g)]
        for _k in range(1, 5):
            ys.append(ys[-2] + 2 * dt * (lam * ys[-1] + g))
        if (
            abs(ys[5] - star) != abs(y0 - star)
            and max(abs(v) for v in ys) < 2000
            and not _published("lin", (lam, g, y0))
            and not _published("seq", ys[1:])
        ):
            break
    larger = "larger" if abs(ys[5] - star) > abs(y0 - star) else "smaller"
    _, Y = ode.midpoint_rule(
        lambda t, y: float(lam) * y + float(g),
        (0.0, float(5 * dt)),
        float(y0),
        float(dt),
        starter=ode.explicit_rk(ode.EULER),
    )
    lib = tuple(_frac(v) for v in Y[1:, 0])
    wrong = [y0, ys[1]]
    for _k in range(1, 5):
        wrong.append(wrong[-1] + 2 * dt * (lam * wrong[-1] + g))
    rhs = _sum_tex([(lam, "y"), (g, "")])
    return Exercise(
        kind="midpoint_steps",
        title="Midpoint rule with an Euler start",
        data={"lam": lam, "g": g, "y0": y0, "dt": dt},
        question=f"Apply the two-step midpoint rule "
        "$y_{k+1} = y_{k-1} + 2\\,\\delta t\\,f(t_k, y_k)$ to "
        f"$y' = {rhs}$, $y(0) = {_show(y0)}$ with "
        f"$\\delta t = {_frac_tex(dt)}$; get $y_1$ from one explicit Euler "
        "step. Give $y_1, \\dots, y_5$ and say whether the distance "
        f"$|y_5 - y^*|$ to the steady state $y^* = {_frac_tex(star)}$ is larger "
        "or smaller than $|y_0 - y^*|$ (larger/smaller).",
        fields=(
            Field(
                "ys",
                "y₁, …, y₅",
                lib,
                "vector",
                mistakes=(
                    (
                        tuple(wrong[1:]),
                        "The midpoint rule jumps from y_(k−1), not from y_k: "
                        "y_(k+1) = y_(k−1) + 2δt f_k.",
                    ),
                ),
            ),
            Field(
                "trend",
                "|y₅ − y*| vs. |y₀ − y*| (larger/smaller)",
                larger,
                "choice",
                mistakes=(
                    (
                        "smaller" if larger == "larger" else "larger",
                        "Compare the two distances with the numbers you computed.",
                    ),
                ),
                options=("larger", "smaller"),
            ),
        ),
        steps=(
            f"Euler start: y₁ = y₀ + δt f(y₀) = {_show(ys[1])}.",
            f"Then y₂ = y₀ + 2δt f(y₁), y₃ = y₁ + 2δt f(y₂), …: {_vec_text(ys[1:])}.",
            f"The exact solution approaches y* = {_show(star)} monotonically. "
            f"The distances |y_k − y*| are {_vec_text(abs(v - star) for v in ys)}, "
            f"so at k = 5 the distance is {larger}.",
            "The error obeys e_(k+1) = e_(k−1) + 2λδt e_k, whose roots are "
            "μ = λδt ± √(1 + λ²δt²). The root λδt − √(1 + λ²δt²) has modulus "
            "above 1 for every δt > 0: an alternating mode that grows for "
            "every step size, so the iterates oscillate away in the long run.",
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# error notions, a loan, stiff closed forms
# --------------------------------------------------------------------------

_METHODS = (
    ("explicit Euler", ode.EULER),
    ("Heun's method", ode.HEUN),
    ("classical Runge–Kutta", ode.RK4),
    ("the three-step Adams–Bashforth method", None),
)


def local_vs_global(seed: int) -> Exercise:
    """How local error, defect and global error scale when dt shrinks."""
    rng = np.random.default_rng(seed)
    name, tab = _METHODS[int(rng.integers(0, len(_METHODS)))]
    p = tab.order if tab is not None else len(ode.adams_bashforth_coefficients(3))
    r = int(_pick(rng, [2, 3, 4] if p < 4 else [2, 3]))
    ask_conv = bool(rng.integers(0, 2))
    notion = "convergence" if ask_conv else "consistency"
    limit = (
        "$\\max_k |y_k - y(t_k)| \\to 0$ as $\\delta t \\to 0$"
        if ask_conv
        else "$\\frac{1}{\\delta t}|u_k(t_{k+1}) - y_{k+1}| \\to 0$ as "
        "$\\delta t \\to 0$"
    )
    local, glob = F(r) ** (p + 1), F(r) ** p
    return Exercise(
        kind="local_vs_global",
        title="Local and global error",
        data={"p": p, "r": r, "method": name, "ask_conv": ask_conv},
        question=f"Run {name} (order $p = {p}$) on a smooth problem and divide "
        f"the step $\\delta t$ by ${r}$. By which factor (asymptotically) does "
        "the local error $|u_k(t_{k+1}) - y_{k+1}|$ of one step shrink, where "
        "$u_k$ is the exact solution through $(t_k, y_k)$? By which factor the "
        "local error divided by $\\delta t$ (the defect of the difference "
        "quotient)? By which factor the global error "
        "$\\max_k |y_k - y(t_k)|$? Finally, which property does "
        f"{limit} express (consistency/convergence)?",
        fields=(
            Field(
                "local",
                "local error factor",
                local,
                mistakes=(
                    (
                        glob,
                        "One step errs by O(δt^(p+1)): the local error has one "
                        "power more than the global one.",
                    ),
                ),
            ),
            Field(
                "defect",
                "defect factor",
                glob,
                mistakes=(
                    (local, "The defect is the local error divided by δt: O(δt^p)."),
                ),
            ),
            Field(
                "global",
                "global error factor",
                glob,
                mistakes=(
                    (
                        local,
                        f"There are {r} times as many steps, so the global error "
                        "has one power of δt less than the local error.",
                    ),
                ),
            ),
            Field(
                "notion",
                "property (consistency/convergence)",
                notion,
                "choice",
                mistakes=(
                    (
                        "consistency" if ask_conv else "convergence",
                        "Consistency is about one step from exact data; "
                        "convergence about the computed values at all grid points.",
                    ),
                ),
                options=("consistency", "convergence"),
            ),
        ),
        steps=(
            f"Order p = {p}: the local (one-step) error is C δt^{p + 1}, so it "
            f"shrinks by {r}^{p + 1} = {_show(local)}.",
            f"The defect (local error / δt) is O(δt^{p}): factor {r}^{p} = "
            f"{_show(glob)}. Texts that call the defect the local error say "
            "'local error of order p' for the same method.",
            f"Reaching the end needs {r} times as many steps, each making a "
            f"{_show(local)} times smaller error: the global error shrinks by "
            f"{_show(local)}/{r} = {_show(glob)} (if the method is stable, the "
            "carried errors are not amplified).",
            f"The limit in the question is the definition of {notion}. "
            "Convergence implies consistency; the converse needs stability.",
        ),
        seed=seed,
    )


def euler_interest(seed: int) -> Exercise:
    """Paying off a loan is explicit Euler for y' = rho y - r."""
    rng = np.random.default_rng(seed)
    while True:
        rho = F(_pick(rng, [F(1, 20), F(1, 10), F(1, 5), F(1, 4), F(2, 5)]))
        m = int(_pick(rng, [1, 2, 4]))
        y0 = F(100 * int(rng.integers(2, 31)))
        share = F(_pick(rng, [F(1, 2), F(4, 5), F(3, 2), F(2), F(5, 2), F(3)]))
        r = share * rho * y0  # share < 1: the payments do not cover the interest
        dt = F(1, m)
        q = 1 + rho * dt  # factor per period
        star = r / rho
        cont = float(star) + float(y0 - star) * np.exp(float(3 * rho * dt))
        ys = [y0]
        for _ in range(3):
            ys.append(ys[-1] + dt * (rho * ys[-1] - r))
        count = 0
        if share > 1:
            y = y0
            while y > 0:
                y = q * y - r * dt
                count += 1
        # the two mistakes of y1, y2, y3: neither may pass as a decimal
        pay_first, whole_rate = [y0], [y0]
        for _ in range(3):
            pay_first.append(q * (pay_first[-1] - r * dt))
            whole_rate.append(q * whole_rate[-1] - r)
        if (
            r.denominator == 1
            and (r * dt).denominator == 1
            and (count == 0 or 4 <= count <= 25)
            and cont > 0  # the continuous debt is not paid off either
            and all(v.denominator <= 1000 and 0 < v < 10_000 for v in (*ys, star))
            and not any(
                _near(tuple(m[1:]), tuple(ys[1:])) for m in (pay_first, whole_rate)
            )
        ):
            break
    _, Y = ode.integrate(
        ode.explicit_rk(ode.EULER),
        lambda t, y: float(rho) * y - float(r),
        (0.0, 3.0 / m),
        float(y0),
        1.0 / m,
    )
    y_lib = tuple(_frac(v) for v in Y[1:, 0])
    side = "above" if share > 1 else "below"
    no_interest = -(-y0 // (r * dt))
    period = {1: "year", 2: "half-year", 4: "quarter"}[m]
    growth = (
        f"1 + {_show(rho)}" if m == 1 else f"1 + {_pr(rho)}/{m}"
    ) + f" = {_show(q)}"
    if count:
        gone = (
            f"The debt is gone when {_show(star)} − {_show(star - y0)}·{_pr(q)}^k "
            f"≤ 0, i.e. {_pr(q)}^k ≥ {_show(star / (star - y0))}: for the first "
            f"time at k = {count} ({_pr(q)}^{count - 1} ≈ "
            f"{float(q ** (count - 1)):.4g}, {_pr(q)}^{count} ≈ "
            f"{float(q**count):.4g})."
        )
    else:
        gone = (
            f"y₀ lies above {_show(star)}, so the distance y_k − {_show(star)} is "
            "positive and grows: the payments do not even cover the interest and "
            "the debt is never paid off. The answer is 0."
        )
    return Exercise(
        kind="euler_interest",
        title="Paying off a loan as Euler's method",
        data={"rho": rho, "m": m, "y0": y0, "r": r},
        question=f"A loan of ${_show(y0)}$ costs interest at the rate "
        f"$\\rho = {_frac_tex(rho)}$ per year and is paid back at the rate "
        f"$r = {_show(r)}$ per year. If both ran continuously, the debt would "
        "follow $y' = \\rho\\,y - r$. In fact, at the end of every "
        f"{period} the interest for that time, $\\rho\\,\\delta t$ of the current "
        "debt, is added and the payment $r\\,\\delta t$ is taken off: one explicit "
        "Euler step with "
        f"$\\delta t = {_frac_tex(dt)}$. Give the debt $y^*$ that would stay "
        "constant, the debt $y_1, y_2, y_3$ after the first three payments, and "
        "the number of payments until nothing is left (the last one may be "
        "smaller; enter 0 if that never happens). Does $y_3$ lie above or below "
        "the debt of the continuous model at the same time (above/below)?",
        fields=(
            Field(
                "star",
                "constant debt y*",
                star,
                mistakes=(
                    (r * rho, "Set y' = 0: ρ y* = r, so divide r by ρ."),
                    (y0, "Set y' = 0, not t = 0: ρ y* = r."),
                ),
            ),
            Field(
                "ys",
                "y₁, y₂, y₃",
                y_lib,
                "vector",
                mistakes=(
                    (
                        tuple(pay_first[1:]),
                        "The interest is charged on the debt before the payment: "
                        "y_k + δt (ρ y_k − r).",
                    ),
                    (
                        tuple(whole_rate[1:]),
                        "One payment is r δt, not a whole year's r.",
                    ),
                ),
            ),
            Field(
                "count",
                "number of payments (0: never)",
                F(count),
                mistakes=(
                    (F(no_interest), "That ignores the interest: y₀/(r δt)."),
                    (F(count - 1), "After that payment some debt is still left."),
                )
                if count
                else ((F(no_interest), "That ignores the interest: the debt grows."),),
            ),
            Field(
                "side",
                "y₃ vs. the continuous model (above/below)",
                side,
                "choice",
                mistakes=(
                    (
                        "below" if side == "above" else "above",
                        "Compare the distances to y*: Euler multiplies them by "
                        "1 + ρ δt per step, the exact solution by e^(ρ δt), "
                        "which is larger.",
                    ),
                ),
                options=("above", "below"),
            ),
        ),
        steps=(
            f"y' = 0 for y* = r/ρ = {_show(r)}/{_pr(rho)} = {_show(star)}. For "
            "ρ > 0 this steady state repels: a smaller debt shrinks, a larger "
            "one grows.",
            f"One step: y_(k+1) = y_k + δt (ρ y_k − r) = {_pr(q)}·y_k − "
            f"{_show(r * dt)} with the factor {growth}. This gives "
            f"{_vec_text(ys[1:])}.",
            f"In closed form y_k − y* = {_pr(q)}^k (y₀ − y*). " + gone,
            f"The continuous model has e^(ρ δt) > 1 + ρ δt instead, so it moves "
            f"away from y* faster: y({_show(3 * dt)}) ≈ {cont:.2f}, and y₃ ≈ "
            f"{float(ys[3]):.2f} lies {side} it.",
        ),
        seed=seed,
    )


def stiff_step_limit(seed: int) -> Exercise:
    """Closed-form Euler iterates on y' = -lambda (y - c) and the step limit."""
    rng = np.random.default_rng(seed)
    lam = F(_pick(rng, [10, 20, 40, 50, 100]))
    q = F(_pick(rng, [F(1, 2), F(3, 2), F(5, 2), F(3), F(1, 4)]))
    dt = q / lam
    c = F(_pick(rng, [-1, 1, 2]))
    y0 = c + _pick(rng, [-2, -1, 1, 2])
    k = 3
    expl = c + (1 - q) ** k * (y0 - c)
    impl = c + (y0 - c) / (1 + q) ** k
    stable = "yes" if abs(1 - q) <= 1 else "no"
    _, Ye = ode.integrate(
        ode.explicit_rk(ode.EULER),
        lambda t, y: -float(lam) * (y - float(c)),
        (0.0, float(k * dt)),
        float(y0),
        float(dt),
    )
    _, Yi = ode.implicit_euler(
        -float(lam),
        (0.0, float(k * dt)),
        float(y0),
        float(dt),
        g=lambda t: float(lam * c),
    )
    return Exercise(
        kind="stiff_step_limit",
        title="Euler on a stiff problem in closed form",
        data={"lam": lam, "c": c, "y0": y0, "dt": dt, "k": k},
        question="Take $y' = -\\lambda\\,(y - c)$ with "
        f"$\\lambda = {_show(lam)}$ and $c = {_show(c)}$, that is "
        f"$y' = -{_show(lam)}\\,({_sum_tex([(1, 'y'), (-c, '')])})$, with "
        f"$y(0) = {_show(y0)}$ and $\\delta t = {_frac_tex(dt)}$. Show by "
        "induction that explicit Euler gives "
        "$y_k - c = (1 - \\lambda\\,\\delta t)^k (y_0 - c)$ and implicit Euler "
        "$y_k - c = (1 + \\lambda\\,\\delta t)^{-k} (y_0 - c)$. Give $y_3$ for "
        "both, the largest step for which explicit Euler is stable, and "
        "whether this $\\delta t$ is stable for explicit Euler (yes/no).",
        fields=(
            Field(
                "explicit",
                "explicit y₃",
                _frac(Ye[-1, 0]),
                mistakes=(
                    (
                        (1 - q) ** k * y0,
                        "Only the distance y − c is multiplied by the factor.",
                    ),
                ),
            ),
            Field(
                "implicit",
                "implicit y₃",
                _frac(Yi[-1, 0]),
                mistakes=(
                    ((1 - q) ** k * (y0 - c) + c, "Implicit Euler divides by 1 + λδt."),
                ),
            ),
            Field(
                "limit",
                "largest stable δt",
                F(2) / lam,
                mistakes=((F(1) / lam, "|1 − λδt| ≤ 1 holds up to λδt = 2."),),
            ),
            Field(
                "stable",
                "explicit stable? (yes/no)",
                stable,
                "choice",
                mistakes=(
                    (
                        "no" if stable == "yes" else "yes",
                        "Stable means |1 − λ δt| ≤ 1.",
                    ),
                ),
                options=("yes", "no"),
            ),
        ),
        steps=(
            "With e_k = y_k − c, explicit Euler gives e_(k+1) = e_k − λδt e_k "
            "= (1 − λδt) e_k; induction over k gives the closed form. Implicit "
            "Euler gives e_(k+1) = e_k − λδt e_(k+1), so e_(k+1) = e_k / (1 + λδt).",
            f"λδt = {_show(q)}: explicit factor 1 − λδt = {_show(1 - q)}, "
            f"y₃ = {_show(c)} + {_pr(1 - q)}³·{_pr(y0 - c)} = {_show(expl)}.",
            f"Implicit factor 1/(1 + λδt) = {_show(1 / (1 + q))}, "
            f"y₃ = {_show(c)} + {_pr(y0 - c)}/{_pr(1 + q)}³ = {_show(impl)}.",
            f"Explicit Euler is stable for |1 − λδt| ≤ 1, i.e. δt ≤ 2/λ = "
            f"{_show(F(2) / lam)}; here {'it is' if stable == 'yes' else 'it is not'}. "
            "Implicit Euler is stable for every δt.",
        ),
        seed=seed,
    )


# (z, rational roots of mu^2 - 2 z mu - 1) for the midpoint rule: 1 + z^2 is
# a square, so both roots z +- sqrt(1 + z^2) are exact fractions
_MIDPOINT_Z = {
    F(-3, 4): (F(1, 2), F(-2)),
    F(-4, 3): (F(1, 3), F(-3)),
    F(-5, 12): (F(2, 3), F(-3, 2)),
    F(3, 4): (F(2), F(-1, 2)),
    F(4, 3): (F(3), F(-1, 3)),
    F(5, 12): (F(3, 2), F(-2, 3)),
}

_TROUBLE_HINTS = {
    "problem": "With a < 0 the exact solutions approach each other: the "
    "problem is well-conditioned.",
    "growing": "With a > 0 every perturbation grows like e^(a t), whatever the "
    "method: the problem itself is ill-conditioned.",
    "step": "The midpoint rule's parasitic root has modulus above 1 for every "
    "δt > 0 on a decaying problem: a smaller step does not cure it.",
    "method": "Explicit Euler is stable for δt ≤ 2/|a|: a smaller step (or an "
    "implicit method) cures it. Too large a step for a fast decay is stiffness.",
    "none": "A per-step factor of modulus above 1 amplifies errors while the "
    "exact solution decays.",
    "damped": "All per-step factors have modulus at most 1: errors are damped.",
}


def diagnose_trouble(seed: int) -> Exercise:
    """Ill-conditioned problem, too large a step, or an unstable method?"""
    rng = np.random.default_rng(seed)
    method = _pick(rng, ["explicit Euler", "implicit Euler", "midpoint rule"])
    growing = int(rng.integers(0, 3)) == 0
    if method == "midpoint rule":
        z = _pick(rng, [z for z in _MIDPOINT_Z if (z > 0) == growing])
    else:
        # z = 1 would make implicit Euler's 1/(1 - z) infinite
        z_up = [F(1, 4), F(1, 2), F(3, 4)]
        z_down = [F(-1, 4), F(-1, 2), F(-3, 2), F(-5, 2), F(-3)]
        z = _pick(rng, z_up if growing else z_down)
    a = F(_pick(rng, [F(1, 2), F(1), F(3), F(4)] if growing else [-3, -4, -10, -30]))
    dt = z / a
    c = F(_pick(rng, [-1, 0, 1, 3]))
    y0 = c + _pick(rng, [-2, -1, 1, 2])
    # a whole number of steps, so the run ends exactly at T
    T = _pick(rng, [4, 5, 6, 8]) * dt
    g = a * T

    if method == "midpoint rule":
        roots = _MIDPOINT_Z[z]
        factor = max(abs(r) for r in roots)
        wrong_factor = (
            min(abs(r) for r in roots),
            "Both roots of μ² − 2zμ − 1 = 0 matter; the larger |μ| decides.",
        )
        factor_rule = (
            f"The midpoint rule's error obeys e_(k+1) = e_(k−1) + 2z e_k with "
            f"z = aδt = {_show(z)}; the roots of μ² − 2zμ − 1 = 0 are "
            f"z ± √(1 + z²) = {_show(roots[0])} and {_show(roots[1])}, the "
            f"larger modulus is {_show(factor)}."
        )
    else:
        tab = ode.EULER if method == "explicit Euler" else ode.IMPLICIT_EULER
        factor = abs(_frac(ode.stability_function(tab, float(z)).real))
        if method == "explicit Euler":
            wrong_factor = (
                abs(1 - z),
                "R(z) = 1 + z with z = aδt; a carries its sign.",
            )
            factor_rule = (
                f"Explicit Euler multiplies the error by R(z) = 1 + z, "
                f"z = aδt = {_show(z)}: |R| = {_show(factor)}."
            )
        else:
            wrong_factor = (abs(1 + z), "Implicit Euler divides: R(z) = 1/(1 − z).")
            factor_rule = (
                f"Implicit Euler multiplies the error by R(z) = 1/(1 − z), "
                f"z = aδt = {_show(z)}: |R| = {_show(factor)}."
            )

    method_name = method if method == "midpoint rule" else method + " method"
    if growing:
        trouble = "problem"
    elif method == "midpoint rule":
        trouble = "method"
    elif factor > 1:
        trouble = "step"
    else:
        trouble = "none"
    hint_for = {
        "problem": _TROUBLE_HINTS["growing" if growing else "problem"],
        "step": _TROUBLE_HINTS["growing" if growing else "step"],
        "method": _TROUBLE_HINTS["growing" if growing else "method"],
        "none": _TROUBLE_HINTS["growing" if growing else "none"],
    }
    if trouble == "none":
        hint_for["step"] = hint_for["method"] = _TROUBLE_HINTS["damped"]
    options = ("problem", "step", "method", "none")
    coef = {F(1): "", F(-1): "-"}.get(a, _frac_tex(a) + "\\,")
    shifted = _sum_tex([(1, "y"), (-c, "")])
    rhs = f"{coef}y" if c == 0 else shifted if coef == "" else f"{coef}({shifted})"
    verdict = {
        "problem": "the problem: a > 0 makes it ill-conditioned, every method "
        "inherits the growth",
        "method": "the method: the midpoint rule amplifies errors at every step "
        "size on a decaying problem",
        "step": f"the step: |R| > 1 although the problem is well-conditioned; "
        f"explicit Euler needs δt ≤ 2/|a| = {_show(2 / abs(a))} (stiffness)",
        "none": "none: a well-conditioned problem and a step that damps errors",
    }[trouble]
    return Exercise(
        kind="diagnose_trouble",
        title="Problem, step or method: what goes wrong?",
        data={"a": a, "c": c, "y0": y0, "dt": dt, "T": T, "method": method},
        question="The IVP $y' = a\\,(y - c)$ with "
        f"$a = {_frac_tex(a)}$ and $c = {_show(c)}$, that is $y' = {rhs}$, "
        f"with $y(0) = {_show(y0)}$ on $[0, T]$, $T = {_frac_tex(T)}$, is solved with "
        f"the {method_name} and step "
        f"$\\delta t = {_frac_tex(dt)}$. A perturbation $\\varepsilon$ of $y_0$ "
        "changes the exact solution at $T$ by $\\varepsilon\\,e^{g}$: give "
        "$g$. Give the largest modulus of the per-step factors of the method "
        "for this equation (for the midpoint rule: the larger $|\\mu|$ with "
        "$\\mu^2 - 2z\\mu - 1 = 0$, $z = a\\,\\delta t$). Then name the trouble: "
        "an ill-conditioned problem (problem), a step too large for a method "
        "that works with smaller steps (step), a method that amplifies errors "
        "for every step size (method), or none (none).",
        fields=(
            Field(
                "g",
                "g",
                g,
                mistakes=(
                    (a, "The perturbation solves δ' = aδ, so g = a·T."),
                    (-g, "δ(T) = ε e^(aT): the sign of a stays."),
                ),
            ),
            Field(
                "factor", "largest |factor| per step", factor, mistakes=(wrong_factor,)
            ),
            Field(
                "trouble",
                "trouble (problem/step/method/none)",
                trouble,
                "choice",
                mistakes=tuple((o, hint_for[o]) for o in options if o != trouble),
                options=options,
            ),
        ),
        steps=(
            "The difference δ of two exact solutions solves δ' = aδ, so "
            f"δ(T) = ε e^(aT) and g = {_pr(a)}·{_pr(T)} = {_show(g)}: the "
            "problem is " + ("ill-conditioned." if growing else "well-conditioned."),
            f"The distance e_k = {_lin([(1, 'y_k'), (-c, '')])} to the steady "
            f"state y = {_show(c)} follows the method applied to e' = a e. "
            + factor_rule,
            f"The trouble is {verdict}.",
        ),
        seed=seed,
    )


GENERATORS: dict[int, dict[str, Callable[[int], Exercise]]] = {
    5: {
        "separating the variables": separable_ivp,
        "condition of an IVP": ivp_condition,
        "one classical Runge–Kutta step": rk4_step,
        "Euler and Heun at equal cost": ode_several_steps,
        "one implicit Euler step": implicit_euler_step,
        "trapezoid rule and predictor-corrector": trapezoid_predictor_corrector,
        "midpoint rule with an Euler start": midpoint_steps,
        "local and global error": local_vs_global,
        "paying off a loan as Euler's method": euler_interest,
        "Euler on a stiff problem in closed form": stiff_step_limit,
        "problem, step or method?": diagnose_trouble,
    }
}
