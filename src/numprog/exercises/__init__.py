"""Practice mode: generated hand-calculation exercises with worked solutions.

Every generator takes a seed and returns an Exercise: a question, the answer
fields a student fills in, and the solution step by step. The numbers are
chosen so the calculation stays pleasant on paper (small integers, exact
fractions), and the answers are computed by the package's own functions
(divided_differences, lu_partial_pivot, fft, ...), so the checker always
agrees with the implementation it practises. The tests check every
generator for many seeds against the library and NumPy.

All numbers are generated, and no task is copied from a course sheet. Many
task types are standard ones that every numerics course uses; a few
generators keep a short list of fingerprints (SHA-256 digests) of instances
that appear in exercises elsewhere and draw again when they hit one.

Contents:
    data types      Field, Exercise
    checking        parse_number, check_field, Field.diagnose (typical
                    mistakes: a wrong answer that matches one gets a hint)
    generators      GENERATORS (by chapter), make, names, plus one function
                    per exercise type (ieee_encode, newton_scheme, ...)
    worksheets      worksheet (Markdown or printable HTML with a separate
                    solution page), worksheet_pdf (the same sheet as a PDF,
                    typeset with matplotlib alone and meant to work in the
                    browser too; loaded on first use), and a command line:
                    python -m numprog.exercises --chapter 2 --count 6 --seed 1
                    (--format pdf -o sheet.pdf for the PDF)

Layout of the package:
    core                    Field, Exercise, parsing, checking, formatting
    number_systems          generators of chapter 1
    foundations             generators of chapters 3 and 5
    interpolation_systems   generators of chapters 2 and 4
    linear_algebra_hardware generators of chapters 6-8
    practice_ch03 ... _ch08 further generators of chapters 3-8
    registry                GENERATORS, names, make
    worksheet               worksheet, worksheet_exercises, main
    pdf                     worksheet_pdf, typeset_markdown (A4 layout engine)

Answer formats a student may type:
    numbers         3/4, -0.75, 1,5, 1.5e-3; complex as 2 - 3i, -3i + 2,
                    (2-3j) or 1e-3 + i. An integer or p/q must equal the
                    answer exactly; only decimals (a point, a comma or an
                    exponent) get a relative tolerance of 1e-3, and an
                    integer answer needs the exact integer (1024 or
                    1.024e3, not 1023.5). The minus sign may be -, − or –.
                    Mixed numbers like 1 1/2 are refused (type 3/2), and
                    so is any space between two digits. A box whose
                    question asks for a fraction takes only the exact
                    value, no rounded decimal. A rounded value typed exactly
                    (1741 for 8704/5) is wrong, and the hint says so.
    bits            0100 0001 ... (spaces, '_' and '|' are ignored)
    hex             0x41A40000, 41a40000 or 41 A4 00 00
    vector          1, 0, -1 or 1/2 3/4 or [1; 2] (commas, semicolons or
                    spaces; each entry compared like a number)
    permutation     3 1 2, 3,1,2, (3, 1, 2) or [3; 1; 2] (row order after
                    pivoting, 1-based)
    choice          one word from a list (e.g. subnormal, yes), any case;
                    a dash, a hyphen or a space between two words are
                    the same (Gauss–Seidel, gauss-seidel, Gauss Seidel)
A response in none of these formats is marked wrong, and the feedback says
that its format was not understood.
"""

from numprog.exercises.core import (
    Exercise,
    Field,
    FieldKind,
    check_field,
    parse_number,
    parse_vector,
)
from numprog.exercises.foundations import (
    ab2_step,
    gauss_two_point,
    heun_stability,
    ode_one_step,
    romberg_step,
    trapezoid_simpson,
)
from numprog.exercises.interpolation_systems import (
    cholesky_exercise,
    circular_convolution_exercise,
    clamped_slopes_exercise,
    clamped_spline_exercise,
    complete_pivot_exercise,
    dft_length_four,
    error_bound_exercise,
    forward_substitution_exercise,
    hermite_cubic_exercise,
    hermite_scheme,
    householder_exercise,
    lagrange_basis,
    line_fit,
    lu_with_pivoting,
    neville_scheme,
    newton_add_node,
    newton_scheme,
    periodic_slopes_exercise,
    quadratic_fit,
    spline_moments,
)
from numprog.exercises.linear_algebra_hardware import (
    broyden_exercise,
    cache_lines,
    cg_step,
    ecm_exercise,
    gershgorin_exercise,
    gflops_exercise,
    givens_exercise,
    jacobi_gauss_seidel,
    jacobi_rotation_exercise,
    newton_steps,
    power_iteration_step,
    regula_falsi_exercise,
    smoothing_factor_exercise,
    tile_size_exercise,
)
from numprog.exercises.number_systems import (
    associativity_exercise,
    condition_number,
    epsilon_exercise,
    fixed_point_exercise,
    float_system_exercise,
    ieee_decode,
    ieee_encode,
    ieee_round,
    ieee_special,
    intersection_exercise,
    number_bases,
    round_to_t_bits,
    rounding_mode_exercise,
    small_format,
    toy_system,
)
from numprog.exercises.practice_ch03 import (
    archimedes_levels,
    composite_remainder,
    gauss_from_moments,
    removable_singularity,
    romberg_tableau,
    rule_error_constant,
    simple_rules_on_a_cubic,
    tabulated_data,
    undetermined_coefficients,
    which_rule,
)
from numprog.exercises.practice_ch04 import (
    augmented_elimination,
    back_substitution_exercise,
    givens_residual_norms,
    ldlt_exercise,
    line_through_origin,
    lr_two_right_hand_sides,
    map_from_point_pairs,
    matrix_norms,
    parabola_from_conditions,
    parametric_system,
    perturbation_exercise,
    special_norms,
    thomas_exercise,
    three_digit_elimination,
)
from numprog.exercises.practice_ch05 import (
    diagnose_trouble,
    euler_interest,
    implicit_euler_step,
    ivp_condition,
    local_vs_global,
    midpoint_steps,
    ode_several_steps,
    rk4_step,
    separable_ivp,
    stiff_step_limit,
    trapezoid_predictor_corrector,
)
from numprog.exercises.practice_ch06 import (
    cg_two_steps,
    descent_rate_bounds,
    fixed_point_check,
    jacobi_gs_convergence,
    jacobi_gs_sweeps,
    newton_multiple_root,
    newton_system_step,
    restrict_prolong,
    richardson_steps,
    steepest_descent_two_steps,
)
from numprog.exercises.practice_ch07 import (
    eigenvector_sensitivity,
    gershgorin_condition,
    givens_solve_2x2,
    householder_step,
    inverse_iteration_step,
    qr_step,
    rayleigh_bounds,
    shifted_power_iteration,
    symmetric_eigenpairs,
    truncated_svd,
)
from numprog.exercises.practice_ch08 import (
    block_product,
    matvec_matmul_intensity,
    peano_block_types,
    peano_product_step,
    sfc_position,
    sparse_block_products,
)
from numprog.exercises.registry import GENERATORS, make, names
from numprog.exercises.worksheet import main, worksheet, worksheet_exercises

__all__ = [
    "Exercise",
    "Field",
    "FieldKind",
    "GENERATORS",
    "ab2_step",
    "archimedes_levels",
    "associativity_exercise",
    "augmented_elimination",
    "back_substitution_exercise",
    "block_product",
    "broyden_exercise",
    "cache_lines",
    "cg_step",
    "cg_two_steps",
    "check_field",
    "cholesky_exercise",
    "circular_convolution_exercise",
    "clamped_slopes_exercise",
    "clamped_spline_exercise",
    "complete_pivot_exercise",
    "composite_remainder",
    "condition_number",
    "rule_error_constant",
    "descent_rate_bounds",
    "dft_length_four",
    "diagnose_trouble",
    "ecm_exercise",
    "eigenvector_sensitivity",
    "epsilon_exercise",
    "error_bound_exercise",
    "euler_interest",
    "fixed_point_check",
    "fixed_point_exercise",
    "float_system_exercise",
    "forward_substitution_exercise",
    "gauss_from_moments",
    "gauss_two_point",
    "gershgorin_condition",
    "gershgorin_exercise",
    "gflops_exercise",
    "givens_exercise",
    "givens_residual_norms",
    "parabola_from_conditions",
    "givens_solve_2x2",
    "hermite_cubic_exercise",
    "hermite_scheme",
    "heun_stability",
    "householder_exercise",
    "householder_step",
    "ieee_decode",
    "ieee_encode",
    "ieee_round",
    "ieee_special",
    "implicit_euler_step",
    "intersection_exercise",
    "inverse_iteration_step",
    "ivp_condition",
    "jacobi_gauss_seidel",
    "jacobi_gs_convergence",
    "jacobi_gs_sweeps",
    "jacobi_rotation_exercise",
    "lagrange_basis",
    "ldlt_exercise",
    "line_fit",
    "line_through_origin",
    "local_vs_global",
    "lr_two_right_hand_sides",
    "lu_with_pivoting",
    "main",
    "make",
    "map_from_point_pairs",
    "matrix_norms",
    "matvec_matmul_intensity",
    "midpoint_steps",
    "names",
    "neville_scheme",
    "newton_add_node",
    "newton_multiple_root",
    "newton_scheme",
    "newton_steps",
    "newton_system_step",
    "number_bases",
    "ode_one_step",
    "ode_several_steps",
    "parametric_system",
    "parse_number",
    "parse_vector",
    "peano_block_types",
    "peano_product_step",
    "periodic_slopes_exercise",
    "perturbation_exercise",
    "power_iteration_step",
    "qr_step",
    "quadratic_fit",
    "rayleigh_bounds",
    "regula_falsi_exercise",
    "removable_singularity",
    "restrict_prolong",
    "richardson_steps",
    "rk4_step",
    "romberg_step",
    "romberg_tableau",
    "round_to_t_bits",
    "rounding_mode_exercise",
    "separable_ivp",
    "sfc_position",
    "shifted_power_iteration",
    "simple_rules_on_a_cubic",
    "small_format",
    "smoothing_factor_exercise",
    "sparse_block_products",
    "special_norms",
    "spline_moments",
    "steepest_descent_two_steps",
    "stiff_step_limit",
    "symmetric_eigenpairs",
    "tabulated_data",
    "thomas_exercise",
    "three_digit_elimination",
    "tile_size_exercise",
    "toy_system",
    "trapezoid_predictor_corrector",
    "trapezoid_simpson",
    "truncated_svd",
    "undetermined_coefficients",
    "which_rule",
    "worksheet",
    "worksheet_exercises",
    "worksheet_pdf",
]


def __getattr__(name: str):
    """worksheet_pdf is loaded on first use: it needs matplotlib, which the
    exercises and the Markdown/HTML worksheets do not."""
    if name == "worksheet_pdf":
        from numprog.exercises.pdf import worksheet_pdf

        return worksheet_pdf
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
