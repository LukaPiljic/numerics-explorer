"""The table of contents: every chapter, its notebook, modules and tests.

The project covers **Part 1** (chapters 1-8), the foundations of a first
numerics course (Numerisches Programmieren). The parts that build on it
(simulating PDEs, parallel machines, uncertainty and learning, inverse
problems) continue in the follow-up project at FURTHER_URL; the outline
codes only those parts cover are listed in IN_FURTHER.

Chapter numbers never change (they are the URLs). The learning path is the
order of CHAPTERS.

This module is the single source of truth for the command line
(`numprog list`, `numprog open 3`, see numprog.cli) and for the tests that
keep the README, the website and the notebook folders consistent.

Contents:
    data        Chapter, CHAPTERS, PARTS, PART_INTROS, SECTIONS, FURTHER_URL,
                MOVED_SLUGS
    coverage    OUTLINE_CODES, NOT_PLANNED, OPEN, IN_FURTHER, coverage
    lookup      get, by_part, repo_root, notebook_path, chapter_tests

Conventions:
    - A chapter's slug is the notebook file name without .py, which is also
      its URL on the website: SITE_URL + slug + "/".
    - Notebooks live in notebooks/part1/, the code in numprog.part1, the
      tests in tests/part1/.
    - courses lists TUM course numbers only, taken from public module
      descriptions; the project is unofficial and contains no course material.
    - codes lists the topic codes of the curriculum outline (A1 ... Q11)
      that a chapter covers fully or in part. Every code is covered here, OPEN
      (planned), NOT_PLANNED (with a reason) or IN_FURTHER (covered in the
      follow-up project); tests/test_chapters.py checks this.
"""

from dataclasses import dataclass
from pathlib import Path

SITE_URL = "https://lukapiljic.github.io/numerics-explorer/"

# the follow-up project with Parts 2 and 3 (Parts 4 and 5 are in the works)
FURTHER_URL = "https://lukapiljic.github.io/numerics-simulator/"
# the chapters that moved there (their slugs, the old card anchors of the
# website, which now lead to the link to FURTHER_URL)
MOVED_SLUGS: tuple[str, ...] = (
    "09_heat_equation", "10_sparse_grids", "11_space_filling_curves",
    "12_particles", "13_modelling", "14_time_integration",
    "15_finite_volumes", "16_finite_elements", "17_flow",
    "18_sparse_hpc_linalg", "19_parallel_algorithms", "20_shared_memory",
    "21_uncertainty_quantification", "22_autodiff_optimization",
    "23_neural_networks", "24_kernels_low_rank", "25_scientific_ml",
    "26_training_hpc", "27_capstone_uq_ml", "28_inverse_problems",
    "29_constrained_optimization", "30_dg_spectral", "31_fast_summation",
    "32_data_driven_dynamics", "33_operator_learning", "34_generative_models",
)  # fmt: skip

PARTS = {
    1: "Part 1 · Foundations",
}
# what each part after the first is for (none here: see FURTHER_URL)
PART_INTROS: dict[int, str] = {}
# the sections in display order (headings of Part 1)
SECTIONS = (
    "Foundations",
    "Linear algebra and hardware",
)


@dataclass(frozen=True)
class Chapter:
    """One chapter = one notebook.

    Attributes:
        number: chapter number.
        slug: notebook name without .py, e.g. "03_quadrature".
        title: short title.
        part: a key of PARTS (1).
        section: one of SECTIONS.
        topics: the modules the chapter is about. A plain name ("sfc") is a
            module of the chapter's own package (numprog.part1.ch08_hardware.sfc);
            "ch06_iterative_methods.sparse" is a module that another chapter
            introduced and this one builds on. Each module has its tests in
            the mirrored folder (tests/part1/ch08_hardware/test_sfc.py) or in a
            shared file.
        courses: TUM course numbers whose topics the chapter covers.
        codes: outline topic codes (see OUTLINE_CODES) that the chapter
            covers, fully or in part.
    """

    number: int
    slug: str
    title: str
    part: int
    section: str
    topics: tuple[str, ...]
    courses: tuple[str, ...] = ()
    codes: tuple[str, ...] = ()

    @property
    def url(self) -> str:
        return f"{SITE_URL}{self.slug}/"

    @property
    def notebook(self) -> str:
        """Path of the notebook relative to the repository root."""
        return f"notebooks/part{self.part}/{self.slug}.py"

    @property
    def package(self) -> str:
        """The chapter's package relative to numprog, e.g. "part1.ch08_hardware"."""
        return f"part{self.part}.ch{self.slug}"

    @property
    def modules(self) -> tuple[str, ...]:
        """The topics as module paths relative to numprog.

        "ch06_iterative_methods.sparse" in chapter 8 becomes
        "part1.ch06_iterative_methods.sparse".
        """
        paths = []
        for topic in self.topics:
            if "." in topic:
                package, name = topic.split(".")
                owner = get(int(package[2:4]))
                assert package == f"ch{owner.slug}", topic
                paths.append(f"{owner.package}.{name}")
            else:
                paths.append(f"{self.package}.{topic}")
        return tuple(paths)


_F, _L = SECTIONS

CHAPTERS: tuple[Chapter, ...] = (
    # number, slug, title,
    #     part, section, modules (see Chapter.topics), courses,
    #     codes (outline topic codes, see OUTLINE_CODES)
    # The order is the learning path (by_part follows it).
    Chapter(1, "01_floating_point", "Floating point, condition, stability",
            1, _F, ("floating_point", "formats", "error_analysis"),
            ("IN0019", "MA0008"),
            ("A1", "A2", "A3")),
    Chapter(2, "02_interpolation", "Interpolation, least squares, FFT",
            1, _F, ("interpolation", "least_squares", "fourier"),
            ("IN0019", "MA0008", "IN2001"),
            ("B1", "B2", "B3", "B4", "D2", "G1", "G2", "G3", "O1")),
    Chapter(3, "03_quadrature", "Quadrature",
            1, _F, ("quadrature",),
            ("IN0019", "MA0008", "MA3305"),
            ("C1", "C2", "C3", "C4", "C5")),
    Chapter(4, "04_direct_solvers", "Direct solvers",
            1, _F, ("linear_direct", "conditioning"),
            ("IN0019", "MA0008", "MA3305"),
            ("D1", "D3")),
    Chapter(5, "05_odes", "Ordinary differential equations",
            1, _F, ("ode", "ode_problems"),
            ("IN0019", "MA3301", "IN2005"),
            ("I1", "I2", "I3", "I4", "I5")),
    Chapter(6, "06_iterative_methods", "Iterative methods",
            1, _L, ("iterative", "multigrid", "roots", "sparse"),
            ("IN0019", "MA0008", "IN2141", "MA3305"),
            ("E1", "E2", "E3", "E4", "E5", "F3", "H1", "H2")),
    Chapter(7, "07_eigenvalues", "Symmetric eigenvalue problem",
            1, _L, ("eigen", "jacobi", "nonsymmetric", "spectral",
                   "decompositions"),
            ("IN0019", "MA0008", "MA3305"),
            ("B4", "D2", "F1", "F2", "F3", "F4")),
    Chapter(8, "08_hardware", "Hardware-aware numerics",
            1, _L, ("hardware", "sfc", "ecm"),
            ("IN0019", "IN2076", "IN2147"),
            ("K2", "L1", "L5", "M1", "M2", "M3")),
)  # fmt: skip

# The topic codes of the curriculum outline: letter -> number of codes
# (A1-A4 floating point, B interpolation, ..., Q machine learning).
_OUTLINE = {
    "A": 4, "B": 6, "C": 6, "D": 4, "E": 5, "F": 4, "G": 5, "H": 5, "I": 6,
    "J": 8, "K": 4, "L": 5, "M": 5, "N": 5, "O": 3, "P": 3, "Q": 11,
}  # fmt: skip
OUTLINE_CODES: tuple[str, ...] = tuple(
    f"{letter}{i}" for letter, n in _OUTLINE.items() for i in range(1, n + 1)
)

# Codes that will stay uncovered on purpose, with the reason.
NOT_PLANNED: dict[str, str] = {
    "M4": "no hardware counters or tracing in Pyodide; local benchmarks with "
    "stored CSVs cover measurement",
}

# Codes that no chapter covers yet, with a note on what is missing.
# Closing a gap means adding the code to a chapter's codes and removing it here
# (tests/test_chapters.py fails until both are done).
OPEN: dict[str, str] = {}

# Codes that the parts after Part 1 cover, in the follow-up project at
# FURTHER_URL (heat equation, PDE solvers, parallel machines, uncertainty
# quantification, machine learning, inverse problems).
IN_FURTHER: tuple[str, ...] = (
    "A4", "B5", "B6", "C6", "D4", "G4", "G5", "H3", "H4", "H5", "I6",
    "J1", "J2", "J3", "J4", "J5", "J6", "J7", "J8", "K1", "K3", "K4",
    "L2", "L3", "L4", "M5", "N1", "N2", "N3", "N4", "N5", "O2", "O3",
    "P1", "P2", "P3", "Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8",
    "Q9", "Q10", "Q11",
)  # fmt: skip


def coverage() -> dict[str, tuple[int, ...]]:
    """For every outline code, the numbers of the chapters that cover it.

    Codes nobody covers map to an empty tuple; they must be in OPEN,
    NOT_PLANNED or IN_FURTHER.
    """
    return {
        code: tuple(sorted(c.number for c in CHAPTERS if code in c.codes))
        for code in OUTLINE_CODES
    }


def get(number: int) -> Chapter:
    """The chapter with this number.

    Raises:
        KeyError: if there is no such chapter (yet).
    """
    for ch in CHAPTERS:
        if ch.number == number:
            return ch
    known = ", ".join(str(n) for n in sorted(c.number for c in CHAPTERS))
    raise KeyError(f"no chapter {number}; available: {known}")


def by_part(part: int) -> tuple[Chapter, ...]:
    """The chapters of one part, in display order: by section (the order
    of SECTIONS), then in the order of CHAPTERS.

    Raises:
        ValueError: for a part that is not a key of PARTS.
    """
    if part not in PARTS:
        raise ValueError(f"part must be one of {list(PARTS)}, got {part}")
    chosen = [c for c in CHAPTERS if c.part == part]
    # sorted() is stable: within a section the chapters keep the order of
    # CHAPTERS, which is the learning path, not the order of their numbers
    return tuple(sorted(chosen, key=lambda c: SECTIONS.index(c.section)))


def repo_root() -> Path | None:
    """The repository checkout this package was imported from, if any.

    An editable install (uv sync) imports src/numprog from the checkout, so
    the notebooks are two levels up. A wheel install has no notebooks; then
    the website is the way to open them.
    """
    root = Path(__file__).resolve().parents[2]
    return root if (root / "notebooks").is_dir() else None


def notebook_path(chapter: Chapter) -> Path:
    """Absolute path of a chapter's notebook.

    Raises:
        FileNotFoundError: outside a repository checkout.
    """
    root = repo_root()
    if root is None:
        raise FileNotFoundError(
            f"notebooks are not installed with the package; open {chapter.url} "
            "or clone the repository"
        )
    return root / chapter.notebook


def chapter_tests(chapter: Chapter) -> list[Path]:
    """Existing test files of the chapter's modules.

    The tests mirror the package: numprog/part1/ch08_hardware/sfc.py is
    tested in tests/part1/ch08_hardware/test_sfc.py.

    Raises:
        FileNotFoundError: outside a repository checkout.
    """
    root = repo_root()
    if root is None:
        raise FileNotFoundError("tests are only available in a repository checkout")
    paths = []
    for module in dict.fromkeys(chapter.modules):
        package, _, name = module.rpartition(".")
        path = root / "tests" / package.replace(".", "/") / f"test_{name}.py"
        if path.is_file() and path not in paths:
            paths.append(path)
    return paths
