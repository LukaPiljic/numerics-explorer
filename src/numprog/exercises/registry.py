"""All exercise generators, by chapter: GENERATORS, names and make."""

from collections.abc import Callable

from numprog.exercises import (
    foundations,
    interpolation_systems,
    linear_algebra_hardware,
    number_systems,
    practice_ch03,
    practice_ch04,
    practice_ch05,
    practice_ch06,
    practice_ch07,
    practice_ch08,
)
from numprog.exercises.core import Exercise

_SECTIONS = (
    number_systems,
    foundations,
    interpolation_systems,
    linear_algebra_hardware,
    practice_ch03,
    practice_ch04,
    practice_ch05,
    practice_ch06,
    practice_ch07,
    practice_ch08,
)


def _merged() -> dict[int, dict[str, Callable[[int], Exercise]]]:
    # several sections may add exercises to one chapter: merge, keep order
    out: dict[int, dict[str, Callable[[int], Exercise]]] = {}
    for section in _SECTIONS:
        for chapter, generators in section.GENERATORS.items():
            out.setdefault(chapter, {}).update(generators)
    return dict(sorted(out.items()))


# chapter -> {exercise name: generator}, chapters in ascending order
GENERATORS: dict[int, dict[str, Callable[[int], Exercise]]] = _merged()


def names(chapter: int) -> list[str]:
    """Exercise names of a chapter, in display order."""
    return list(GENERATORS[chapter])


def make(name: str, seed: int = 0) -> Exercise:
    """Generate the exercise called `name` (from any chapter) with a seed."""
    for chapter in GENERATORS.values():
        if name in chapter:
            return chapter[name](int(seed))
    raise KeyError(f"no exercise {name!r}")
