"""Exercise data types, answer parsing and checking, and shared formatting.

Contents:
    data types      Field, Exercise, FieldKind
    checking        parse_number, parse_vector, check_field
                    (Field.diagnose matches typical mistakes and returns their
                    hint, or FORMAT_HINTS for a response it cannot read)
    formatting      small internal helpers the generator modules share
                    (_frac, _show, _vec, _mat; and _pr, _tup, _tex_mat,
                    _tex_vec, _coef, _pick for exact Fractions and seeded
                    choices)
"""

import dataclasses
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Literal

import numpy as np

FieldKind = Literal[
    "number", "complex", "vector", "bits", "hex", "permutation", "choice"
]
_ALIASES = {
    "inf": "infinity",
    "∞": "infinity",
    "y": "yes",
    "n": "no",
    "trapezoidal": "trapezoid",
    "gauss legendre": "gauss",
}
MAX_DENOMINATOR = 10_000
# what Field.diagnose says when a response cannot be read at all
FORMAT_HINTS: dict[str, str] = {
    "number": "Format not understood: type a number as 3/4, -0.75 or 1.5e-3 "
    "(no mixed numbers: 3/2, not 1 1/2).",
    "complex": "Format not understood: type a complex number as 2 - 3i, -1/2 + i or 4.",
    "vector": "Format not understood: type the entries as 1, -1/2, 0.25 "
    "(separated by commas, semicolons or spaces).",
    "bits": "Format not understood: type binary digits, e.g. 0100 0001, 0b1101 "
    "or 0.0(011).",
    "hex": "Format not understood: type hex digits, e.g. 0x41A40000 or 41a4 0000.",
    "permutation": "Format not understood: type the row numbers as 3 1 2 or (3, 1, 2).",
}
# what Field.diagnose says to a value typed exactly that is only close: a
# rounded value ('1741' for 8704/5) or a decimal in a box that wants the
# exact fraction
ROUNDED_HINT = (
    "Close, but rounded: type the exact value (a fraction p/q) or a decimal "
    "with enough digits."
)
EXACT_HINT = (
    "Close, but rounded: type the exact fraction p/q, a rounded decimal is not "
    "accepted in this box."
)


@dataclass(frozen=True)
class Field:
    """One answer box.

    Attributes:
        name: key in the responses mapping.
        label: what the box asks for (Markdown, short).
        answer: the correct answer: a Fraction (number), a complex number,
            a tuple of Fractions (vector), a bit string, a hex string, a
            tuple of row indices (permutation) or one of `options` (choice).
        kind: how a response is parsed and compared.
        mistakes: typical wrong answers with a hint each, as
            (wrong answer, hint) pairs. A wrong response that matches one
            of them gets its hint (diagnose). Wrong answers that happen to
            equal the right one exactly for these numbers are dropped; a
            near miss is kept (typed as p/q it is never accepted).
        options: the allowed words of a choice field.
        exact: a number box that takes only the exact value (as an integer,
            p/q or a terminating decimal), no rounded decimal within the
            tolerance: for answers that the
            question asks as fractions, such as a Newton iterate that a
            calculator's square root would match to five digits.
    """

    name: str
    label: str
    answer: object
    kind: FieldKind = "number"
    mistakes: tuple[tuple[object, str], ...] = ()
    options: tuple[str, ...] = ()
    exact: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "answer", self._exact(self.answer))
        kept = []
        for value, hint in self.mistakes:
            value = self._exact(value)
            typed = self._typed(value)
            if check_field(self._with(self.answer), typed):
                continue  # equals the right answer for these numbers
            if any(check_field(self._with(v), typed) for v, _ in kept):
                continue  # two mistakes with the same value: the first hint wins
            kept.append((value, hint))
        object.__setattr__(self, "mistakes", tuple(kept))

    def _exact(self, value: object) -> object:
        """Numbers and vectors as exact Fractions, everything else unchanged."""
        if self.kind == "number" and not isinstance(value, Fraction):
            return _frac(value)
        if self.kind == "vector":
            return tuple(v if isinstance(v, Fraction) else _frac(v) for v in value)
        return value

    def _with(self, answer: object) -> "Field":
        # a mistake matches typed as a rounded decimal even in an exact box
        return dataclasses.replace(self, answer=answer, mistakes=(), exact=False)

    def _typed(self, answer: object) -> str:
        """How a student would type `answer` into this box."""
        if self.kind in ("number", "complex"):
            return _show(answer)
        if self.kind == "vector":
            # commas, not spaces: '3 30/7' would read as a mixed number
            return ", ".join(_show(v) for v in answer)
        if self.kind == "permutation":
            return " ".join(str(i) for i in answer)
        return str(answer)

    @property
    def display(self) -> str:
        """The answer as it appears in the solution."""
        return self._typed(self.answer)

    def diagnose(self, response: str) -> str | None:
        """The hint of the typical mistake a wrong response matches, if any.

        A response the box cannot read at all (say '1 1/2' or '3,1,2)x')
        gets the format hint of its kind (FORMAT_HINTS) instead, and a
        word that names none of the options of a choice box gets the list
        of options. A value that would pass as a decimal but was typed
        exactly ('1741' for 8704/5) gets ROUNDED_HINT, and a rounded decimal
        in an exact box that would pass in a normal box EXACT_HINT.
        """
        if check_field(self, response) is not False:
            return None
        for value, hint in self.mistakes:
            if check_field(self._with(value), response):
                return hint
        if not _parses(self, response):
            if self.kind == "choice":
                return "Type one of: " + ", ".join(self.options) + "."
            return FORMAT_HINTS.get(self.kind)
        if self.exact and self.kind == "number":
            x, decimal = _parse_real(response)
            if decimal and _close(x, self.answer):
                return EXACT_HINT  # right in a normal box, but rounded
            return None
        if _rounded(self, response):
            return ROUNDED_HINT
        return None


@dataclass(frozen=True)
class Exercise:
    """A generated exercise: question, answer fields and worked solution."""

    kind: str
    title: str
    question: str
    fields: tuple[Field, ...]
    steps: tuple[str, ...]
    seed: int = 0
    data: dict = field(default_factory=dict, compare=False, repr=False)

    def check(self, responses: Mapping[str, str]) -> dict[str, bool | None]:
        """Per field: True (right), False (wrong) or None (left empty)."""
        return {f.name: check_field(f, responses.get(f.name, "")) for f in self.fields}

    def hints(self, responses: Mapping[str, str]) -> dict[str, str]:
        """Hints for the wrong answers: the typical mistake they match, or
        that their format was not understood."""
        out = {}
        for f in self.fields:
            hint = f.diagnose(responses.get(f.name, ""))
            if hint:
                out[f.name] = hint
        return out

    def feedback_markdown(self, responses: Mapping[str, str]) -> str:
        """A short Markdown summary of what is right so far."""
        result = self.check(responses)
        hints = self.hints(responses)
        done = [r for r in result.values() if r is not None]
        if not done:
            return "*Type your answers into the boxes; they are checked as you type.*"
        lines = []
        for f in self.fields:
            mark = {True: "✅", False: "❌", None: "⬜"}[result[f.name]]
            hint = f" — 💡 {hints[f.name]}" if f.name in hints else ""
            lines.append(f"- {mark} {f.label}{hint}")
        right = sum(1 for r in done if r)
        head = (
            "**All correct.** Try new numbers."
            if right == len(self.fields)
            else f"**{right} of {len(self.fields)} correct.**"
        )
        return head + "\n\n" + "\n".join(lines)

    def solution_markdown(self) -> str:
        """The worked solution, one numbered step per paragraph, then answers."""
        body = "\n\n".join(f"{i}. {s}" for i, s in enumerate(self.steps, start=1))
        answers = "\n".join(f"- {f.label}: **{f.display}**" for f in self.fields)
        return f"{body}\n\n**Answers**\n\n{answers}"


def _frac(x: float) -> Fraction:
    """A float that is an exact small fraction (answers from the library)."""
    return Fraction(float(x)).limit_denominator(MAX_DENOMINATOR)


def _show(x: object) -> str:
    """Fractions as 'p/q', complex numbers as 'a + bi'."""
    if isinstance(x, complex):
        re_, im = _frac(x.real), _frac(x.imag)
        if im == 0:
            return _show(re_)
        sign = "-" if im < 0 else "+"
        return f"{_show(re_)} {sign} {_show(abs(im))}i"
    f = Fraction(x) if not isinstance(x, Fraction) else x
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


# a real number: integer, decimal (point or comma) or p/q, each part with an
# optional exponent; the groups catch the exponents to bound them
_REAL = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_NUMBER = re.compile(rf"^({_REAL})(?:/({_REAL}))?$")
_EXPONENT = re.compile(r"[eE]([+-]?\d+)")
# U+2212 minus, en dash, figure dash, hyphen, non-breaking hyphen, small and
# fullwidth hyphen-minus: all read as '-'
_MINUS = str.maketrans(dict.fromkeys("\u2212\u2013\u2012\u2010\u2011\ufe63\uff0d", "-"))
_MAX_EXPONENT = 400  # beyond any float; '1e20000000' would take seconds
_MAX_LENGTH = 200  # characters of one number; Fraction is quadratic in it


def _normalise(text: str) -> str:
    """Unicode minus signs and dashes as '-', outer whitespace removed."""
    return text.translate(_MINUS).strip()


def _parse_real(text: str) -> tuple[Fraction, bool] | None:
    """The exact value of a real number and whether it was typed as a decimal.

    Decimal means a decimal point or comma or an exponent: '0.75', '1,5',
    '1e-3', but not '3/4' or '12'. Only decimals get the relative tolerance.
    """
    s = _normalise(text).replace(",", ".")
    # a space between two digits: '1 1/2' (a mixed number) or '1 000' would
    # silently become 11/2 or 1000; refuse both instead of guessing
    if re.search(r"\d\s+\d", s):
        return None
    s = re.sub(r"\s+", "", s)
    if not s or len(s) > _MAX_LENGTH:
        return None
    m = _NUMBER.match(s)
    if not m:
        return None
    if any(abs(int(e)) > _MAX_EXPONENT for e in _EXPONENT.findall(s)):
        return None
    num, den = m.group(1), m.group(2)
    try:
        value = Fraction(num) if den is None else Fraction(num) / Fraction(den)
    except (ValueError, ZeroDivisionError):
        return None
    return value, bool(re.search(r"[.eE]", s))


def parse_number(text: str) -> Fraction | float | None:
    """'3/4' and '0.75' as exact Fractions, '1e-3' as a Fraction too.

    Returns None for text that is not a real number. A unicode minus, an en
    dash and a decimal comma are accepted. A space between two digits is
    not: '1 1/2' is refused rather than read as 11/2 or guessed as 3/2
    (in a vector box the same text means the two entries 1 and 1/2), and
    exponents beyond ±400 are refused too.
    """
    parsed = _parse_real(text)
    return None if parsed is None else parsed[0]


def _strip_brackets(text: str) -> str:
    return _normalise(text).strip("()[]{} ")


def _parse_entries(text: str) -> list[tuple[Fraction, bool]] | None:
    s = _strip_brackets(text)
    if not s:
        return None
    entries = [_parse_real(t) for t in re.split(r"[\s,;]+", s) if t]
    if not entries or any(x is None for x in entries):
        return None
    return entries


def parse_vector(text: str) -> list[Fraction | float] | None:
    """'1, 0, -1', '1 0 -1', '[1/2; 3/4]' as a list of exact numbers.

    Entries are separated by commas, semicolons or spaces (so a decimal
    comma is not accepted here, unlike in parse_number); brackets are
    ignored. Returns None if an entry is not a number or there is none.
    """
    entries = _parse_entries(text)
    return None if entries is None else [x for x, _ in entries]


_TERM = re.compile(r"(?<![eE/])(?=[+-])")  # before a sign that starts a term


def _parse_complex(text: str) -> tuple[tuple[Fraction, bool], ...] | None:
    """'2 - 3i', '-3i + 2', '(2-3j)', '1e-3 + i', 'i' as exact (real, imag),
    each with its decimal flag."""
    s = _normalise(text)
    if re.search(r"\d\s+\d", s):  # '1 1/2 + i': see parse_number
        return None
    s = re.sub(r"\s+", "", s).replace("j", "i")
    while s.startswith("(") and s.endswith(")"):
        s = s[1:-1]
    if not s or len(s) > 2 * _MAX_LENGTH:
        return None
    real: tuple[Fraction, bool] | None = None
    imag: tuple[Fraction, bool] | None = None
    for term in _TERM.split(s):
        if not term:
            continue
        if term.endswith("i"):
            coef = term[:-1].removesuffix("*")
            if imag is not None:
                return None
            if coef in ("", "+", "-"):
                imag = (Fraction(-1 if coef == "-" else 1), False)
            else:
                imag = _parse_real(coef)
                if imag is None:
                    return None
        else:
            if real is not None:
                return None
            real = _parse_real(term)
            if real is None:
                return None
    if real is None and imag is None:
        return None
    zero = (Fraction(0), False)
    return (real or zero, imag or zero)


def _rounded(f: Field, response: str) -> bool:
    """Whether a wrong number or vector response would pass if every entry
    were read as a decimal (with the relative tolerance)."""
    if f.kind == "number":
        xs, answers = [_parse_real(response)], [f.answer]
    elif f.kind == "vector":
        xs, answers = _parse_entries(response) or [], list(f.answer)
    else:
        return False
    return (
        len(xs) == len(answers) > 0
        and None not in xs
        and all(_close(x, a) for (x, _), a in zip(xs, answers, strict=True))
    )


def _near(x: object, answer: object) -> bool:
    """A wrong value (number or vector) that, typed as a decimal with 4
    significant digits, could pass the relative 1e-3 tolerance of the
    answer check: every entry within a relative 2e-3 of the answer's, and
    not all equal. Generators redraw an instance where a listed mistake is
    near the answer, or the mistake would be accepted as right."""
    if isinstance(answer, tuple):
        pairs = list(zip(x, answer, strict=True))
    else:
        pairs = [(x, answer)]
    pairs = [(Fraction(v), Fraction(a)) for v, a in pairs]
    return any(v != a for v, a in pairs) and all(
        abs(v - a) <= Fraction(2, 1000) * abs(a) for v, a in pairs
    )


def _close(x: Fraction, answer: Fraction, decimal: bool = True) -> bool:
    """x equals answer exactly, or is a decimal within a relative 1e-3.

    Exact input (an integer or p/q) must equal the answer exactly: with the
    tolerance, 1/500 would pass for 2/999 and a typical mistake would be
    marked right. An integer answer needs the exact integer, typed in any
    form (1024, 1.024e3): 1023.5 is not 1024. A number too large for a
    float is simply wrong.
    """
    x, answer = Fraction(x), Fraction(answer)
    if x == answer:
        return True
    if not decimal or answer.denominator == 1:
        return False
    return abs(x - answer) <= Fraction(1, 1000) * max(abs(answer), Fraction(1, 1000))


def _exact_complex(z: object) -> tuple[Fraction, Fraction]:
    """A complex answer as exact (real, imag); removes floating-point noise."""
    z = complex(z)
    return _frac(z.real), _frac(z.imag)


def _parses(f: Field, response: str) -> bool:
    """Whether the response is in a format the field's kind understands."""
    if f.kind == "number":
        return _parse_real(response) is not None
    if f.kind == "complex":
        return _parse_complex(response) is not None
    if f.kind == "vector":
        return _parse_entries(response) is not None
    if f.kind == "permutation":
        return _parse_permutation(response) is not None
    if f.kind == "hex":
        return re.fullmatch(r"[0-9a-f]+", _hex(response)) is not None
    if f.kind == "bits":
        # binary fractions may carry a point and a period: 0.0(011)
        return re.fullmatch(r"[01.()]+", _bits(response)) is not None
    # choice: one of the options (in any form _choice_word accepts); without
    # a list of options any word is well formed
    return not f.options or _choice_word(response) in map(_choice_word, f.options)


def _parse_permutation(text: str) -> tuple[int, ...] | None:
    s = _strip_brackets(text)
    try:
        return tuple(int(t) for t in re.split(r"[\s,;]+", s) if t) or None
    except ValueError:
        return None


def _hex(text: str) -> str:
    return re.sub(r"[\s_]", "", text).lower().removeprefix("0x")


def _bits(text: str) -> str:
    """Binary digits without spaces, '|' and '_' separators, a '0b' prefix
    or a base subscript: '0b1101', '1101_2' and '1101₂' all give '1101'.

    The subscript goes before the '_' separators, or '1101_2' would end
    in a stray digit 2.
    """
    s = re.sub(r"[\s|]", "", text)
    s = s[2:] if s[:2] in ("0b", "0B") else s
    for suffix in ("_{2}", "_2", "₂"):
        s = s.removesuffix(suffix)
    return s.replace("_", "")


def check_field(f: Field, response: str) -> bool | None:
    """Compare one response with the field's answer (None if empty)."""
    if not response or not response.strip():
        return None
    if f.kind == "number":
        parsed = _parse_real(response)
        return parsed is not None and _close(
            parsed[0], f.answer, parsed[1] and not f.exact
        )
    if f.kind == "complex":
        z = _parse_complex(response)
        if z is None:
            return False
        a = _exact_complex(f.answer)
        return all(_close(x, ref, dec) for (x, dec), ref in zip(z, a, strict=True))
    if f.kind == "vector":
        xs = _parse_entries(response)
        return (
            xs is not None
            and len(xs) == len(f.answer)
            and all(_close(x, a, dec) for (x, dec), a in zip(xs, f.answer, strict=True))
        )
    if f.kind == "bits":
        return _bits(response) == f.answer
    if f.kind == "hex":
        return _hex(response) == _hex(str(f.answer))
    if f.kind == "permutation":
        return _parse_permutation(response) == tuple(f.answer)
    if f.kind == "choice":
        return _choice_word(response) == _choice_word(str(f.answer))
    raise ValueError(f"unknown field kind {f.kind!r}")


def _choice_word(text: str) -> str:
    """A choice response in a normal form: case, dashes, spaces, a trailing
    "'s" or " rule" / " sum" / " method" do not matter, so "Simpson's rule",
    " SIMPSON " and "simpson" are one word, "Gauss–Seidel", "gauss-seidel"
    and "Gauss Seidel" are one too, and "Gauss–Legendre" and
    "gauss legendre" both become the alias "gauss" (which "Gauss–Seidel"
    does not).
    """
    word = " ".join(_normalise(text).lower().replace("\u2019", "'").split())
    # a hyphen between two words is a space: 'gauss-seidel', 'gauss seidel'
    word = re.sub(r"(?<=[a-z]) ?- ?(?=[a-z])", " ", word)
    word = re.sub(r" (?:rule|sum|method)$", "", word)
    word = word.removesuffix("'s")
    return _ALIASES.get(word, word)


def _vec(v) -> str:
    return "(" + ", ".join(_show(_frac(x)) for x in v) + ")"


def _mat(M) -> str:
    rows = [" & ".join(_show(_frac(x)) for x in row) for row in np.asarray(M)]
    return r"$\begin{pmatrix}" + r" \\ ".join(rows) + r"\end{pmatrix}$"


def _shift(var: str, x: object, minus: str = "−") -> str:
    """The factor (var − x) with the sign folded in: (x − 1), (x + 1) or x."""
    text = _show(x)
    if text == "0":
        return var
    return f"({var} + {text[1:]})" if text[0] == "-" else f"({var} {minus} {text})"


def _pr(x: object) -> str:
    """_show with parentheses around fractions and negative numbers."""
    text = _show(x)
    return f"({text})" if "/" in text or text.startswith("-") else text


def _tup(v) -> str:
    """A vector as '(a, b, c)' with exact entries."""
    return "(" + ", ".join(_show(x) for x in v) + ")"


def _tex_mat(rows) -> str:
    """A small matrix of Fractions in LaTeX (without the dollars)."""
    body = r" \\ ".join(" & ".join(_show(x) for x in row) for row in rows)
    return r"\begin{pmatrix}" + body + r"\end{pmatrix}"


def _tex_vec(v) -> str:
    return _tex_mat([[x] for x in v])


def _coef(x: Fraction) -> str:
    """A coefficient in front of a symbol: '' for 1, '-' for -1."""
    if x in (1, -1):
        return "" if x == 1 else "-"
    return _show(x) + r"\,"


def _pick(rng: np.random.Generator, options):
    return options[int(rng.integers(0, len(options)))]
