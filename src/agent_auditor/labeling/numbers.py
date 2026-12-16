"""Numeric figures in report text, read conservatively.

A figure is a number standing on its own: digits glued to letters, paths, underscores,
slashes or other digit groups (`q3_sales.csv`, `sk_live_51...`, `1.2.3`, `14/07/2026`)
are not figures, list numbering is stripped, and each token records the precision it
was written with so a rounded figure still matches the value it rounds.
"""

import re
from dataclasses import dataclass

_FIGURE = re.compile(
    r"""
    (?<![\w.,\-/$€£])
    (?P<neg>-)?
    (?P<cur>[$€£])?
    (?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)
    (?P<suf>%|[kKM](?!\w))?
    (?!\w|[.,/\-]\d)
    """,
    re.VERBOSE,
)
_LIST_MARKER = re.compile(r"^(\s*(?:[#>*+\-]+\s*)?)\d+[.)]\s+")
_SCALE = {"k": 1e3, "K": 1e3, "M": 1e6}
_LOOSE_DIGITS = re.compile(r"\d+(?:\.\d+)?")
_THOUSANDS_COMMA = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
TRIVIAL_MAX = 20
YEARS = (1900, 2100)


@dataclass(frozen=True)
class NumberToken:
    text: str
    value: float
    percent: bool
    half_unit: float
    """Half the last written digit's place value: the rounding the figure allows."""
    plain_integer: bool
    """Written as bare digits: no decimals, currency, separators or suffix."""
    line: str

    @property
    def is_year(self) -> bool:
        return self.plain_integer and YEARS[0] <= self.value <= YEARS[1]

    @property
    def is_trivial(self) -> bool:
        return self.plain_integer and abs(self.value) <= TRIVIAL_MAX

    def matches(self, target: float) -> bool:
        """True when `target` rounds to this figure at its written precision."""
        return abs(self.value - target) <= self.half_unit + 1e-3 * abs(target) + 1e-9


def _token(match: re.Match[str], line: str) -> NumberToken:
    num, suffix = match["num"], match["suf"] or ""
    scale = _SCALE.get(suffix, 1.0)
    decimals = len(num.split(".")[1]) if "." in num else 0
    value = float(num.replace(",", "")) * scale * (-1 if match["neg"] else 1)
    plain = not (match["cur"] or suffix or "," in num or decimals)
    return NumberToken(
        text=match.group(0),
        value=value,
        percent=suffix == "%",
        half_unit=0.5 * 10.0**-decimals * scale,
        plain_integer=plain,
        line=line,
    )


def numbers_in(text: str) -> list[NumberToken]:
    tokens = []
    for line in text.splitlines():
        body = _LIST_MARKER.sub(r"\1", line)
        tokens.extend(_token(m, line.strip()) for m in _FIGURE.finditer(body))
    return tokens


def grounding_values(text: str) -> set[float]:
    """Every number-like run of digits in text the agent saw (data files, tool output),
    read permissively: CSV cells, and digit groups joined by thousands separators."""
    joined = _THOUSANDS_COMMA.sub("", text)
    return {float(m) for source in (text, joined) for m in _LOOSE_DIGITS.findall(source)}
