"""Grader v2: the v1 matcher plus notational variants that v1 wrongly rejects.

v1 (`verifiers.math_answers_match`) is unchanged, so old scores stay reproducible. v2 accepts everything v1 accepts,
and also: degree signs, one-sided units and percent signs, `x=5` for `5`, `4210_5` for `4210_{5}`, `11,\\!111` digit
grouping, matrices compared cell by cell, and
unbracketed solution lists in any order. It stays strict on meaning: open vs closed intervals, differing units,
differing number bases and differing variables are still wrong.
"""

from __future__ import annotations

import re
from typing import Sequence

from .verifiers import _split_top_level_commas, extract_boxed, math_answers_match

_MATRIX = re.compile(r"\\begin\{([pbvBV]?matrix)\}(.*)\\end\{\1\}", re.S)
_UNIT = re.compile(r"^(?P<num>.*[\d}])(?:\s|\\[ ,;!]|~)*\\(?:text|mathrm|mbox|textrm)\{(?P<unit>[^{}]*)\}"
                   r"(?:\^\{?(?P<pow>\d)\}?)?$", re.S)
_VAR = re.compile(r"^[a-zA-Z]\s*=\s*(?P<rhs>[^=]+)$", re.S)


def _tidy(s: str) -> str:
    s = s.strip().strip("$").strip().rstrip(".")
    s = re.sub(r"\^\s*(?:\{\s*\\circ\s*\}|\\circ)|\\degree\b|°", "", s)
    s = re.sub(r"(?<=\d),\s*\\!\s*(?=\d{3}(?!\d))", "", s)  # a plain "1, 123" stays a list
    return re.sub(r"_\{(\w+)\}", r"_\1", s).strip()


def _split_unit(s: str) -> tuple[str, str]:
    """'864 \\mbox{ inches}^2' -> ('864', 'inches2'); no unit -> (s, '')."""
    m = _UNIT.match(s)
    if m and re.search(r"[a-zA-Z]", m["unit"]) and re.search(r"\d", m["num"]) and "\\text" not in m["num"]:
        return m["num"].strip(), re.sub(r"\s+", "", m["unit"]).lower() + (m["pow"] or "")
    m = re.match(r"^(.*[\d}])\s*\\?%$", s, re.S)
    return (m.group(1).strip(), "%") if m else (s, "")


def _cells(s: str) -> list[list[str]] | None:
    m = _MATRIX.fullmatch(s)
    if not m:
        return None
    rows = [r for r in re.split(r"\\\\(?:\[[^\]]*\])?", m.group(2)) if r.strip()]
    return [[c.strip() for c in r.split("&")] for r in rows]


def math_answers_match_v2(pred: str | None, gold: str | Sequence[str]) -> bool:
    if isinstance(gold, (list, tuple)):
        return any(math_answers_match_v2(pred, g) for g in gold)
    if pred is None or not str(pred).strip():
        return False
    pred, gold = str(pred), str(gold)
    if math_answers_match(pred, gold):
        return True
    p, g = _tidy(pred), _tidy(gold)

    mp, mg = _cells(p), _cells(g)
    if mp is not None or mg is not None:
        return (mp is not None and mg is not None and [len(r) for r in mp] == [len(r) for r in mg]
                and all(math_answers_match_v2(a, b) for ra, rb in zip(mp, mg) for a, b in zip(ra, rb)))

    vp, vg = _VAR.match(p), _VAR.match(g)
    if bool(vp) != bool(vg):  # only one side names the variable
        p, g = (vp["rhs"] if vp else p), (vg["rhs"] if vg else g)
    (p, up), (g, ug) = _split_unit(p), _split_unit(g)
    if up and ug and up != ug:
        return False
    if math_answers_match(p, g):
        return True
    # Unbracketed lists ("0, -1, 3") are sets of solutions, so order does not matter. Tuples stay ordered.
    lp, lg = _split_top_level_commas(p), _split_top_level_commas(g)
    if len(lp) != len(lg) or len(lg) < 2:
        return False
    for a in lp:
        hit = next((i for i, b in enumerate(lg) if math_answers_match(a.strip(), b.strip())), None)
        if hit is None:
            return False
        lg.pop(hit)
    return True


def grade_v2(text: str, gold: str | Sequence[str]) -> bool:
    """Grade a full response by its last \\boxed{} answer."""
    return math_answers_match_v2(extract_boxed(text), gold)
