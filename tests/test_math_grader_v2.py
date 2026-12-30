import pytest

from src.eval_harness.math_grader_v2 import grade_v2, math_answers_match_v2 as m
from src.eval_harness.verifiers import math_answers_match

M = r"\begin{pmatrix} %s \end{pmatrix}"


@pytest.mark.parametrize("pred,gold", [
    ("30", r"30^\circ"), (r"30^{\circ}", "30"), ("5", "x=5"), ("x = 5", "5"), ("4210_5", "4210_{5}"),
    (r"10\%", "10"), ("5.4", r"5.4 \text{ cents}"), ("864", r"864 \mbox{ inches}^2"), (r"9 \text{ cm}^2", "9"),
    (r"\frac{270}{7}", r"\frac{270}7\text{ degrees}"), ("11111111100", r"11,\! 111,\! 111,\! 100"),
    (M % r"-\frac{1}{3} \\ \frac{2}{3}", M % r"-1/3 \\ 2/3"), (r"\text{east}", r"\text{east}"),
    ("0, -1, 3, 4", "0, 3, -1, 4"), (r"\frac{3}{2}, -3", "-3, 1.5"),
])
def test_accepts_notational_variants(pred, gold):
    assert m(pred, gold)


@pytest.mark.parametrize("pred,gold", [
    (r"[2, \infty)", r"(2,\infty)"), ("4210_5", "4210_6"), ("4210", "4210_5"), ("y=5", "x=5"), ("6", "x=5"),
    (r"5 \text{ cm}", r"5 \text{ m}"), (r"5 \text{ cm}", r"5 \text{ cm}^2"), ("1, 123", "1123"), ("0.1", "10"),
    (M % r"1 \\ 2", M % r"1 \\ 3"), (M % r"1 \\ 2", M % r"1 & 2"), (r"5 \text{ or } 6", "5"), (None, "5"), ("", "5"),
    (r"\text{odd}", r"\text{even}"), ("31", r"30^\circ"),
    ("0, 4", "0, 3, -1, 4"), ("1, 1, 2", "1, 2, 2"), ("(2, 1)", "(1, 2)"), ("99990", "99997"),
])
def test_stays_strict_on_meaning(pred, gold):
    assert not m(pred, gold)


def test_accepts_whatever_v1_accepts_and_grades_text():
    for p, g in [("0.5", r"\frac{1}{2}"), ("1,000", "1000"), ("(1, 2)", "(1,2)")]:
        assert math_answers_match(p, g) and m(p, g)
    assert grade_v2(r"so \boxed{3} no, \boxed{30}", r"30^\circ") and not grade_v2("the answer is 30", "30")
