"""Battle-tested math (exact + symbolic) and hardened parallel Python code verifiers."""

from __future__ import annotations

import concurrent.futures
import functools
import math
import os
import re
import resource
import signal
import subprocess
import sys
import tempfile
from typing import Any, Sequence


# Math extraction, normalization & symbolic equivalence

def extract_boxed(text: str) -> str | None:
    """Extract the content of the last \\boxed{...} (or \\fbox{...}) handling nested braces."""
    if not text:
        return None
    for marker in ("\\boxed{", "\\fbox{"):
        idx = text.rfind(marker)
        if idx != -1:
            depth = 0
            start = idx + len(marker)
            for i in range(start, len(text)):
                ch = text[i]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    if depth == 0:
                        return text[start:i].strip()
                    depth -= 1
    return None


def extract_gsm8k_gold(ans: str) -> str:
    if "####" in ans:
        return ans.split("####")[-1].strip()
    return ans.strip()


def normalize_math_answer(ans: str | None) -> str:
    if ans is None:
        return ""
    s = str(ans).strip()
    if not s:
        return ""
    # Strip outer math delimiters
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\$", "").replace("$", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\operatorname\{([^}]*)\}", r"\1", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\\%", "%").replace("\\,", "").replace("\\!", "").replace("\\;", "")
    s = s.replace(" ", "")
    # Remove thousands-separator commas ONLY when inside numbers like 1,000 (not tuples like (1,2))
    if not (s.startswith("(") or s.startswith("[")):
        s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    # Strip trailing period
    s = s.rstrip(".")
    # Canonicalize simple leading + or leading zeros on integers (e.g. AIME "042" == "42")
    if s.startswith("+") and len(s) > 1:
        s = s[1:]
    if re.fullmatch(r"0+\d+", s):
        s = str(int(s))
    return s


def _to_float(x: str) -> float | None:
    if not x:
        return None
    if x.endswith("%"):
        base = _to_float(x[:-1])
        return base / 100.0 if base is not None else None
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", x)
    if m:
        denom = float(m.group(3))
        if denom == 0.0:
            return None
        val = float(m.group(2)) / denom
        return -val if m.group(1) == "-" else val
    m2 = re.fullmatch(r"(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)", x)
    if m2:
        denom = float(m2.group(2))
        if denom == 0.0:
            return None
        return float(m2.group(1)) / denom
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _latex_to_sympy_expr(expr: str):
    """Best-effort conversion of simple normalized LaTeX math into a SymPy expression."""
    import sympy as sp

    s = expr
    # Alternate \sqrt and \frac iteratively from innermost out (handles \frac{\sqrt{2}}{2} AND \sqrt{\frac{1}{2}})
    sqrt_n_pat = re.compile(r"\\sqrt\[([^{}\[\]]+)\]\{([^{}]+)\}")
    sqrt_pat = re.compile(r"\\sqrt\{([^{}]+)\}")
    frac_pat = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")
    for _ in range(10):
        prev = s
        s = sqrt_n_pat.sub(r"((\2)**(1/(\1)))", s)
        s = sqrt_pat.sub(r"sqrt(\1)", s)
        s = frac_pat.sub(r"((\1)/(\2))", s)
        if s == prev:
            break
    # Common constants & functions
    s = s.replace("\\pi", "pi").replace("\\infty", "oo")
    s = re.sub(r"\\(sin|cos|tan|log|ln|exp)", r"\1", s)
    s = s.replace("^", "**")
    s = s.replace("{", "(").replace("}", ")")
    # Implicit multiplication: 2pi -> 2*pi, 2sqrt -> 2*sqrt, 2( -> 2*(, )( -> )*(, )x -> )*x
    s = re.sub(r"(\d)(pi|sqrt|sin|cos|tan|log|ln|exp|[a-zA-Z]|\()", r"\1*\2", s)
    s = re.sub(r"(\))(\d|[a-zA-Z]|\()", r"\1*\2", s)
    s = re.sub(r"(pi)(\d|[a-zA-Z]|\()", r"\1*\2", s)
    return sp.sympify(s, locals={"ln": sp.log, "pi": sp.pi, "oo": sp.oo, "sqrt": sp.sqrt, "e": sp.E})


def _sympy_equal(p: str, g: str) -> bool:
    """Timeout-safe symbolic equivalence check via SymPy."""
    if len(p) > 200 or len(g) > 200:
        return False
    # Reject huge explicit exponents (e.g. 2^99999) that can hang SymPy evaluation
    if re.search(r"(\^|\*\*)\s*\{?\d{4,}\}?", p) or re.search(r"(\^|\*\*)\s*\{?\d{4,}\}?", g):
        return False
    try:
        import sympy as sp

        ep = _latex_to_sympy_expr(p)
        eg = _latex_to_sympy_expr(g)
        if ep is None or eg is None:
            return False
        # Fast numeric check if expression has no free symbols
        if not ep.free_symbols and not eg.free_symbols:
            try:
                vp = complex(ep.evalf(15))
                vg = complex(eg.evalf(15))
                if abs(vp.imag) < 1e-7 and abs(vg.imag) < 1e-7:
                    if math.isclose(vp.real, vg.real, rel_tol=1e-4, abs_tol=1e-4):
                        return True
                elif abs(vp - vg) <= 1e-4 * max(1.0, abs(vp), abs(vg)):
                    return True
            except Exception:
                pass
        diff = ep - eg
        if sp.count_ops(diff) > 50:
            return False
        return sp.simplify(diff) == 0
    except Exception:
        return False


def _split_top_level_commas(s: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


@functools.lru_cache(maxsize=65536)
def _math_answers_match_scalar(pred_norm: str, gold_norm: str, use_sympy: bool) -> bool:
    if not pred_norm or not gold_norm:
        return False
    if pred_norm == gold_norm:
        return True

    # Strip matching outer equation prefix like "x=5" vs "5"
    if "=" in pred_norm and "=" not in gold_norm:
        p_rhs = pred_norm.split("=")[-1]
        if _math_answers_match_scalar(p_rhs, gold_norm, use_sympy):
            return True

    # Tuple / interval / comma-separated list matching: e.g. "(1/2, 3)" vs "(\frac{1}{2}, 3)"
    for lbr, rbr in (("(", ")"), ("[", "]"), ("(", "]"), ("[", ")")):
        if (
            pred_norm.startswith(lbr)
            and pred_norm.endswith(rbr)
            and gold_norm.startswith(lbr)
            and gold_norm.endswith(rbr)
        ):
            p_elems = _split_top_level_commas(pred_norm[1:-1])
            g_elems = _split_top_level_commas(gold_norm[1:-1])
            if len(p_elems) == len(g_elems) and len(p_elems) > 1:
                return all(
                    _math_answers_match_scalar(normalize_math_answer(pe), normalize_math_answer(ge), use_sympy)
                    for pe, ge in zip(p_elems, g_elems)
                )

    pf, gf = _to_float(pred_norm), _to_float(gold_norm)
    if pf is not None and gf is not None:
        return math.isclose(pf, gf, rel_tol=1e-4, abs_tol=1e-4)

    if use_sympy:
        return _sympy_equal(pred_norm, gold_norm)
    return False


def math_answers_match(pred: str | None, gold: str | Sequence[str], *, use_sympy: bool = True) -> bool:
    """Compare predicted math answer against gold (or list of acceptable golds).

    Uses an LRU cache over normalized pairs so repeated answers across k=8/64 rollouts
    never re-run SymPy symbolic simplification.
    """
    if isinstance(gold, (list, tuple)):
        return any(math_answers_match(pred, g, use_sympy=use_sympy) for g in gold)

    p = normalize_math_answer(pred)
    g = normalize_math_answer(gold)
    return _math_answers_match_scalar(p, g, use_sympy)


# Code extraction & hardened parallel sandboxed execution

def extract_python_code(raw: str, prompt_prefix: str = "", entry_point: str | None = None) -> str:
    """Extract executable Python code from model completion."""
    text = raw or ""
    if "```" in text:
        m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        if m:
            text = m.group(1)
        else:
            # Model started inside ```python\n prompt prefix and closed with ```
            text = text.split("```")[0]
    if entry_point and prompt_prefix:
        if re.search(rf"\bdef\s+{re.escape(entry_point)}\s*\(", text):
            imports = "\n".join(
                line for line in prompt_prefix.splitlines() if line.startswith(("import ", "from "))
            )
            return (imports + "\n\n" + text) if imports else text
        return prompt_prefix + text
    return text


def _sandbox_preexec(cpu_sec: int, mem_bytes: int):
    """Apply hard CPU, address-space, and process-group limits in the child subprocess."""
    os.setsid()
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_sec, cpu_sec))
    except (ValueError, OSError):
        pass
    if mem_bytes > 0:
        try:
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        except (ValueError, OSError):
            pass


def run_code_test_isolated(
    script: str,
    *,
    timeout_sec: float = 3.0,
    mem_limit_mb: int = 1024,
    stdin_data: str | None = None,
) -> tuple[bool, str]:
    """Execute a Python test script in a hardened isolated subprocess.

    Returns (passed, stdout). Kills the entire process group on timeout so runaway
    child processes cannot leak.
    """
    cpu_sec = max(1, int(math.ceil(timeout_sec)) + 1)
    mem_bytes = int(mem_limit_mb) * 1024 * 1024 if mem_limit_mb > 0 else 0
    tmp_path = None
    proc = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
            f.write(script)
            tmp_path = f.name

        proc = subprocess.Popen(
            [sys.executable, "-I", tmp_path],
            stdin=subprocess.PIPE if stdin_data is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            preexec_fn=lambda: _sandbox_preexec(cpu_sec, mem_bytes),
        )
        out, _ = proc.communicate(input=stdin_data, timeout=timeout_sec)
        return proc.returncode == 0, out or ""
    except subprocess.TimeoutExpired:
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=1.0)
            except Exception:
                pass
        return False, ""
    except Exception:
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        return False, ""
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def verify_code_scripts_parallel(
    scripts: Sequence[str],
    *,
    timeout_sec: float = 3.0,
    mem_limit_mb: int = 1024,
    max_workers: int | None = None,
) -> list[bool]:
    """Execute a batch of unit-test Python scripts concurrently in isolated subprocesses."""
    if not scripts:
        return []
    workers = max_workers or min(32, max(4, (os.cpu_count() or 8) * 2))

    def _run_one(s: str) -> bool:
        ok, _ = run_code_test_isolated(s, timeout_sec=timeout_sec, mem_limit_mb=mem_limit_mb)
        return ok

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_run_one, scripts))


def verify_stdio_problem(
    code: str,
    test_cases: Sequence[dict[str, Any]],
    *,
    timeout_sec: float = 3.0,
    mem_limit_mb: int = 1024,
) -> bool:
    """Verify a competitive-programming solution (e.g. LiveCodeBench stdio) on all test cases."""
    if not code.strip() or not test_cases:
        return False
    for tc in test_cases:
        inp = str(tc.get("input", ""))
        expected = str(tc.get("output", "")).strip()
        ok, stdout = run_code_test_isolated(
            code, timeout_sec=timeout_sec, mem_limit_mb=mem_limit_mb, stdin_data=inp
        )
        if not ok:
            return False
        got_lines = [line.rstrip() for line in stdout.strip().splitlines()]
        exp_lines = [line.rstrip() for line in expected.splitlines()]
        if got_lines != exp_lines:
            return False
    return True
