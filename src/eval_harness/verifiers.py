"""Battle-tested math (exact + symbolic) and hardened parallel Python code verifiers."""

from __future__ import annotations

import concurrent.futures
import functools
import math
import os
import re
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
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*\{([^{}]+)\}", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*\{([^{}]+)\}\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\\%", "%").replace("\\,", "").replace("\\!", "").replace("\\;", "")
    # Remove thousands-separator commas BEFORE stripping spaces so "1,000" -> "1000" while "1, 123" stays a list!
    if not (s.startswith("(") or s.startswith("[")):
        s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    s = s.replace(" ", "")
    # Strip trailing period
    s = s.rstrip(".")
    # Canonicalize simple leading + or leading zeros on integers without int() (avoids 4300-digit ValueError!)
    if s.startswith("+") and len(s) > 1:
        s = s[1:]
    if re.fullmatch(r"0+\d+", s):
        s = s.lstrip("0") or "0"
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


def _numbers_equal(pf: float, gf: float) -> bool:
    """Compare finite floats without equating distinct large integers."""
    if not (math.isfinite(pf) and math.isfinite(gf)):
        return False
    if pf.is_integer() and gf.is_integer():
        return int(pf) == int(gf)
    return math.isclose(pf, gf, rel_tol=1e-4, abs_tol=1e-6)


def _latex_to_sympy_expr(expr: str):
    """Best-effort conversion of simple normalized LaTeX math into a SymPy expression."""
    import sympy as sp

    s = expr
    # Expand shorthand brace-free / half-braced LaTeX like \frac12, \frac1{2}, \frac{1}2, \sqrt2
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*\{([^{}]+)\}", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*\{([^{}]+)\}\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt\s*([0-9a-zA-Z])", r"\\sqrt{\1}", s)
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
    # Negative lookahead preserves scientific notation like 1e-5 or 2.5E+3.
    s = re.sub(r"(\d)(?![eE][+-]?\d)(pi|sqrt|sin|cos|tan|log|ln|exp|[a-zA-Z]|\()", r"\1*\2", s)
    s = re.sub(r"(\))(\d|[a-zA-Z]|\()", r"\1*\2", s)
    s = re.sub(r"(pi)(\d|[a-zA-Z]|\()", r"\1*\2", s)
    # Parse with evaluate=False so nested powers like 10**(10**10) never trigger Python big-int hangs
    expr_obj = sp.sympify(
        s,
        locals={"ln": sp.log, "pi": sp.pi, "oo": sp.oo, "sqrt": sp.sqrt, "e": sp.E},
        evaluate=False,
    )
    # Reject unsafe power towers or huge exponents before any numerical/symbolic evaluation
    for node in sp.preorder_traversal(expr_obj):
        if isinstance(node, sp.Pow):
            exp_node = node.exp
            if any(isinstance(sub, sp.Pow) for sub in sp.preorder_traversal(exp_node)):
                return None
            if exp_node.is_Number:
                try:
                    if abs(float(exp_node)) > 100.0:
                        return None
                except Exception:
                    return None
    return expr_obj


def _sympy_equal(p: str, g: str) -> bool:
    """Timeout-safe symbolic equivalence check via SymPy."""
    if len(p) > 200 or len(g) > 200:
        return False
    # Reject huge explicit exponents (e.g. 2^999) or factorials that can hang SymPy evaluation
    for s in (p, g):
        if "!" in s or "factorial" in s:
            return False
        if re.search(r"(\^|\*\*)\s*\{?\d{3,}\}?", s):
            return False
    try:
        import sympy as sp

        ep = _latex_to_sympy_expr(p)
        eg = _latex_to_sympy_expr(g)
        if ep is None or eg is None:
            return False
        if not hasattr(ep, "free_symbols") or not hasattr(eg, "free_symbols"):
            return False
        # Fast numeric check if expression has no free symbols; avoid float64 precision loss above 1e14
        if not ep.free_symbols and not eg.free_symbols:
            try:
                vp = complex(ep.evalf(15))
                vg = complex(eg.evalf(15))
                if all(math.isfinite(x) for x in (vp.real, vp.imag, vg.real, vg.imag)):
                    if abs(vp.imag) < 1e-7 and abs(vg.imag) < 1e-7:
                        if max(abs(vp.real), abs(vg.real)) < 1e14:
                            return _numbers_equal(vp.real, vg.real)
                        # Above 1e14, float64 loses lower bits: only short-circuit clearly unequal values
                        if not math.isclose(vp.real, vg.real, rel_tol=1e-4, abs_tol=1e-6):
                            return False
                    elif max(abs(vp), abs(vg)) < 1e14:
                        return abs(vp - vg) <= 1e-4 * max(1.0, abs(vp), abs(vg))
                    elif abs(vp - vg) > 1e-4 * max(1.0, abs(vp), abs(vg)):
                        return False
            except Exception:
                pass
        # Fast randomized point-evaluation screen for symbolic expressions before simplify()
        syms = sorted(ep.free_symbols | eg.free_symbols, key=lambda s: s.name)
        if syms:
            if len(syms) > 6:
                return False
            for trial in (1.371, 2.719, 4.123):
                subs = {sym: trial + 0.31 * i for i, sym in enumerate(syms)}
                try:
                    vp = complex(ep.subs(subs).evalf(12))
                    vg = complex(eg.subs(subs).evalf(12))
                    if all(math.isfinite(x) for x in (vp.real, vp.imag, vg.real, vg.imag)):
                        if abs(vp - vg) > 1e-3 * max(1.0, abs(vp), abs(vg)):
                            return False
                except Exception:
                    pass
        diff = ep - eg
        if sp.count_ops(diff) > 30 or len(str(diff)) > 120:
            return False
        if sp.expand(diff) == 0:
            return True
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

    # Unbracketed top-level comma list FIRST (handles "(1, 1/2), (3, 4)" and "0.5, 2" before outer-bracket strip!)
    if "," in pred_norm and "," in gold_norm:
        p_elems = _split_top_level_commas(pred_norm)
        g_elems = _split_top_level_commas(gold_norm)
        if len(p_elems) == len(g_elems) and len(p_elems) > 1:
            return all(
                _math_answers_match_scalar(normalize_math_answer(pe), normalize_math_answer(ge), use_sympy)
                for pe, ge in zip(p_elems, g_elems)
            )

    # Tuple / interval / bracketed list matching: e.g. "(1/2, 3)" vs "(\frac{1}{2}, 3)"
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

    # Exact arbitrary-precision integer equality via canonical strings (immune to Python 4300-digit int() limit!)
    if re.fullmatch(r"-?\d+", pred_norm) and re.fullmatch(r"-?\d+", gold_norm):
        def _canon_int(x: str) -> str:
            neg = x.startswith("-")
            d = (x[1:] if neg else x).lstrip("0") or "0"
            return f"-{d}" if (neg and d != "0") else d

        return _canon_int(pred_norm) == _canon_int(gold_norm)

    pf, gf = _to_float(pred_norm), _to_float(gold_norm)
    if pf is not None and gf is not None:
        return _numbers_equal(pf, gf)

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
        # 0. If the very first ``` appears mid-line after code (e.g. base-mode `    return x + 1```\n...`),
        #    it closes the prompt's already-open code block rather than opening a new fenced block.
        first_idx = text.find("```")
        line_start = text.rfind("\n", 0, first_idx) + 1
        if text[line_start:first_idx].strip():
            text = text[:first_idx]
        else:
            # 1. Prefer line-anchored explicit ```python / ```py blocks (beats bare example blocks)
            m_py = re.search(r"(?:^|\n)[ \t]*```(?:python|py)[ \t]*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
            if m_py:
                text = m_py.group(1)
            else:
                # 2. Line-anchored closed bare fence block
                m_bare = re.search(r"(?:^|\n)[ \t]*```[ \t]*\n(.*?)```", text, flags=re.DOTALL)
                if m_bare:
                    text = m_bare.group(1)
                else:
                    # 3. Unclosed explicit ```python / ```py fence (truncated instruct completion)
                    m_open_py = re.search(r"(?:^|\n)[ \t]*```(?:python|py)[ \t]*\n(.*)", text, flags=re.DOTALL | re.IGNORECASE)
                    if m_open_py:
                        text = m_open_py.group(1)
                    elif text.lstrip().startswith("```"):
                        m_open_bare = re.match(r"\s*```[^\n]*\n(.*)", text, flags=re.DOTALL)
                        text = m_open_bare.group(1) if m_open_bare else text.lstrip()[3:]
                    else:
                        before, _, after = text.partition("```")
                        # If pre-fence has no line-start Python statements and post-fence starts with code after newline,
                        # treat as an unclosed bare opening fence; otherwise treat as base-mode closing fence.
                        m_after_nl = re.match(r"[ \t]*\n(.*)", after, flags=re.DOTALL)
                        if (
                            m_after_nl
                            and not re.search(r"^\s*(?:def|class|return|import|from|for|while|if)\b", before, flags=re.M)
                            and re.search(r"^\s*(?:def|class|import|from|return)\b", m_after_nl.group(1), flags=re.M)
                        ):
                            text = m_after_nl.group(1)
                        else:
                            text = before
    if entry_point and prompt_prefix:
        if re.search(rf"\bdef\s+{re.escape(entry_point)}\s*\(", text):
            # Preserve any imports AND helper functions defined before def entry_point(...) (e.g. HumanEval/32,38,50)
            m_ep = re.search(rf"^def\s+{re.escape(entry_point)}\s*\(", prompt_prefix, flags=re.M)
            header = prompt_prefix[: m_ep.start()].rstrip() if m_ep else "\n".join(
                line for line in prompt_prefix.splitlines() if line.startswith(("import ", "from "))
            )
            if header:
                # Only prepend helper/import lines not already defined in text
                missing_defs = [
                    d for d in re.findall(r"^def\s+([a-zA-Z_]\w*)\s*\(", header, flags=re.M)
                    if not re.search(rf"\bdef\s+{re.escape(d)}\s*\(", text)
                ]
                has_imports = any(line.startswith(("import ", "from ")) for line in header.splitlines())
                if missing_defs:
                    return header + "\n\n" + text
                if has_imports:
                    imports = "\n".join(
                        line for line in header.splitlines() if line.startswith(("import ", "from "))
                    )
                    return (imports + "\n\n" + text) if imports else text
            return text
        return prompt_prefix + text
    return text


# Resource limits are applied by a tiny bootstrap *inside* the child interpreter instead of a
# preexec_fn. A preexec_fn forces CPython to fork() the parent, which copies the page tables of the
# (100+ GB virtual, CUDA-mapped, many-threaded) evaluator process and holds its mmap lock while doing
# so, stalling every other thread (vLLM prompt rendering) for the duration. Without preexec_fn,
# CPython spawns with vfork(), whose cost is independent of the parent's size. The limits are
# identical (RLIMIT_CPU, RLIMIT_AS, new session/process group) and are set before any test code runs.
_SANDBOX_BOOT = (
    "import resource, runpy, sys\n"
    "cpu, mem, path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]\n"
    "try:\n"
    "    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))\n"
    "except (ValueError, OSError):\n"
    "    pass\n"
    "if mem > 0:\n"
    "    try:\n"
    "        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))\n"
    "    except (ValueError, OSError):\n"
    "        pass\n"
    "del cpu, mem, resource\n"
    "sys.argv = [path]\n"
    "runpy.run_path(path, run_name='__main__')\n"
)


# Single-threaded math libraries in every test program. OpenBLAS otherwise starts one thread per visible core; on
# a 256-core host under the 1 GB RLIMIT_AS that makes `import numpy` hang until the wall timeout, so every
# HumanEval+/MBPP+ program (their checkers import numpy) failed. Threads only change speed, never results.
_SANDBOX_THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
_SANDBOX_ENV = {**os.environ, **{v: "1" for v in _SANDBOX_THREAD_VARS}}


def effective_cpu_count() -> int:
    """CPUs this process may actually use: the min of affinity and the cgroup CPU quota.

    os.cpu_count() reports host cores (e.g. 256) inside a container capped at ~27 CPUs."""
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    for path in ("/sys/fs/cgroup/cpu.max",):  # cgroup v2
        try:
            quota, period = open(path).read().split()[:2]
            if quota != "max":
                n = min(n, max(1, int(int(quota) / int(period))))
        except (OSError, ValueError):
            pass
    try:  # cgroup v1
        q = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
        per = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
        if q > 0 and per > 0:
            n = min(n, max(1, q // per))
    except (OSError, ValueError):
        pass
    return max(1, n)


class SandboxSlots:
    """Machine-wide cap on concurrently *executing* sandboxed programs (threads AND processes).

    Tests are CPU-bound and judged against a wall-clock timeout, so running more of them than there are
    CPUs makes correct-but-slow programs time out spuriously (scoring would depend on machine load, not
    on the program). Several verification pools may run at once (overlapped with generation, and in
    separate processes when the pipeline overlaps a CPU-verifying job with the next GPU job), so the cap
    is enforced with one flock()ed file per slot: every acquisition opens its own descriptor, so the
    same mechanism arbitrates between threads and processes, and a crashed holder releases automatically.
    The wall-clock timeout only starts once a slot is held.
    """

    def __init__(self, n: int, directory: str | None = None):
        import tempfile as _tf
        import threading as _th

        self.n = max(1, int(n))
        self._sem = _th.Semaphore(self.n)
        base = directory or os.environ.get("RLVR_SANDBOX_SLOT_DIR") or (
            "/dev/shm/rlvr_sandbox_slots"
            if (os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK))
            else os.path.join(_tf.gettempdir(), "rlvr_sandbox_slots")
        )
        os.makedirs(base, exist_ok=True)
        self.paths = [os.path.join(base, f"slot_{i}") for i in range(self.n)]

    def acquire(self) -> int:
        import fcntl
        import random
        import time as _time

        # In-process semaphore prevents 64+ worker threads from spin-polling flock() simultaneously
        self._sem.acquire()
        order = list(range(self.n))
        sleep_s = 0.01
        try:
            while True:
                random.shuffle(order)
                for i in order:
                    fd = os.open(self.paths[i], os.O_CREAT | os.O_RDWR, 0o666)
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        return fd
                    except OSError:
                        os.close(fd)
                _time.sleep(sleep_s)
                sleep_s = min(0.05, sleep_s * 1.5)
        except BaseException:
            self._sem.release()
            raise

    def release(self, fd: int) -> None:
        try:
            os.close(fd)  # closing the descriptor drops its flock
        finally:
            self._sem.release()


def _default_slot_count() -> int:
    env = os.environ.get("RLVR_SANDBOX_SLOTS")
    return int(env) if env else max(1, effective_cpu_count() - 2)  # two CPUs left for the evaluator


_SANDBOX_SLOTS = SandboxSlots(_default_slot_count())


_SHM_TMP_DIR = "/dev/shm" if (os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)) else None
_CODE_VERDICT_CACHE: dict[tuple, bool] = {}
_CODE_VERDICT_CACHE_MAX = 100_000


def _syntax_valid(code: str) -> bool:
    try:
        compile(code, "<sol>", "exec")
        return True
    except (SyntaxError, ValueError, TypeError):
        return False


_FORK_SANDBOX_READY = False


def _ensure_fork_sandbox_preimports() -> None:
    """Pre-import numpy & stdlib ONCE in a CUDA-free spawned verifier worker so os.fork() inherits them (~0.8ms!)."""
    global _FORK_SANDBOX_READY
    if _FORK_SANDBOX_READY:
        return
    for k, v in (
        ("OPENBLAS_NUM_THREADS", "1"),
        ("OMP_NUM_THREADS", "1"),
        ("MKL_NUM_THREADS", "1"),
        ("NUMEXPR_NUM_THREADS", "1"),
    ):
        os.environ[k] = v
    for mod_name in ("numpy", "math", "re", "collections", "itertools", "heapq", "bisect", "functools", "typing", "runpy", "resource"):
        try:
            __import__(mod_name)
        except Exception:
            pass
    _FORK_SANDBOX_READY = True


def _run_py_script_fork_isolated(
    script: str,
    *,
    timeout_sec: float = 3.0,
    mem_limit_mb: int = 1024,
) -> tuple[bool, str]:
    """Ultra-fast (~0.5ms) in-memory fork sandbox for CUDA-free verifier workers (zero temp files!)."""
    import resource
    import time as _time

    _ensure_fork_sandbox_preimports()
    try:
        code_obj = compile(script, "<sol>", "exec")
    except (SyntaxError, ValueError, TypeError):
        return False, ""
    cpu_sec = max(1, int(math.ceil(timeout_sec)) + 1)
    mem_bytes = int(mem_limit_mb) * 1024 * 1024 if mem_limit_mb > 0 else 0

    pid = os.fork()
    if pid == 0:
        try:
            os.setsid()
            devnull = os.open(os.devnull, os.O_RDWR)
            os.dup2(devnull, 0)
            os.dup2(devnull, 1)
            os.dup2(devnull, 2)
            if devnull > 2:
                os.close(devnull)
            try:
                resource.setrlimit(resource.RLIMIT_CPU, (cpu_sec, cpu_sec))
            except (ValueError, OSError):
                pass
            if mem_bytes > 0:
                try:
                    resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
                except (ValueError, OSError):
                    pass
            sys.argv = ["<sol>"]
            exec(code_obj, {"__name__": "__main__"})
            os._exit(0)
        except SystemExit as se:
            code = se.code if isinstance(se.code, int) else (0 if se.code is None else 1)
            os._exit(0 if code == 0 else 1)
        except BaseException:
            os._exit(1)

    deadline = _time.monotonic() + float(timeout_sec)
    sleep_s = 0.0005
    try:
        while True:
            wpid, status = os.waitpid(pid, os.WNOHANG)
            if wpid == pid:
                return (os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0), ""
            if _time.monotonic() >= deadline:
                try:
                    os.killpg(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    os.waitpid(pid, 0)
                except ChildProcessError:
                    pass
                return False, ""
            _time.sleep(sleep_s)
            sleep_s = min(0.01, sleep_s * 1.5)
    except BaseException:
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            os.waitpid(pid, 0)
        except ChildProcessError:
            pass
        raise


def _run_py_file_fork_isolated(
    tmp_path: str,
    *,
    timeout_sec: float = 3.0,
    mem_limit_mb: int = 1024,
) -> tuple[bool, str]:
    with open(tmp_path, "r", encoding="utf-8", errors="ignore") as f:
        return _run_py_script_fork_isolated(f.read(), timeout_sec=timeout_sec, mem_limit_mb=mem_limit_mb)


def _run_py_file_isolated(
    tmp_path: str,
    *,
    timeout_sec: float = 3.0,
    mem_limit_mb: int = 1024,
    stdin_data: str | None = None,
) -> tuple[bool, str]:
    import threading as _threading

    if (
        stdin_data is None
        and os.environ.get("RLVR_FAST_FORK_SANDBOX") == "1"
        and hasattr(os, "fork")
        and _threading.active_count() == 1
    ):
        return _run_py_file_fork_isolated(tmp_path, timeout_sec=timeout_sec, mem_limit_mb=mem_limit_mb)
    cpu_sec = max(1, int(math.ceil(timeout_sec)) + 1)
    mem_bytes = int(mem_limit_mb) * 1024 * 1024 if mem_limit_mb > 0 else 0
    proc = None
    try:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", _SANDBOX_BOOT, str(cpu_sec), str(mem_bytes), tmp_path],
            stdin=subprocess.PIPE if stdin_data is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            env=_SANDBOX_ENV,
            start_new_session=True,  # setsid(): killpg(proc.pid) reaps the whole tree; vfork-compatible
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
    except BaseException as exc:
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=1.0)
            except Exception:
                pass
        if not isinstance(exc, Exception):
            raise
        return False, ""
    finally:
        if proc is not None:
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass


# Starting Python and importing numpy costs ~170 ms of CPU per HumanEval+/MBPP+ program, more than the tests themselves.
# A fork server pays that once: a clean interpreter that has only numpy loaded and forks one child per program. It is
# NOT forked from this process, whose address space (datasets, torch) alone exceeds the 1 GB limit of the programs.
_FORK_SERVER = """
import os, resource, runpy, select, signal, sys
if sys.argv[1] == "numpy":
    import numpy, numpy.random
while True:
    line = sys.stdin.buffer.readline()
    if not line:
        os._exit(0)
    wall, cpu, mem, path = line.decode().rstrip("\\n").split(" ", 3)
    pid = os.fork()
    if pid == 0:
        break
    fd = os.pidfd_open(pid)
    done = select.select([fd], [], [], float(wall))[0]
    if not done:
        for kill in (os.killpg, os.kill):
            try:
                kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    status = os.waitpid(pid, 0)[1]
    os.close(fd)
    os.write(1, b"1\\n" if done and status == 0 else b"0\\n")
os.setsid()
null = os.open(os.devnull, os.O_RDWR)
for fd in (0, 1, 2):
    os.dup2(null, fd)
os.close(null)
sys.stdin = open(0)
for what, limit in ((resource.RLIMIT_CPU, int(cpu)), (resource.RLIMIT_AS, int(mem))):
    if limit > 0:
        try:
            resource.setrlimit(what, (limit, limit))
        except (ValueError, OSError):
            pass
if sys.argv[1] == "numpy":
    numpy.random.seed()  # each program starts from its own random state, as in a new interpreter
    del numpy
sys.argv = [path]
del line, wall, cpu, mem, pid, null, fd, what, limit, os, resource, select, signal
runpy.run_path(path, run_name="__main__")
"""
_SERVER_LIFE = 200  # programs per server; children share its string-hash seed, so do not keep one forever


class _ForkServers:
    """Idle fork servers. Each runs one program at a time; SandboxSlots limits how many are busy."""

    def __init__(self):
        import threading as _th

        self.lock, self.idle = _th.Lock(), {"numpy": [], "plain": []}

    def run(self, path: str, *, timeout_sec: float, mem_limit_mb: int, kind: str) -> bool:
        with self.lock:
            server = self.idle[kind].pop() if self.idle[kind] else None
        if server is None:
            proc = subprocess.Popen([sys.executable, "-I", "-c", _FORK_SERVER, kind], stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=_SANDBOX_ENV,
                                    start_new_session=True)
            server = [proc, 0]
        proc = server[0]
        cpu = max(1, int(math.ceil(timeout_sec)) + 1)
        proc.stdin.write(f"{timeout_sec} {cpu} {max(mem_limit_mb, 0) << 20} {path}\n".encode())
        proc.stdin.flush()
        answer = proc.stdout.readline()
        if answer not in (b"0\n", b"1\n"):
            proc.kill()
            raise RuntimeError(f"the fork server died: {answer!r}")
        server[1] += 1
        if server[1] >= _SERVER_LIFE:
            proc.stdin.close()
            proc.wait()
            proc.stdout.close()
        else:
            with self.lock:
                self.idle[kind].append(server)
        return answer == b"1\n"


_FORK_SERVERS = _ForkServers()


def passes(script: str, *, timeout_sec: float = 3.0, mem_limit_mb: int = 1024) -> bool:
    """run_code_test_isolated(script)[0] with the same limits, from a fork server. The output is thrown away."""
    if not hasattr(os, "pidfd_open"):
        return run_code_test_isolated(script, timeout_sec=timeout_sec, mem_limit_mb=mem_limit_mb)[0]
    slot, tmp_path = _SANDBOX_SLOTS.acquire(), None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", dir=_SHM_TMP_DIR, delete=False, encoding="utf-8") as f:
            tmp_path = f.name
            f.write(script)
        return _FORK_SERVERS.run(tmp_path, timeout_sec=timeout_sec, mem_limit_mb=mem_limit_mb,
                                 kind="numpy" if "numpy" in script else "plain")
    finally:
        _SANDBOX_SLOTS.release(slot)
        if tmp_path:
            os.remove(tmp_path)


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
    import threading as _threading

    if (
        stdin_data is None
        and os.environ.get("RLVR_FAST_FORK_SANDBOX") == "1"
        and hasattr(os, "fork")
        and _threading.active_count() == 1
    ):
        slot = _SANDBOX_SLOTS.acquire()
        try:
            return _run_py_script_fork_isolated(script, timeout_sec=timeout_sec, mem_limit_mb=mem_limit_mb)
        finally:
            _SANDBOX_SLOTS.release(slot)
    if not _syntax_valid(script):
        return False, ""
    tmp_path = None
    slot = _SANDBOX_SLOTS.acquire()
    try:
        with tempfile.NamedTemporaryFile(
            "w", suffix=".py", dir=_SHM_TMP_DIR, delete=False, encoding="utf-8"
        ) as f:
            tmp_path = f.name
            f.write(script)
        return _run_py_file_isolated(
            tmp_path, timeout_sec=timeout_sec, mem_limit_mb=mem_limit_mb, stdin_data=stdin_data
        )
    finally:
        _SANDBOX_SLOTS.release(slot)
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _fork_worker_eval_script(args_tuple: tuple[str, float, int]) -> bool:
    """Top-level worker entry for ProcessPoolExecutor(fork) inside a CUDA-free spawned verifier process."""
    s, timeout_sec, mem_limit_mb = args_tuple
    if not _syntax_valid(s):
        return False
    ok, _ = run_code_test_isolated(s, timeout_sec=timeout_sec, mem_limit_mb=mem_limit_mb)
    return ok


def verify_code_scripts_parallel(
    scripts: Sequence[str],
    *,
    timeout_sec: float = 3.0,
    mem_limit_mb: int = 1024,
    max_workers: int | None = None,
    progress_label: str | None = None,
) -> list[bool]:
    """Execute a batch of unit-test Python scripts concurrently in isolated subprocesses.

    Byte-identical scripts (within a variant AND across variants in the same process) are executed once.
    When running inside our dedicated CUDA-free verifier helper process (RLVR_FAST_FORK_SANDBOX=1),
    pre-imports numpy ONCE and dispatches via single-threaded forked workers (~10-15x faster, zero GIL contention).
    """
    import hashlib
    import multiprocessing as mp
    import threading as _threading
    import time as _time

    if not scripts:
        return []
    uniq: dict[str, int] = {}
    order = [uniq.setdefault(s.replace("\r\n", "\n").strip(), len(uniq)) for s in scripts]
    uniq_list = list(uniq)
    workers = max_workers or min(64, max(4, _default_slot_count()))

    # Fast path: single-threaded CUDA-free non-daemon verifier helper -> pre-import numpy & fork worker pool!
    if (
        os.environ.get("RLVR_FAST_FORK_SANDBOX") == "1"
        and hasattr(os, "fork")
        and _threading.active_count() == 1
        and not mp.current_process().daemon
        and len(uniq_list) >= 8
    ):
        _ensure_fork_sandbox_preimports()
        verdicts: list[bool | None] = [None] * len(uniq_list)
        to_run_idx: list[int] = []
        to_run_keys: list[tuple] = []
        to_run_args: list[tuple[str, float, int]] = []
        for idx, s in enumerate(uniq_list):
            if not _syntax_valid(s):
                verdicts[idx] = False
                continue
            ck = ("exec", hashlib.sha256(s.encode("utf-8", errors="ignore")).digest(), float(timeout_sec), int(mem_limit_mb))
            hit = _CODE_VERDICT_CACHE.get(ck)
            if hit is not None:
                verdicts[idx] = hit
                continue
            to_run_idx.append(idx)
            to_run_keys.append(ck)
            to_run_args.append((s, float(timeout_sec), int(mem_limit_mb)))

        if to_run_args:
            t0 = _time.time()
            # Deterministically interleave scripts so slow/timeout problems spread evenly across all workers
            # instead of bunching 50 consecutive timeouts onto a single straggler worker!
            import random as _random

            perm = list(range(len(to_run_args)))
            _random.Random(42).shuffle(perm)
            shuf_args = [to_run_args[p_i] for p_i in perm]
            fork_ctx = mp.get_context("fork")
            n_proc = min(workers, len(shuf_args))
            with fork_ctx.Pool(processes=n_proc) as pool:
                shuf_res = pool.map(_fork_worker_eval_script, shuf_args, chunksize=2)
            res_list = [False] * len(to_run_args)
            for p_i, ok in zip(perm, shuf_res):
                res_list[p_i] = bool(ok)
            for idx, ck, ok in zip(to_run_idx, to_run_keys, res_list):
                verdicts[idx] = bool(ok)
                if len(_CODE_VERDICT_CACHE) < _CODE_VERDICT_CACHE_MAX:
                    _CODE_VERDICT_CACHE[ck] = bool(ok)
            if progress_label:
                print(
                    f"[verify-fork {progress_label}] {len(to_run_args)}/{len(uniq_list)} uncached programs "
                    f"in {(_time.time() - t0):.1f}s ({n_proc} procs)",
                    flush=True,
                )
        return [bool(verdicts[i]) for i in order]

    def _run_one(s: str) -> bool:  # a syntax error fails in the child: compiling here too would hold the GIL
        ck = ("exec", hashlib.sha256(s.encode("utf-8", errors="ignore")).digest(), float(timeout_sec), int(mem_limit_mb))
        hit = _CODE_VERDICT_CACHE.get(ck)
        if hit is not None:
            return hit
        ok = passes(s, timeout_sec=timeout_sec, mem_limit_mb=mem_limit_mb)
        if len(_CODE_VERDICT_CACHE) < _CODE_VERDICT_CACHE_MAX:
            _CODE_VERDICT_CACHE[ck] = ok
        return ok

    verdicts_t = run_parallel_with_progress(_run_one, uniq_list, workers=workers, label=progress_label)
    return [verdicts_t[i] for i in order]


def run_parallel_with_progress(fn, items: Sequence[Any], *, workers: int, label: str | None = None,
                               every_sec: float = 120.0) -> list:
    """Thread-pool map preserving order, printing throughput every `every_sec` when `label` is set."""
    import time as _time

    results: list = [None] * len(items)
    t0 = last = _time.time()
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, it): i for i, it in enumerate(items)}
        for fut in concurrent.futures.as_completed(futs):
            results[futs[fut]] = fut.result()
            done += 1
            now = _time.time()
            if label and now - last >= every_sec:
                rate = done / max(now - t0, 1e-9)
                print(f"[verify {label}] {done}/{len(items)} unique programs, {rate:.1f}/s, "
                      f"eta {(len(items) - done) / max(rate, 1e-9) / 60:.1f} min", flush=True)
                last = now
    if label:
        print(f"[verify {label}] done {len(items)} unique programs in {(_time.time() - t0) / 60:.1f} min", flush=True)
    return results


def verify_stdio_problem(
    code: str,
    test_cases: Sequence[dict[str, Any]],
    *,
    timeout_sec: float = 3.0,
    mem_limit_mb: int = 1024,
) -> bool:
    """Verify a competitive-programming solution (e.g. LiveCodeBench stdio) on all test cases.

    Pre-checks syntax in-process, writes the script ONCE to /dev/shm, holds one SandboxSlots slot across
    the test loop, and caches verdicts across identical (code, test_cases) pairs in the same process.
    """
    import hashlib

    if not code.strip() or not test_cases:
        return False
    if not _syntax_valid(code):
        return False

    h_code = hashlib.sha256(code.encode("utf-8", errors="ignore")).digest()
    h_tcs = hashlib.sha256(
        "\0".join(f"{tc.get('input', '')}\1{tc.get('output', '')}" for tc in test_cases).encode("utf-8", errors="ignore")
    ).digest()
    ck = ("stdio", h_code, h_tcs, float(timeout_sec), int(mem_limit_mb))
    hit = _CODE_VERDICT_CACHE.get(ck)
    if hit is not None:
        return hit

    tmp_path = None
    slot = _SANDBOX_SLOTS.acquire()
    passed = True
    try:
        with tempfile.NamedTemporaryFile(
            "w", suffix=".py", dir=_SHM_TMP_DIR, delete=False, encoding="utf-8"
        ) as f:
            tmp_path = f.name
            f.write(code)
        for tc in test_cases:
            inp = str(tc.get("input", ""))
            expected = str(tc.get("output", "")).strip()
            ok, stdout = _run_py_file_isolated(
                tmp_path, timeout_sec=timeout_sec, mem_limit_mb=mem_limit_mb, stdin_data=inp
            )
            if not ok:
                passed = False
                break
            got_lines = [line.rstrip() for line in stdout.strip().splitlines()]
            exp_lines = [line.rstrip() for line in expected.splitlines()]
            if got_lines != exp_lines:
                passed = False
                break
    finally:
        _SANDBOX_SLOTS.release(slot)
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    if len(_CODE_VERDICT_CACHE) < _CODE_VERDICT_CACHE_MAX:
        _CODE_VERDICT_CACHE[ck] = passed
    return passed
