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
    # Expand shorthand brace-free LaTeX like \frac12 -> \frac{1}{2} and \sqrt2 -> \sqrt{2}
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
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
        # Fast numeric check if expression has no free symbols: return immediately on finite values
        if not ep.free_symbols and not eg.free_symbols:
            try:
                vp = complex(ep.evalf(15))
                vg = complex(eg.evalf(15))
                if all(math.isfinite(x) for x in (vp.real, vp.imag, vg.real, vg.imag)):
                    if abs(vp.imag) < 1e-7 and abs(vg.imag) < 1e-7:
                        return _numbers_equal(vp.real, vg.real)
                    return abs(vp - vg) <= 1e-4 * max(1.0, abs(vp), abs(vg))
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

    # Unbracketed comma-separated list matching: e.g. "0.5, 2" vs "\frac{1}{2}, 2"
    if "," in pred_norm and "," in gold_norm:
        p_elems = _split_top_level_commas(pred_norm)
        g_elems = _split_top_level_commas(gold_norm)
        if len(p_elems) == len(g_elems) and len(p_elems) > 1:
            return all(
                _math_answers_match_scalar(normalize_math_answer(pe), normalize_math_answer(ge), use_sympy)
                for pe, ge in zip(p_elems, g_elems)
            )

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
        m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        if m:
            text = m.group(1)
        else:
            # Handle unclosed opening fence (e.g. truncated instruct completion) before assuming a closing fence
            m_open_py = re.search(r"```(?:python|py)[ \t]*\n(.*)", text, flags=re.DOTALL | re.IGNORECASE)
            if m_open_py:
                text = m_open_py.group(1)
            elif text.lstrip().startswith("```"):
                m_open_bare = re.match(r"\s*```[^\n]*\n(.*)", text, flags=re.DOTALL)
                text = m_open_bare.group(1) if m_open_bare else text.lstrip()[3:]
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

        self.n = max(1, int(n))
        base = directory or os.environ.get("RLVR_SANDBOX_SLOT_DIR") or (
            "/dev/shm/rlvr_sandbox_slots" if os.path.isdir("/dev/shm") else os.path.join(_tf.gettempdir(), "rlvr_sandbox_slots")
        )
        os.makedirs(base, exist_ok=True)
        self.paths = [os.path.join(base, f"slot_{i}") for i in range(self.n)]

    def acquire(self) -> int:
        import fcntl
        import random
        import time as _time

        order = list(range(self.n))
        while True:
            random.shuffle(order)
            for i in order:
                fd = os.open(self.paths[i], os.O_CREAT | os.O_RDWR, 0o666)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return fd
                except OSError:
                    os.close(fd)
            _time.sleep(0.01)

    def release(self, fd: int) -> None:
        os.close(fd)  # closing the descriptor drops its flock


def _default_slot_count() -> int:
    env = os.environ.get("RLVR_SANDBOX_SLOTS")
    return int(env) if env else max(1, effective_cpu_count() - 2)  # two CPUs left for the evaluator


_SANDBOX_SLOTS = SandboxSlots(_default_slot_count())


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
    slot = _SANDBOX_SLOTS.acquire()
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
            f.write(script)
            tmp_path = f.name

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
    except Exception:
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        return False, ""
    finally:
        _SANDBOX_SLOTS.release(slot)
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
    progress_label: str | None = None,
) -> list[bool]:
    """Execute a batch of unit-test Python scripts concurrently in isolated subprocesses.

    Byte-identical scripts (frequent at k=64 sampling) are executed once and the verdict is shared.
    """
    if not scripts:
        return []
    uniq: dict[str, int] = {}
    order = [uniq.setdefault(s, len(uniq)) for s in scripts]
    uniq_list = list(uniq)
    workers = max_workers or min(32, max(4, effective_cpu_count()))

    def _run_one(s: str) -> bool:
        ok, _ = run_code_test_isolated(s, timeout_sec=timeout_sec, mem_limit_mb=mem_limit_mb)
        return ok

    verdicts = run_parallel_with_progress(_run_one, uniq_list, workers=workers, label=progress_label)
    return [verdicts[i] for i in order]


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
