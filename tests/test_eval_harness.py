"""CPU unit tests for the unified vLLM evaluation harness (Step 1 of plan.md)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_eval import expand_suites
from src.eval_harness.benchmarks import BenchmarkSpec
from src.eval_harness.metrics import aggregate_problem_outcomes, pass_at_k_unbiased
from src.eval_harness.model_loader import (
    AdapterSpec,
    export_adapters_as_peft_dir,
    merge_rank_adapters_into_model,
)
from src.eval_harness.runner import (
    atomic_write_json,
    score_code_exec_generations,
    score_code_stdio_generations,
    score_math_generations,
)
from src.eval_harness.verifiers import (
    extract_boxed,
    extract_gsm8k_gold,
    extract_python_code,
    math_answers_match,
    run_code_test_isolated,
    verify_code_scripts_parallel,
    verify_stdio_problem,
)


def test_pass_at_k_unbiased():
    assert pass_at_k_unbiased(8, 0, 1) == 0.0
    assert pass_at_k_unbiased(8, 8, 1) == 1.0
    assert math.isclose(pass_at_k_unbiased(8, 2, 1), 0.25, rel_tol=1e-9)
    # 1 - C(6, 2) / C(8, 2) = 1 - 15/28 = 13/28
    assert math.isclose(pass_at_k_unbiased(8, 2, 2), 13.0 / 28.0, rel_tol=1e-9)
    # n - c < k => guaranteed pass
    assert pass_at_k_unbiased(8, 5, 4) == 1.0
    assert pass_at_k_unbiased(64, 1, 64) == 1.0


def test_aggregate_problem_outcomes_schema():
    res = aggregate_problem_outcomes(
        [0, 8, 4, 2],
        n_samples=8,
        levels=[1, 2, 4, 5],
        problem_ids=["p0", "p1", "p2", "p3"],
    )
    assert res["n_problems"] == 4
    assert res["n_samples"] == 8
    assert res["zero_solve_count"] == 1
    assert res["per_problem_correct"] == [0, 8, 4, 2]
    assert res["problem_ids"] == ["p0", "p1", "p2", "p3"]
    assert res["levels"] == [1, 2, 4, 5]
    assert res["hard_L4_5_n_problems"] == 2
    assert math.isclose(res["hard_L4_5_avg_at_k"], (4 + 2) / 16.0, rel_tol=1e-5)
    assert res["pass_at_8"] == 0.75
    assert res["pass_at_k"] == 0.75


def test_math_verifier_exact_numeric_and_sympy():
    assert extract_boxed("blah \\boxed{1} then \\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"
    assert extract_boxed("result \\fbox{42}") == "42"
    assert extract_gsm8k_gold("step 1\n#### 1,234") == "1,234"

    # Exact & formatting
    assert math_answers_match("042", "42")
    assert math_answers_match("1,000", "1000")
    assert math_answers_match("x = \\frac{1}{2}", "0.5")
    assert math_answers_match("50\\%", "0.5")
    assert math_answers_match("(\\frac{1}{2}, 3)", "(0.5, 3)")
    assert not math_answers_match("(1, 2)", "(2, 1)")

    # Symbolic equivalence via SymPy
    assert math_answers_match("\\frac{\\sqrt{2}}{2}", "\\frac{1}{\\sqrt{2}}")
    assert math_answers_match("\\sqrt{\\frac{1}{2}}", "\\frac{\\sqrt{2}}{2}")
    assert math_answers_match("2\\pi", "\\pi + \\pi")
    assert math_answers_match("x^2 - 1", "(x-1)(x+1)")
    assert not math_answers_match("x^2 + 1", "(x-1)(x+1)")
    # List of acceptable golds (OlympiadBench)
    assert math_answers_match("0.5", ["\\frac{1}{3}", "\\frac{1}{2}"])
    # Pathological huge exponents must fail fast without hanging SymPy
    assert not math_answers_match("2^{9999999}", "4")


def test_code_extraction_and_hardened_sandbox():
    prefix = "import math\n\ndef add(a, b):\n"
    raw_cont = "    return a + b\n```"
    assert "return a + b" in extract_python_code(raw_cont, prompt_prefix=prefix, entry_point="add")

    raw_fenced = "Here is the code:\n```python\ndef add(a, b):\n    return a + b\n```"
    extracted = extract_python_code(raw_fenced, prompt_prefix=prefix, entry_point="add")
    assert extracted.startswith("import math")
    assert "def add(a, b):" in extracted

    # Passing & failing scripts in parallel
    scripts = [
        "assert 1 + 1 == 2",
        "assert 1 + 1 == 3",
        "while True:\n    pass",  # Infinite loop must be killed cleanly by timeout
    ]
    results = verify_code_scripts_parallel(scripts, timeout_sec=0.8, mem_limit_mb=512, max_workers=3)
    assert results == [True, False, False]

    # LiveCodeBench stdio verification
    code = "import sys\nx = int(sys.stdin.read().strip())\nprint(x * 2)\n"
    tcs = [{"input": "21\n", "output": "42"}, {"input": "5\n", "output": "10\n"}]
    assert verify_stdio_problem(code, tcs, timeout_sec=1.5)
    assert not verify_stdio_problem(code, [{"input": "21\n", "output": "99"}], timeout_sec=1.5)


def test_score_math_and_think_assertion():
    spec = BenchmarkSpec(
        name="aime_24_26",
        kind="math",
        n_samples=2,
        max_new_tokens=64,
        items=[
            {"id": "aime24_0", "prompt": "p", "gold": "42", "subset": "aime24"},
            {"id": "aime25_0", "prompt": "p", "gold": "7", "subset": "aime25"},
        ],
    )
    gens = [
        ["\\boxed{042}", "\\boxed{41}"],
        ["\\boxed{7}", "\\boxed{7}"],
    ]
    res = score_math_generations(spec, gens, assert_no_think=True)
    assert res["per_problem_correct"] == [1, 2]
    assert res["think_token_emissions"] == 0
    assert res["by_subset"]["aime24"]["avg_at_k"] == 0.5
    assert res["by_subset"]["aime25"]["avg_at_k"] == 1.0

    # Violation must raise AssertionError
    with pytest.raises(AssertionError, match="enable_thinking=False violated"):
        score_math_generations(spec, [["<think>hi</think>\\boxed{42}", "\\boxed{42}"], ["\\boxed{7}", "\\boxed{7}"]], assert_no_think=True)


def test_score_code_exec_and_stdio():
    spec_exec = BenchmarkSpec(
        name="humaneval_plus",
        kind="code_exec",
        n_samples=2,
        max_new_tokens=64,
        items=[
            {
                "id": "HE/0",
                "prompt": "",
                "prompt_prefix": "def sq(x):\n",
                "entry_point": "sq",
                "test_code": "assert sq(3) == 9",
            }
        ],
    )
    res_exec = score_code_exec_generations(spec_exec, [["    return x * x\n```", "    return x + 1\n```"]], timeout_sec=1.5)
    assert res_exec["per_problem_correct"] == [1]

    spec_stdio = BenchmarkSpec(
        name="livecodebench",
        kind="code_stdio",
        n_samples=2,
        max_new_tokens=64,
        items=[
            {
                "id": "lcb_0",
                "prompt": "",
                "test_cases": [{"input": "3\n", "output": "6"}],
            }
        ],
    )
    res_stdio = score_code_stdio_generations(
        spec_stdio,
        [["```python\nprint(int(input()) * 2)\n```", "```python\nprint(0)\n```"]],
        timeout_sec=1.5,
    )
    assert res_stdio["per_problem_correct"] == [1]


def test_merge_rank_adapters_single_and_multi(tmp_path: Path):
    torch.manual_seed(0)
    model = nn.Sequential()
    model.add_module("q_proj", nn.Linear(8, 6, bias=False))
    w0 = model.q_proj.weight.data.clone()

    a1 = torch.randn(1, 8)
    b1 = torch.randn(6, 1)
    a2 = torch.randn(2, 8)
    b2 = torch.randn(6, 2)

    p1 = tmp_path / "ad1.pt"
    p2 = tmp_path / "ad2.pt"
    torch.save({"q_proj": {"lora_A": a1, "lora_B": b1}}, p1)
    torch.save({"q_proj": {"lora_A": a2, "lora_B": b2}}, p2)

    n_upd = merge_rank_adapters_into_model(
        model,
        [AdapterSpec.parse(f"{p1}:1.5"), AdapterSpec.parse(f"{p2}:0.5")],
    )
    assert n_upd == 2
    expected = w0 + 1.5 * (b1 @ a1) + 0.5 * (b2 @ a2)
    assert torch.allclose(model.q_proj.weight.data, expected, atol=1e-6)

    # PEFT export for zero-restart vLLM hot-swap must produce the exact same concatenated delta
    peft_dir, eff_rank = export_adapters_as_peft_dir(
        [AdapterSpec.parse(f"{p1}:1.5"), AdapterSpec.parse(f"{p2}:0.5")],
        tmp_path / "peft_out",
    )
    assert eff_rank == 3
    cfg = json.loads((Path(peft_dir) / "adapter_config.json").read_text())
    assert cfg["r"] == 3 and cfg["lora_alpha"] == 3 and cfg["target_modules"] == ["q_proj"]
    sf_path = Path(peft_dir) / "adapter_model.safetensors"
    if sf_path.exists():
        from safetensors.torch import load_file
        peft_sd = load_file(str(sf_path))
    else:
        peft_sd = torch.load(Path(peft_dir) / "adapter_model.bin", weights_only=True)
    a_cat = peft_sd["base_model.model.q_proj.lora_A.weight"].float()
    b_cat = peft_sd["base_model.model.q_proj.lora_B.weight"].float()
    delta_peft = b_cat @ a_cat
    delta_exact = 1.5 * (b1 @ a1) + 0.5 * (b2 @ a2)
    assert torch.allclose(delta_peft, delta_exact, atol=2e-2)


def test_atomic_write_and_presets(tmp_path: Path):
    out = tmp_path / "nested" / "eval.json"
    atomic_write_json(out, {"ok": True})
    assert json.loads(out.read_text()) == {"ok": True}
    assert expand_suites(["core_math", "amc23", "forgetting"]) == [
        "math500",
        "gsm8k",
        "amc23",
        "mmlu_nonmath",
        "arc_challenge",
    ]


def test_sandbox_semantics_unchanged_and_vfork_spawn(monkeypatch):
    """The sandbox must keep its exact semantics while never passing preexec_fn (which forces a
    fork() of the huge evaluator process and stalls vLLM via the mmap lock)."""
    import subprocess as _sp

    seen = {}
    real_popen = _sp.Popen

    def spy(*a, **kw):
        seen.update(kw)
        return real_popen(*a, **kw)

    monkeypatch.setattr(_sp, "Popen", spy)
    ok, out = run_code_test_isolated("assert __name__ == '__main__'\nprint('hi')")
    assert ok and out.strip() == "hi"
    assert seen.get("preexec_fn") is None and seen.get("start_new_session") is True
    # failures / exit codes propagate
    assert not run_code_test_isolated("assert 1 == 2")[0]
    assert not run_code_test_isolated("import sys; sys.exit(3)")[0]
    assert run_code_test_isolated("import sys; sys.exit(0)")[0]
    # stdin is delivered
    ok, out = run_code_test_isolated("print(int(input()) * 2)", stdin_data="21\n")
    assert ok and out.strip() == "42"
    # address-space limit is enforced before test code runs
    assert not run_code_test_isolated("x = bytearray(600 * 1024 * 1024)", mem_limit_mb=256)[0]
    assert run_code_test_isolated("x = bytearray(64 * 1024 * 1024)", mem_limit_mb=1024)[0]
    # CPU-time limit kills a spinning child even with a generous wall-clock timeout
    import time as _t

    t0 = _t.time()
    assert not run_code_test_isolated("while True: pass", timeout_sec=1.0)[0]
    assert _t.time() - t0 < 5.0
    # bootstrap names do not leak into the test's globals
    assert run_code_test_isolated("assert 'cpu' not in globals() and 'runpy' not in globals()")[0]


def test_sandbox_concurrency_never_exceeds_cpu_slots(monkeypatch):
    """Concurrent sandboxed programs are capped (wall-clock timeouts must not depend on load)."""
    import threading as _th

    import src.eval_harness.verifiers as V

    import tempfile as _tf

    monkeypatch.setattr(V, "_SANDBOX_SLOTS", V.SandboxSlots(2, _tf.mkdtemp()))
    live, peak, lock = [0], [0], _th.Lock()
    real_popen = V.subprocess.Popen

    class Spy(real_popen):
        def __init__(self, *a, **kw):
            with lock:
                live[0] += 1
                peak[0] = max(peak[0], live[0])
            super().__init__(*a, **kw)

        def communicate(self, *a, **kw):
            try:
                return super().communicate(*a, **kw)
            finally:
                with lock:
                    live[0] -= 1

    monkeypatch.setattr(V.subprocess, "Popen", Spy)
    monkeypatch.setattr(V, "passes", lambda s, **kw: V.run_code_test_isolated(s, **kw)[0])  # one process per program
    res = V.verify_code_scripts_parallel([f"import time; time.sleep(0.2)  # {i}" for i in range(8)], max_workers=8)
    assert all(res) and peak[0] == 2
    assert V.effective_cpu_count() >= 1


def test_code_verification_dedups_identical_programs_and_preserves_order(monkeypatch):
    import src.eval_harness.verifiers as V

    calls = []
    real = V.passes

    def spy(script, **kw):
        calls.append(script)
        return real(script, **kw)

    monkeypatch.setattr(V, "passes", spy)
    scripts = ["assert True", "assert False", "assert True", "assert 1 == 1", "assert False"]
    assert V.verify_code_scripts_parallel(scripts, max_workers=3) == [True, False, True, True, False]
    assert sorted(calls) == sorted({*scripts})  # each distinct program executed exactly once


def test_stdio_scoring_dedups_per_problem_and_archives_generations(tmp_path, monkeypatch):
    import gzip
    import json as _json

    import src.eval_harness.runner as R
    from src.eval_harness.benchmarks import BenchmarkSpec

    calls = []
    real = R.verify_stdio_problem
    monkeypatch.setattr(R, "verify_stdio_problem", lambda c, t, **kw: (calls.append(c), real(c, t, **kw))[1])
    spec = BenchmarkSpec(name="lcb_toy", kind="code_stdio", n_samples=3, max_new_tokens=64, stop=[], items=[
        {"id": "p0", "prompt": "", "test_cases": [{"input": "2\n", "output": "4"}]},
        {"id": "p1", "prompt": "", "test_cases": [{"input": "3\n", "output": "9"}]},
    ])
    sq = "```python\nn=int(input())\nprint(n*n)\n```"
    dbl = "```python\nn=int(input())\nprint(2*n)\n```"
    gens = [[sq, sq, dbl], [sq, dbl, dbl]]
    res = R.score_code_stdio_generations(spec, gens)
    assert res["per_problem_correct"] == [3, 1]  # 2*2 == 2**2 for p0, so dbl also passes there
    assert len(calls) == 4  # (p0,sq) (p0,dbl) (p1,sq) (p1,dbl)
    monkeypatch.setenv("RLVR_GENERATIONS_DIR", str(tmp_path))
    path = R.save_generations(spec, gens, "model__base__s42_default")
    payload = _json.load(gzip.open(path, "rt"))
    assert payload["generations"] == gens and payload["problem_ids"] == ["p0", "p1"]


def test_sandbox_slots_are_shared_across_processes(tmp_path):
    """A slot held by another process is unavailable here (machine-wide cap)."""
    import subprocess as _sp
    import sys as _sys
    import time as _t

    import src.eval_harness.verifiers as V

    slots = V.SandboxSlots(1, str(tmp_path))
    holder = _sp.Popen([_sys.executable, "-c",
                        "import fcntl,os,time,sys; fd=os.open(sys.argv[1], os.O_CREAT|os.O_RDWR); "
                        "fcntl.flock(fd, fcntl.LOCK_EX); print('held', flush=True); time.sleep(1.0)",
                        slots.paths[0]], stdout=_sp.PIPE, text=True)
    assert holder.stdout.readline().strip() == "held"
    t0 = _t.time()
    fd = slots.acquire()  # must wait for the other process to exit
    waited = _t.time() - t0
    slots.release(fd)
    holder.wait()
    assert waited > 0.5


def test_sandbox_children_run_single_threaded_math_libs():
    """OpenBLAS with one thread per core hangs `import numpy` under RLIMIT_AS on many-core hosts."""
    from src.eval_harness import verifiers as V

    script = "import os\nassert all(os.environ.get(v) == '1' for v in %r)\n" % (V._SANDBOX_THREAD_VARS,)
    assert V.run_code_test_isolated(script, timeout_sec=5)[0]


def test_sandbox_numpy_reference_check_passes():
    pytest.importorskip("numpy")
    from src.eval_harness import verifiers as V

    ok, _ = V.run_code_test_isolated("import numpy as np\nassert np.allclose(np.ones(3).sum(), 3.0)\n", timeout_sec=5)
    assert ok
