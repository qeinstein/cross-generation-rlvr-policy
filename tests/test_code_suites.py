"""Code problems under protocol v2, and the prompt OLMo's RL model was trained with."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
sys.path[:0] = [str(Path(__file__).resolve().parent.parent / "scripts")]

import analyze_v2 as az  # noqa: E402
import step1_teacher_eval_audit as audit  # noqa: E402
from src.eval_harness import code_suites as cs  # noqa: E402
from src.eval_harness.benchmarks import format_humaneval_prompt, format_livecodebench_prompt, format_mbpp_prompt  # noqa: E402

STUB = 'import math\n\ndef area(r):\n    """Area. >>> area(1)\n    """\n'


def message(f, *a):
    return f(*a, prompt_mode="instruct", tokenizer=cs._Message)


def test_completion_prompts():
    assert cs.completion(message(format_humaneval_prompt, STUB)) == STUB
    assert cs.completion(message(format_mbpp_prompt, "Add two\n\nTask: numbers.", "assert add(1, 2) == 3")) == (
        '"""\nAdd two\n\nTask: numbers.\nassert add(1, 2) == 3\n"""\n')
    m = message(format_livecodebench_prompt, "Read n. Print n.")
    assert cs.completion(m) == m + "\n\n```python\n"


def test_prompt_and_stops_reach_the_audit_helpers():
    m = message(format_humaneval_prompt, STUB)
    assert audit.build_prompt(m, "code_chat").endswith("```<|im_end|>\n<|im_start|>assistant\n")
    assert audit.build_prompt(m, "code_completion") == STUB
    assert audit.stop_rules("code_chat") == {"stop_token_ids": audit.CHATML_STOP_IDS}
    assert "\ndef " in audit.stop_rules("code_completion", suite="humaneval")["stop"]
    # an MBPP answer starts with imports and helpers, so a new definition must not end it
    for suite in ("mbpp", "code_dev"):
        assert not {"\ndef ", "\nimport ", "\nfrom "} & set(audit.stop_rules("code_completion", suite=suite)["stop"])
    # a program that reads input prints and may have a main guard
    assert audit.stop_rules("code_completion", suite="lcb") == {"stop": ["\n```"], "stop_token_ids": audit.CHATML_STOP_IDS}


def test_grading_runs_the_code(monkeypatch):
    he = {"id": "a", "kind": "code_exec", "prompt_prefix": STUB, "entry_point": "area",
          "test_code": "def check(f):\n    assert abs(f(1) - 3.14159) < 1e-3\n\ncheck(area)\n"}
    io = {"id": "b", "kind": "code_stdio", "test_cases": [{"input": "3\n", "output": "6"}, {"input": "4\n", "output": "8"}]}
    monkeypatch.setattr(cs, "_load", lambda suite: (he,) if suite == "humaneval" else (io,))

    def rows(i, *texts):
        return [{"id": i, "samples": [{"text": t} for t in texts]}]

    assert cs.grade("humaneval", "", rows(
        "a", "    return math.pi * r ** 2\n", "    pass\n",
        "Here:\n```python\ndef area(r):\n    return math.pi * r * r\n```\nDone.")) == [[1, 0, 1]]
    good = "def area(r):\n    return math.pi * r * r\n"
    # correct answers however the block is opened, and with a test runner of their own at the end
    assert cs.grade("humaneval", "code_chat", rows(
        "a", f"Here is the solution inside a ```python``` block:\n```python\n{good}```", f"The code: ```python\n{good}```",
        f"```python3\n{good}```", f"``` python\n{good}```\nUsage:\n```python\narea(2)\n```",
        f"```python\n{good}import unittest\nunittest.main()\n```", f"```python\n{good}if __name__ == '__main__':\n    input()\n```",
    )) == [[1] * 6]
    # wrong answers that end the program before or during the tests
    bad = "def area(r):\n    return 0\n"
    assert cs.grade("humaneval", "code_chat", rows(
        "a", f"```python\n{bad}exit()\n```", f"```python\n{bad}import sys\nsys.exit(0)\n```",
        f"```python\n{bad}import unittest\nunittest.main()\n```", "```python\ndef area(r):\n    exit()\n```")) == [[0] * 4]
    assert cs.grade("lcb", "", rows("b", "print(2 * int(input()))\n", "print(6)\n")) == [[1, 0]]


def test_real_problem_sets():
    pytest.importorskip("datasets")
    try:
        dev = cs.load_suite("code_dev")
        cal = {s: cs.calibration_problems(s, 256) for s in (42, 123, 456)}
        tests = {s: cs.load_suite(s) for s in ("humaneval", "mbpp")}
    except Exception as exc:  # no network
        pytest.skip(str(exc)[:80])
    assert len(dev) > 200 and len({p["id"] for p in dev}) == len(dev)
    assert all(len({p["problem"] for p in c}) == 256 for c in cal.values())
    assert all(sum(p["problem"].startswith(cs.HEADER) for p in c) == 128 for c in cal.values())
    pools = [{p["problem"] for p in x} for x in (dev, *tests.values())]
    pools.append({p["problem"] for c in cal.values() for p in c})
    for i, a in enumerate(pools):
        for b in pools[:i]:
            assert not a & b
    # MBPP's own reference solutions pass the held-out tests
    from datasets import load_dataset

    solution = {f"mbpp_{r['task_id']}": r["code"] for r in load_dataset(
        "google-research-datasets/mbpp", "full", split="test")}
    ok = cs.grade("code_dev", "", [{"id": p["id"], "samples": [{"text": solution[p["id"]]}]} for p in dev])
    assert sum(x[0] for x in ok) >= 0.97 * len(dev)


@pytest.mark.parametrize("text,right", [
    ("So it is 5.\n\nAnswer: 5", 1), ("Answer: 4\nWait.\nAnswer: $5$", 1), ("**Answer:** $5", 1), ("Answer: \\(5\\).", 1),
    ("Answer: 5 cm", 1), ("Answer: The answer is 5", 1), ("Answer: $5$ (five)", 1), ("Answer: \\[5\\]", 1),
    ("so \\boxed{4}?\nAnswer: 5", 1), ("Answer: \\boxed{5}", 1), ("Answer: 6 or 5", 0),
    ("Answer: 6", 0), ("the result is \\boxed{5}", 1), ("the answer is 5.", 1)])
def test_olmo_answers(text, right):
    assert az.grade(text, "5", "olmo") == right


def test_olmo_prompt_is_the_published_template():
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer

    for repo, style in (("allenai/Olmo-3-7B-RL-Zero-Math", "olmo"),
                        ("TIGER-Lab/AceCoder-Qwen2.5-Coder-7B-Ins-Rule", "code_chat")):
        try:
            tok = AutoTokenizer.from_pretrained(repo)
        except Exception as exc:  # no network
            pytest.skip(str(exc)[:80])
        want = tok.apply_chat_template([{"role": "user", "content": "1+1?"}], tokenize=False, add_generation_prompt=True)
        assert audit.build_prompt("1+1?", style) == want


def test_best_reads_only_complete_held_out_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(audit, "OUT_DIR", tmp_path)
    monkeypatch.setattr(cs, "_load", lambda suite: ({"id": "a", "kind": "code_exec", "prompt_prefix": "", "entry_point": None,
                                                     "test_code": "assert ok"},))
    for name, right in (("code_chat__T0.7__s42__lam1", 2), ("code_completion__T1.0__s42__lam1", 3),
                        ("code_chat__T1.0__s42__lam1__n2__first60", 4)):
        audit.write_generations(tmp_path / "generations" / f"rast_code_1.7b__code_dev__{name}.json.gz", {
            "stage": "code_dev", "prompt": name.split("__")[0], "max_tokens": 4096,
            "rows": [{"id": "a", "gold": "", "samples": [
                {"text": f"ok = {i < right}", "finish": "stop"} for i in range(4)]}]})
    monkeypatch.setattr(sys, "argv", ["x", "best", "--spec", "rast_code_1.7b", "--suite", "code_dev"])
    az.main()
    assert capsys.readouterr().out.strip() == "code_completion:1.0"
