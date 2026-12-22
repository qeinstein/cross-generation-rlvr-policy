"""Code problems for protocol v2 (plan step 18): prompts, held-out set, calibration prompts and grading.

A problem is stored as the user message a chat model gets ("code_chat"). `completion` turns the same message into the
standard prompt for base models ("code_completion"): the bare function header for HumanEval+, and EvalPlus's docstring
format for MBPP+. The older plain prompt is not used: after "Return only valid Python code" Qwen3-1.7B-Base mostly wrote
placeholders ("# your code here", "pass") instead of solutions.

The held-out problems are the MBPP test problems that are not in MBPP+. Calibration prompts come from MBPP train and
validation and from an instruction set, so the two never overlap.
"""

from __future__ import annotations

import contextlib
import re
import sys
from functools import lru_cache

SUITES = {"code_dev": None, "humaneval": "humaneval_plus", "mbpp": "mbpp_plus", "lcb": "livecodebench"}
STYLES = ("code_chat", "code_completion")
# Qwen2.5's own chat template with its default system message, which is also the teacher's.
CHAT = ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n{input}<|im_end|>\n<|im_start|>assistant\n")
# EvalPlus's stop strings for direct completion.
STOPS = ["\nif __name__", "\ndef main(", "\nprint(", "\n```"]
# Seconds for all tests of one answer. HumanEval+'s own solutions need up to 15 on a busy machine; the older 3 failed them.
EXEC_SECONDS, STDIO_SECONDS = 25.0, 6.0  # LiveCodeBench allows 6 per test
SUITE_STOPS = {"humaneval": ["\ndef ", "\nclass ", "\nimport ", "\nfrom ", "\nassert "], "lcb": ["\n```"]}
MBPP_STOPS = ['\n"""', "\nassert"]

HEADER = "Complete the following Python function. Return only valid Python code inside a ```python``` block.\n\n```python\n"
TASK = "Write a Python function to solve the following task. Return only valid Python code inside a ```python``` block.\n"


class _Message:
    """Stands in for a tokenizer, so that the benchmark loaders return the bare user message."""

    @staticmethod
    def apply_chat_template(messages, **_):
        return messages[0]["content"]


def completion(message: str) -> str:
    if message.startswith(HEADER):
        return message[len(HEADER):].removesuffix("\n```")
    m = re.fullmatch(re.escape(TASK) + r"Your code must pass: (.*?)\n\nTask: (.*)", message, re.S)
    if m:
        return f'"""\n{m.group(2).strip()}\n{m.group(1).strip()}\n"""\n'
    return f"{message}\n\n```python\n"


def build_prompt(message: str, style: str) -> str:
    return CHAT.format(input=message) if style == "code_chat" else completion(message)


def stop_strings(suite: str) -> list[str]:
    if suite == "lcb":  # whole programs: prints and a main guard are part of the answer
        return SUITE_STOPS["lcb"]
    return STOPS + SUITE_STOPS.get(suite, MBPP_STOPS)


@lru_cache(None)
def _load(suite: str) -> tuple[dict, ...]:
    """Every problem with its tests."""
    from src.eval_harness.benchmarks import format_mbpp_prompt, load_benchmark

    if SUITES[suite]:
        spec = load_benchmark(SUITES[suite], prompt_mode="instruct", tokenizer=_Message)
        return tuple({**it, "kind": spec.kind} for it in spec.items)
    from datasets import load_dataset

    def norm(s: str) -> str:
        return re.sub(r"\W+", " ", s.lower()).strip()

    plus = load_dataset("evalplus/mbppplus", split="test")
    banned_ids = {int(re.search(r"\d+", str(r["task_id"])).group()) for r in plus}
    seen = {norm(r["prompt"]) for r in plus}
    for split in ("train", "validation"):  # these may be calibration prompts
        seen |= {norm(r["text"]) for r in load_dataset("google-research-datasets/mbpp", "full", split=split)}
    items = []
    for r in load_dataset("google-research-datasets/mbpp", "full", split="test"):
        if r["task_id"] in banned_ids or norm(r["text"]) in seen:
            continue
        seen.add(norm(r["text"]))
        items.append({"id": f"mbpp_{r['task_id']}", "kind": "code_exec", "prompt_prefix": "", "entry_point": None,
                      "prompt": format_mbpp_prompt(r["text"].strip(), r["test_list"][0], prompt_mode="instruct",
                                                   tokenizer=_Message),
                      "test_code": "\n".join([r["test_setup_code"] or "", *r["test_list"]])})
    return tuple(items)


def load_suite(suite: str) -> list[dict]:
    """Problems without their tests, which are large and are looked up again for grading."""
    return [{"id": it["id"], "problem": it["prompt"], "gold": "", "level": 0} for it in _load(suite)]


def _words(message: str) -> frozenset[str]:
    """The words of the task itself, without the wrapper text."""
    body = message[len(HEADER):] if message.startswith(HEADER) else message.split("\n\nTask: ", 1)[-1]
    doc = re.search(r'(\"\"\"|\'\'\')(.*?)\1', body, re.S) if message.startswith(HEADER) else None
    text = re.sub(r"^\s*>>>.*$", "", doc.group(2) if doc else body, flags=re.M).lower()
    return frozenset(re.findall(r"[a-z]+|\d+", text)) - FILLER


FILLER = frozenset("a an the to of in for from and or is that which write create function python program given using by "
                   "return returns with it its be as on this".split())


def calibration_problems(seed: int, n: int) -> list[dict]:
    """Half function headers, half task descriptions, all without solutions. Disjoint from every suite above, and
    without near-copies of them (tasks that share at least two thirds of their words)."""
    from src.compiler.offline_compiler import load_unlabeled_code_calibration_prompts

    known = [w for s in ("code_dev", "humaneval", "mbpp") for w in {_words(it["prompt"]) for it in _load(s)} if w]
    pools: dict[bool, list[dict]] = {True: [], False: []}
    for i, p in enumerate(load_unlabeled_code_calibration_prompts(2 * n, seed=seed, prompt_mode="base")):
        p = p.replace("Return only valid Python code.", "Return only valid Python code inside a ```python``` block.", 1)
        p = p + "\n```" if p.startswith(HEADER) else p.removesuffix("\n\n```python\n")
        assert p.startswith((HEADER, TASK))
        w = _words(p)
        if w and max(len(w & k) / len(w | k) for k in known) < 2 / 3:
            pools[p.startswith(HEADER)].append({"id": f"code_calibration_s{seed}_{i}", "problem": p})
    assert min(map(len, pools.values())) >= n // 2
    return [p for pair in zip(pools[False][: n // 2], pools[True][: n // 2]) for p in pair]


def answer_code(text: str, style: str) -> str:
    """In a chat answer, the first Python block, wherever its fence opens. The harness's extractor misses fences that
    follow words on the same line and ```python3."""
    if style == "code_chat":
        m = re.search(r"```[ \t]*(?:python3?|py)[ \t]*\r?\n(.*?)(?:```|\Z)", text, re.S | re.I)
        if m:
            return m.group(1)
    return text


def test_program(code: str, tests: str) -> str:
    """Runs the answer, then the tests. An answer that ends the program early (exit(), unittest.main()) is still
    tested; the tests themselves may not end it."""
    try:
        compile(code, "answer", "exec")
    except (SyntaxError, ValueError):
        return "raise SystemExit(1)\n"
    return (f'__name__ = "answer"\ntry:\n    exec(compile({code!r}, "answer", "exec"), globals())\n'
            f'except SystemExit:\n    pass\n__name__ = "__main__"\n'
            f'try:\n    exec(compile({tests!r}, "tests", "exec"), globals())\n'
            f'except SystemExit:\n    raise RuntimeError("the answer ended the program")\n')


test_program.__test__ = False  # not a pytest test


def grade(suite: str, style: str, rows: list[dict]) -> list[list[int]]:
    """1 for every answer that passes all tests. Runs model-written code in the harness's sandbox."""
    from src.eval_harness.benchmarks import BenchmarkSpec
    from src.eval_harness.runner import score_code_stdio_generations
    from src.eval_harness.verifiers import extract_python_code, verify_code_scripts_parallel

    problems = {it["id"]: it for it in _load(suite)}
    flat = [(problems[r["id"]], answer_code(s["text"], style)) for r in rows for s in r["samples"]]
    with contextlib.redirect_stdout(sys.stderr):  # callers read stdout
        if flat[0][0]["kind"] == "code_exec":
            ok = verify_code_scripts_parallel(
                [test_program(extract_python_code(t, prompt_prefix=it["prompt_prefix"], entry_point=it["entry_point"]),
                              it["test_code"]) for it, t in flat], timeout_sec=EXEC_SECONDS, progress_label=suite)
        else:  # one "problem" per answer: this scorer only reports counts per problem
            spec = BenchmarkSpec(name=suite, kind="code_stdio", n_samples=1, max_new_tokens=0, items=[it for it, _ in flat])
            ok = score_code_stdio_generations(spec, [[t] for _, t in flat], timeout_sec=STDIO_SECONDS)["per_problem_correct"]
    it = iter(ok)
    return [[int(next(it)) for _ in r["samples"]] for r in rows]
