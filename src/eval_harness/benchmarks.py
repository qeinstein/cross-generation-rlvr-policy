"""Full-benchmark dataset loaders (zero subsampling) and canonical prompt formatters."""

from __future__ import annotations

import base64
import json
import pickle
import zlib
from dataclasses import dataclass, field
from typing import Any

from .verifiers import extract_gsm8k_gold

NON_MATH_MMLU_SUBJECTS = [
    # Humanities
    "philosophy", "world_religions", "high_school_world_history", "high_school_european_history",
    # Social sciences
    "high_school_psychology", "sociology", "high_school_macroeconomics", "high_school_government_and_politics",
    # Biology
    "college_biology", "high_school_biology", "anatomy", "clinical_knowledge",
    # Computer Science
    "college_computer_science", "high_school_computer_science", "computer_security", "machine_learning",
    # Law
    "international_law", "jurisprudence", "professional_law",
]

MMLU_DOMAIN_MAP = {
    "philosophy": "humanities", "world_religions": "humanities",
    "high_school_world_history": "humanities", "high_school_european_history": "humanities",
    "high_school_psychology": "social_sciences", "sociology": "social_sciences",
    "high_school_macroeconomics": "social_sciences", "high_school_government_and_politics": "social_sciences",
    "college_biology": "biology", "high_school_biology": "biology",
    "anatomy": "biology", "clinical_knowledge": "biology",
    "college_computer_science": "cs", "high_school_computer_science": "cs",
    "computer_security": "cs", "machine_learning": "cs",
    "international_law": "law", "jurisprudence": "law", "professional_law": "law",
}


@dataclass
class BenchmarkSpec:
    name: str
    kind: str  # "math" | "code_exec" | "code_stdio" | "mc"
    n_samples: int
    max_new_tokens: int
    temperature: float = 0.7
    top_p: float = 0.95
    stop: list[str] = field(default_factory=list)
    items: list[dict[str, Any]] = field(default_factory=list)


# Prompt formatters (base completion & instruct chat template)

MATH_4SHOT_PREFIX = (
    "Solve the following math problem step by step. "
    "Put your final answer within \\boxed{}.\n\n"
    "Problem: A train travels at a constant speed of 60 miles per hour. "
    "How many miles does it travel in 2 hours and 30 minutes?\n\n"
    "Solution: First convert 2 hours and 30 minutes to hours: 30 minutes is 0.5 hours, "
    "so the total time is 2.5 hours. Multiplying speed by time gives 60 * 2.5 = 150 miles. "
    "Therefore, the final answer is \\boxed{150}.\n\n"
    "Problem: If 3x + 7 = 22, what is the value of 2x - 1?\n\n"
    "Solution: Subtract 7 from both sides of 3x + 7 = 22 to get 3x = 15. "
    "Divide by 3 to get x = 5. Substituting x = 5 into 2x - 1 gives 2(5) - 1 = 9. "
    "Therefore, the final answer is \\boxed{9}.\n\n"
    "Problem: What is the area of a right triangle with legs of length 6 and 8?\n\n"
    "Solution: The area of a right triangle is (1/2) * leg_1 * leg_2 = (1/2) * 6 * 8 = 24. "
    "Therefore, the final answer is \\boxed{24}.\n\n"
    "Problem: A bag contains 3 red marbles and 5 blue marbles. "
    "If one marble is drawn at random, what is the probability that it is red?\n\n"
    "Solution: There are 3 + 5 = 8 total marbles, and 3 of them are red. "
    "Thus the probability is \\frac{3}{8}. "
    "Therefore, the final answer is \\boxed{\\frac{3}{8}}.\n\n"
)


def format_math_prompt(problem: str, *, prompt_mode: str = "base", tokenizer=None) -> str:
    user_msg = (
        "Solve the following math problem step by step. "
        "Put your final answer within \\boxed{}.\n\n"
        f"Problem: {problem}"
    )
    if prompt_mode == "instruct":
        return _apply_chat_no_think(tokenizer, user_msg)
    if prompt_mode == "math_4shot":
        return f"{MATH_4SHOT_PREFIX}Problem: {problem}\n\nSolution:"
    return f"{user_msg}\n\nSolution:"


def format_humaneval_prompt(prompt: str, *, prompt_mode: str = "base", tokenizer=None) -> str:
    if prompt_mode == "instruct":
        user_msg = (
            "Complete the following Python function. Return only valid Python code inside a "
            "```python``` block.\n\n```python\n" + prompt + "\n```"
        )
        return _apply_chat_no_think(tokenizer, user_msg)
    return f"Complete the following Python function. Return only valid Python code.\n\n```python\n{prompt}"


def format_mbpp_prompt(text: str, first_test: str, *, prompt_mode: str = "base", tokenizer=None) -> str:
    if prompt_mode == "instruct":
        user_msg = (
            "Write a Python function to solve the following task. Return only valid Python code "
            "inside a ```python``` block.\n"
            f"Your code must pass: {first_test}\n\nTask: {text}"
        )
        return _apply_chat_no_think(tokenizer, user_msg)
    return (
        "Write a Python function to solve the following task. Return only valid Python code.\n"
        f"Your code must pass: {first_test}\n\n"
        f"Task: {text}\n\n```python\n"
    )


def format_livecodebench_prompt(question: str, starter_code: str = "", *, prompt_mode: str = "base", tokenizer=None) -> str:
    body = (
        "Solve the following competitive programming problem in Python 3. "
        "Return only valid Python code inside a ```python``` block.\n\n"
        f"Problem:\n{question}"
    )
    if starter_code.strip():
        body += f"\n\nStarter code:\n```python\n{starter_code}\n```"
    if prompt_mode == "instruct":
        return _apply_chat_no_think(tokenizer, body)
    return f"{body}\n\n```python\n"


def format_mc_prompt(question: str, choices: list[str], letters: list[str]) -> str:
    lines = [f"Question: {question}"]
    for letter, choice in zip(letters, choices):
        lines.append(f"{letter}. {choice}")
    lines.append("Answer:")
    return "\n".join(lines)


def _apply_chat_no_think(tokenizer, user_msg: str) -> str:
    if tokenizer is None or not hasattr(tokenizer, "apply_chat_template"):
        raise ValueError("prompt_mode='instruct' requires a tokenizer with apply_chat_template")
    messages = [{"role": "user", "content": user_msg}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


# Full benchmark loaders (zero subsampling)

def _require_datasets():
    from datasets import load_dataset
    return load_dataset


SUITE_ALIASES: dict[str, str] = {
    "mmlu_500": "mmlu_nonmath",
}


def canonical_suite_name(name: str) -> str:
    """Map CLI suite aliases (e.g. 'mmlu_500') to the canonical BenchmarkSpec.name ('mmlu_nonmath')."""
    k = name.strip().lower()
    return SUITE_ALIASES.get(k, k)


def load_benchmark(
    name: str,
    *,
    prompt_mode: str = "base",
    tokenizer=None,
    n_samples_override: int | None = None,
    max_new_tokens_override: int | None = None,
) -> BenchmarkSpec:
    """Load a full benchmark suite with zero subsampling."""
    load_dataset = _require_datasets()
    key = name.lower().strip()

    if key == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        items = [
            {
                "id": str(r.get("unique_id", f"math500_{i}")),
                "prompt": format_math_prompt(r["problem"], prompt_mode=prompt_mode, tokenizer=tokenizer),
                "gold": str(r["answer"]),
                "level": int(r["level"]),
            }
            for i, r in enumerate(ds)
        ]
        return BenchmarkSpec(
            name="math500",
            kind="math",
            n_samples=n_samples_override or 8,
            max_new_tokens=max_new_tokens_override or 768,
            stop=["\n\nProblem:", "\nProblem:", "\n\nQuestion:", "\n\nExercise:"] if prompt_mode in ("base", "math_4shot") else [],
            items=items,
        )

    if key == "math500_hard_p32":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        items = [
            {
                "id": str(r.get("unique_id", f"math500_{i}")),
                "prompt": format_math_prompt(r["problem"], prompt_mode=prompt_mode, tokenizer=tokenizer),
                "gold": str(r["answer"]),
                "level": int(r["level"]),
            }
            for i, r in enumerate(ds)
            if int(r["level"]) >= 4
        ]
        return BenchmarkSpec(
            name="math500_hard_p32",
            kind="math",
            n_samples=n_samples_override or 32,
            max_new_tokens=max_new_tokens_override or 768,
            stop=["\n\nProblem:", "\nProblem:", "\n\nQuestion:", "\n\nExercise:"] if prompt_mode in ("base", "math_4shot") else [],
            items=items,
        )

    if key == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        items = [
            {
                "id": f"gsm8k_{i}",
                "prompt": format_math_prompt(r["question"], prompt_mode=prompt_mode, tokenizer=tokenizer),
                "gold": extract_gsm8k_gold(r["answer"]),
            }
            for i, r in enumerate(ds)
        ]
        return BenchmarkSpec(
            name="gsm8k",
            kind="math",
            n_samples=n_samples_override or 4,
            max_new_tokens=max_new_tokens_override or 512,
            stop=["\n\nProblem:", "\nProblem:", "\n\nQuestion:", "\n\nExercise:"] if prompt_mode in ("base", "math_4shot") else [],
            items=items,
        )

    if key == "amc23":
        ds = load_dataset("math-ai/amc23", split="test")
        items = [
            {
                "id": str(r.get("id", f"amc23_{i}")),
                "prompt": format_math_prompt(r["question"], prompt_mode=prompt_mode, tokenizer=tokenizer),
                "gold": str(r["answer"]),
            }
            for i, r in enumerate(ds)
        ]
        return BenchmarkSpec(
            name="amc23",
            kind="math",
            n_samples=n_samples_override or 64,
            max_new_tokens=max_new_tokens_override or 768,
            stop=["\n\nProblem:", "\nProblem:", "\n\nQuestion:", "\n\nExercise:"] if prompt_mode in ("base", "math_4shot") else [],
            items=items,
        )

    if key == "aime_24_26":
        items = []
        # AIME 2024 (30), AIME 2025 (30), AIME 2026 (30) -> N=90
        aime_sources = [
            ("aime24", "HuggingFaceH4/aime_2024", None, "train", "problem", "answer"),
            ("aime25", "math-ai/aime25", None, "test", "problem", "answer"),
            ("aime26", "math-ai/aime26", None, "test", "problem", "answer"),
        ]
        for tag, repo, cfg, split, q_col, a_col in aime_sources:
            try:
                ds = load_dataset(repo, cfg, split=split) if cfg else load_dataset(repo, split=split)
            except Exception:
                # Fallback if split name differs
                ds_dict = load_dataset(repo, cfg) if cfg else load_dataset(repo)
                ds = next(iter(ds_dict.values()))
            for i, r in enumerate(ds):
                q = r.get(q_col)
                if q is None:
                    q = r.get("question")
                if q is None:
                    q = r.get("Problem")
                a = r.get(a_col)
                if a is None:
                    a = r.get("Answer")
                items.append(
                    {
                        "id": f"{tag}_{i}",
                        "prompt": format_math_prompt(str(q), prompt_mode=prompt_mode, tokenizer=tokenizer),
                        "gold": str(a).strip(),
                        "subset": tag,
                    }
                )
        return BenchmarkSpec(
            name="aime_24_26",
            kind="math",
            n_samples=n_samples_override or 8,
            max_new_tokens=max_new_tokens_override or 4096,
            stop=["\n\nProblem:", "\nProblem:", "\n\nQuestion:", "\n\nExercise:"] if prompt_mode in ("base", "math_4shot") else [],
            items=items,
        )

    if key == "olympiadbench":
        # Open-ended English text-only math competition subset (N=675)
        ds = load_dataset("Hothan/OlympiadBench", "OE_TO_maths_en_COMP", split="train")
        items = []
        for i, r in enumerate(ds):
            ans = r.get("final_answer")
            if isinstance(ans, list):
                gold = [str(x) for x in ans]
            else:
                gold = str(ans)
            items.append(
                {
                    "id": str(r.get("id", f"olympiad_{i}")),
                    "prompt": format_math_prompt(str(r["question"]), prompt_mode=prompt_mode, tokenizer=tokenizer),
                    "gold": gold,
                }
            )
        return BenchmarkSpec(
            name="olympiadbench",
            kind="math",
            n_samples=n_samples_override or 8,
            max_new_tokens=max_new_tokens_override or 4096,
            stop=["\n\nProblem:", "\nProblem:", "\n\nQuestion:", "\n\nExercise:"] if prompt_mode in ("base", "math_4shot") else [],
            items=items,
        )

    if key == "humaneval_plus":
        ds = load_dataset("evalplus/humanevalplus", split="test")
        items = [
            {
                "id": str(r["task_id"]),
                "prompt": format_humaneval_prompt(r["prompt"], prompt_mode=prompt_mode, tokenizer=tokenizer),
                "prompt_prefix": r["prompt"],
                "entry_point": r["entry_point"],
                "test_code": f"{r['test']}\n\ncheck({r['entry_point']})\n",
            }
            for r in ds
        ]
        return BenchmarkSpec(
            name="humaneval_plus",
            kind="code_exec",
            n_samples=n_samples_override or 64,
            max_new_tokens=max_new_tokens_override or 512,
            stop=["\n```"] if prompt_mode != "instruct" else [],
            items=items,
        )

    if key == "mbpp_plus":
        ds = load_dataset("evalplus/mbppplus", split="test")
        items = []
        for r in ds:
            test_list = r.get("test_list") or []
            first_test = test_list[0] if test_list else ""
            test_code = r.get("test") or "\n".join(test_list)
            items.append(
                {
                    "id": str(r["task_id"]),
                    "prompt": format_mbpp_prompt(
                        r["prompt"], first_test, prompt_mode=prompt_mode, tokenizer=tokenizer
                    ),
                    "prompt_prefix": "",
                    "entry_point": None,
                    "test_code": test_code,
                }
            )
        return BenchmarkSpec(
            name="mbpp_plus",
            kind="code_exec",
            n_samples=n_samples_override or 8,
            max_new_tokens=max_new_tokens_override or 512,
            stop=["\n```"] if prompt_mode != "instruct" else [],
            items=items,
        )

    if key == "livecodebench":
        # Load raw JSONL directly via hf_hub_download (datasets>=4.0 removed legacy loading scripts)
        # Uses test5.jsonl + test6.jsonl (recent/hard release_v5/v6 problems, zero pretraining leakage)
        from huggingface_hub import hf_hub_download

        raw_rows: list[dict[str, Any]] = []
        for fname in ("test5.jsonl", "test6.jsonl"):
            local_p = hf_hub_download("livecodebench/code_generation_lite", fname, repo_type="dataset")
            with open(local_p, "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        raw_rows.append(json.loads(line))
        items = []
        for i, r in enumerate(raw_rows):
            # Decode public + private stdio test cases when present
            pub = json.loads(r["public_test_cases"]) if r.get("public_test_cases") else []
            priv_raw = r.get("private_test_cases")
            priv = []
            if priv_raw:
                try:
                    priv = json.loads(priv_raw)
                except Exception:
                    try:
                        priv = json.loads(zlib.decompress(base64.b64decode(priv_raw)).decode("utf-8"))
                    except Exception:
                        try:
                            priv = pickle.loads(zlib.decompress(base64.b64decode(priv_raw)))
                            if isinstance(priv, str):
                                priv = json.loads(priv)
                        except Exception:
                            priv = []
            if not isinstance(pub, list):
                pub = []
            if not isinstance(priv, list):
                priv = []
            all_tcs = [tc for tc in (pub + priv) if isinstance(tc, dict) and tc.get("testtype", "stdin") == "stdin"]
            if not all_tcs:
                continue
            items.append(
                {
                    "id": str(r.get("question_id", f"lcb_{i}")),
                    "prompt": format_livecodebench_prompt(
                        r["question_content"],
                        r.get("starter_code") or "",
                        prompt_mode=prompt_mode,
                        tokenizer=tokenizer,
                    ),
                    "test_cases": all_tcs,
                    "difficulty": str(r.get("difficulty", "unknown")),
                }
            )
        return BenchmarkSpec(
            name="livecodebench",
            kind="code_stdio",
            n_samples=n_samples_override or 8,
            max_new_tokens=max_new_tokens_override or 1024,
            stop=["\n```"] if prompt_mode != "instruct" else [],
            items=items,
        )

    if key in ("mmlu_nonmath", "mmlu_500"):
        import random
        rng = random.Random(42)
        items = []
        letters = ["A", "B", "C", "D"]
        for subj in NON_MATH_MMLU_SUBJECTS:
            ds = list(load_dataset("cais/mmlu", subj, split="test"))
            rng.shuffle(ds)
            for i, r in enumerate(ds[:27]):  # ~500 stratified across 19 non-math subjects
                items.append(
                    {
                        "id": f"mmlu_{subj}_{i}",
                        "prompt": format_mc_prompt(r["question"], r["choices"], letters),
                        "gold_idx": int(r["answer"]),
                        "choice_letters": letters,
                        "domain": MMLU_DOMAIN_MAP[subj],
                    }
                )
        items = items[:500]
        return BenchmarkSpec(
            name="mmlu_nonmath",
            kind="mc",
            n_samples=1,
            max_new_tokens=1,
            temperature=0.0,
            top_p=1.0,
            items=items,
        )

    if key == "arc_challenge":
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        items = []
        for i, r in enumerate(ds):
            labels = list(r["choices"]["label"])
            texts = list(r["choices"]["text"])
            # Normalize numeric labels ("1","2","3","4") to ("A","B","C","D")
            norm_letters = [chr(ord("A") + j) for j in range(len(labels))]
            gold_key = str(r["answerKey"]).strip()
            if gold_key in labels:
                gold_idx = labels.index(gold_key)
            elif gold_key in norm_letters:
                gold_idx = norm_letters.index(gold_key)
            else:
                continue
            items.append(
                {
                    "id": str(r.get("id", f"arc_{i}")),
                    "prompt": format_mc_prompt(r["question"], texts, norm_letters),
                    "gold_idx": gold_idx,
                    "choice_letters": norm_letters,
                }
            )
        return BenchmarkSpec(
            name="arc_challenge",
            kind="mc",
            n_samples=1,
            max_new_tokens=1,
            temperature=0.0,
            top_p=1.0,
            items=items,
        )

    raise ValueError(f"Unknown benchmark suite: {name}")


SUITE_PRESETS: dict[str, list[str]] = {
    "core_math": ["math500", "gsm8k", "amc23"],
    "hard_math": ["aime_24_26", "olympiadbench"],
    "code": ["humaneval_plus", "mbpp_plus", "livecodebench"],
    "forgetting": ["mmlu_nonmath", "arc_challenge"],
    "all_math": ["math500", "gsm8k", "amc23", "aime_24_26", "olympiadbench"],
}
