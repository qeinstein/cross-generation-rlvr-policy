"""CPU regression tests for engineering, verifier, accounting, and pipeline fixes."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_SYMPY = importlib.util.find_spec("sympy") is not None


def _load_verifiers():
    if HAS_NUMPY:
        from src.eval_harness import verifiers
        return verifiers
    spec = importlib.util.spec_from_file_location("verifiers_standalone", ROOT / "src/eval_harness/verifiers.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_verifiers = _load_verifiers()
_numbers_equal = _verifiers._numbers_equal
extract_python_code = _verifiers.extract_python_code
math_answers_match = _verifiers.math_answers_match


def test_extract_python_code_unclosed_fences_and_base_closing_fence():
    # Truncated instruct completion with unclosed ```python fence must preserve code, not prose
    truncated_inst = "Here is the solution:\n```python\ndef add(a, b):\n    return a + b"
    assert extract_python_code(truncated_inst) == "def add(a, b):\n    return a + b"

    # Truncated untagged opening fence at start
    truncated_bare = "```\ndef mul(a, b):\n    return a * b"
    assert extract_python_code(truncated_bare) == "def mul(a, b):\n    return a * b"

    # Closed fence still extracts inner code
    closed = "Sure!\n```py\ndef sub(a, b):\n    return a - b\n```\nDone."
    assert extract_python_code(closed) == "def sub(a, b):\n    return a - b\n"

    # Base-mode completion that started inside prompt's ```python\n and closed with ```
    base_closed = "    return x + 1\n```\nExtra trailing prose"
    assert extract_python_code(base_closed) == "    return x + 1\n"


def test_math_verifier_large_integers_and_unbracketed_lists():
    assert not _numbers_equal(10000.0, 10001.0)
    assert not math_answers_match("10000", "10001", use_sympy=False)
    assert math_answers_match("10000", "10000", use_sympy=False)
    assert not _numbers_equal(0.00001, 0.00009)
    assert math_answers_match("0.5, 2", "0.5, 2.0", use_sympy=False)
    assert not math_answers_match("0.5, 2", "0.5, 3", use_sympy=False)
    assert math_answers_match("1e-5", "0.00001", use_sympy=False)

    if HAS_SYMPY:
        assert not math_answers_match("10000", "10001", use_sympy=True)
        assert math_answers_match("0.5, 2", r"\frac{1}{2}, 2", use_sympy=True)
        assert math_answers_match(r"\frac12", "0.5", use_sympy=True)
        assert math_answers_match(r"\sqrt2", r"\sqrt{2}", use_sympy=True)
        assert math_answers_match("1e-5", "0.00001", use_sympy=True)


def test_runner_per_suite_max_new_tokens_override():
    if not HAS_NUMPY or not HAS_TORCH:
        return
    from src.eval_harness.runner import _resolve_suite_max_new_tokens, recommend_max_model_len

    assert _resolve_suite_max_new_tokens(None, "math500") is None
    assert _resolve_suite_max_new_tokens(4096, "math500") == 4096
    assert _resolve_suite_max_new_tokens({"math500": 4096}, "math500") == 4096
    assert _resolve_suite_max_new_tokens({"math500": 4096}, "humaneval_plus") is None

    assert recommend_max_model_len(["math500", "humaneval_plus"], {"math500": 4096}) == 4096 + 1536
    assert recommend_max_model_len(["humaneval_plus"], {"math500": 4096}) == 2048


def test_gpu_pipeline_eviction_invalidates_fetched_and_olmo_eval_budgets():
    import scripts.gpu_pipeline as gp

    # Verify Step 16 & Step 17 OLMo-3 jobs pass 4096 eval budget while Qwen3-8B Step 17 does not
    jobs = {j.name: j for j in gp.build_jobs()}
    argv_16c = jobs["16_olmo_compile"].argv() if callable(jobs["16_olmo_compile"].argv) else jobs["16_olmo_compile"].argv
    assert "--eval-max-new-tokens" in argv_16c
    assert argv_16c[argv_16c.index("--eval-max-new-tokens") + 1] == "4096"

    argv_16g = jobs["16_grpo_olmo_s42"].argv() if callable(jobs["16_grpo_olmo_s42"].argv) else jobs["16_grpo_olmo_s42"].argv
    assert "--eval-max-new-tokens" in argv_16g
    assert argv_16g[argv_16g.index("--eval-max-new-tokens") + 1] == "4096"

    argv_17o = jobs["17_olmo3_7b_s42"].argv
    assert "--eval-math-max-new-tokens" in argv_17o
    assert argv_17o[argv_17o.index("--eval-math-max-new-tokens") + 1] == "4096"

    argv_17q = jobs["17_qwen3_8b_s42"].argv
    assert "--eval-math-max-new-tokens" not in argv_17q

    # Verify Pipeline._ensure_models removes evicted repos from self.fetched
    j1 = gp.Job("j1", 1, ["echo"], lambda: False, [("org/model_a", None)])
    j2 = gp.Job("j2", 2, ["echo"], lambda: False, [("org/model_b", None)])
    pipe = gp.Pipeline([j1, j2], stall_minutes=60.0, backup=False)
    pipe.fetched.add(("org/model_a", None))
    pipe.cur = 1
    with mock.patch.object(gp, "evict_for", return_value={"org/model_a"}), mock.patch.object(gp, "fetch_model"):
        pipe._ensure_models(1)
    assert ("org/model_a", None) not in pipe.fetched
    assert ("org/model_b", None) in pipe.fetched


def test_locked_reviewer_hardening_jobs_in_gpu_pipeline():
    import scripts.gpu_pipeline as gp

    jobs = {j.name: j for j in gp.build_jobs()}

    # 1. Code pillar v2 uses Base->Base AceCoder-Base; Step 17 qwen3_8b also uses AceCoder-Base
    argv_13d2 = jobs["13d_code_base_v2"].argv
    assert gp.CODER_7_BASE in argv_13d2
    assert any("AceCoder-Qwen2.5-Coder-7B-Base-Rule" in x for x in argv_13d2)
    assert "13e_code_inst_v2" in jobs
    assert "13f_code_step0_base_v2" in jobs
    argv_17q = jobs["17_qwen3_8b_s42"].argv
    assert gp.CODER_7_BASE in argv_17q
    assert any("AceCoder-Qwen2.5-Coder-7B-Base-Rule" in x for x in argv_17q)

    # 2. Step 14 hard-math teacher evals & Step 15 compute-budget curves + 14B compile->RELEX
    assert "14c_teacher_hard_math_7b" in jobs
    assert "14c_teacher_hard_math_14b" in jobs
    for name in ("15_grpo_1.7B_s42", "15_grpo_8B_s42", "15_grpo_14B_s42"):
        argv = jobs[name].argv
        assert "--eval-curve" in argv
        idx = argv.index("--curve-steps")
        assert argv[idx + 1 : idx + 4] == ["10", "20", "40"]
    assert "15_compile_relex_14B_s42" in jobs
    assert "--eval-curve" in jobs["15_compile_relex_14B_s42"].argv()

    # 3. Step 16 Option 1 (no direct_opd / s2d_opd on 6.4% S1 teacher)
    assert "16_direct_opd_olmo_s42" not in jobs
    assert "16_s2d_opd_olmo_s42" not in jobs

    # 4. Steps 18-19 AllTok cross-tokenizer ablations + Step 21 AllTok-raw forgetting comparison
    for name in ("18_ct_alltok_llama31_8b_s42", "19_ct_alltok_qwen35_9b_s42"):
        argv = jobs[name].argv
        assert "--fork-frac" in argv and argv[argv.index("--fork-frac") + 1] == "1.0"
        assert "--no-round2" in argv
    argv_21 = jobs["21_forgetting_8B"].argv
    assert "--alltok-adapters" in argv_21
    assert any("alltok_raw_8b_s42.pt" in x for x in argv_21)


def test_code_calibration_loader_filters_mbpp_task_ids():
    if not HAS_TORCH:
        return
    import datasets
    from src.compiler.offline_compiler import load_unlabeled_code_calibration_prompts

    fake_mbppplus = [{"task_id": "Mbpp/511", "prompt": "Sanitized rephrased prompt", "entry_point": "fn511"}]
    fake_heplus = []
    fake_mbpp_train = [
        {"task_id": 511, "text": "Original unsanitized wording of task 511", "test_list": ["assert fn511() == 1"]},
        {"task_id": 9999, "text": "Truly disjoint task 9999", "test_list": ["assert fn9999() == 1"]},
    ]

    def _fake_load(repo, *args, **kwargs):
        if repo == "evalplus/mbppplus":
            return fake_mbppplus
        if repo == "evalplus/humanevalplus":
            return fake_heplus
        if repo == "google-research-datasets/mbpp":
            return fake_mbpp_train if kwargs.get("split") == "train" else []
        return []

    with mock.patch.object(datasets, "load_dataset", side_effect=_fake_load):
        out = load_unlabeled_code_calibration_prompts(n_prompts=10, seed=42, prompt_mode="base")
    assert len(out) == 1
    assert "Truly disjoint task 9999" in out[0]
    assert "task 511" not in out[0]


def test_oov_tokens_masked_not_replaced_with_eos():
    if not HAS_TORCH:
        return
    import torch
    import torch.nn as nn
    from src.compiler import offline_compiler as oc

    captured = {}

    class _DummyBackbone(nn.Module):
        def forward(self, input_ids, attention_mask):
            captured["input_ids"] = input_ids.clone()
            captured["attention_mask"] = attention_mask.clone()

            class _Out:
                last_hidden_state = torch.zeros(input_ids.shape[0], input_ids.shape[1], 4)

            return _Out()

    class _DummyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _DummyBackbone()
            self.lm_head = nn.Linear(4, 100)

    seqs = [
        {
            "ids": torch.tensor([10, 105, 106, 20, 21], dtype=torch.long),  # 105, 106 >= shared_vocab=100
            "p_len": 3,
            "g_len": 2,
            "top_idx": torch.tensor([[1, 2], [3, 4]], dtype=torch.long),
        }
    ]
    with mock.patch.object(oc, "load_text_causal_lm", return_value=_DummyLM()):
        oc.cache_teacher_at_topidx_batched(
            seqs,
            "dummy",
            key="lp_m1_base",
            shared_vocab=100,
            eos_token_id=99,
            pad_token_id=0,
            device="cpu",
        )
    # OOV positions 1 and 2 must be masked out (attention_mask == 0) and NOT overwritten with eos_token_id=99
    assert captured["attention_mask"][0].tolist() == [1, 0, 0, 1, 1]
    assert captured["input_ids"][0, 1].item() != 99
    assert captured["input_ids"][0, 2].item() != 99


if __name__ == "__main__":
    test_extract_python_code_unclosed_fences_and_base_closing_fence()
    test_math_verifier_large_integers_and_unbracketed_lists()
    test_runner_per_suite_max_new_tokens_override()
    test_gpu_pipeline_eviction_invalidates_fetched_and_olmo_eval_budgets()
    test_locked_reviewer_hardening_jobs_in_gpu_pipeline()
    test_code_calibration_loader_filters_mbpp_task_ids()
    test_oov_tokens_masked_not_replaced_with_eos()
    print("ALL AUDIT REGRESSION TESTS PASSED")
