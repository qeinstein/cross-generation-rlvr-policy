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

    assert recommend_max_model_len(["math500", "humaneval_plus"], {"math500": 4096}) == 6144
    assert recommend_max_model_len(["humaneval_plus"], {"math500": 4096}) == 2048


def test_gpu_pipeline_eviction_invalidates_fetched_and_olmo_eval_budgets():
    import scripts.gpu_pipeline as gp

    # Verify Step 16 & Step 17 OLMo-3 jobs pass 4096 eval budget while Qwen3-8B Step 17 does not
    jobs = {j.name: j for j in gp.build_jobs()}
    argv_16c = jobs["16_olmo_compile"].argv() if callable(jobs["16_olmo_compile"].argv) else jobs["16_olmo_compile"].argv
    assert "--eval-max-new-tokens" in argv_16c
    assert argv_16c[argv_16c.index("--eval-max-new-tokens") + 1] == "4096"

    argv_16g = jobs["16_grpo_olmo"].argv() if callable(jobs["16_grpo_olmo"].argv) else jobs["16_grpo_olmo"].argv
    assert "--eval-max-new-tokens" in argv_16g
    assert argv_16g[argv_16g.index("--eval-max-new-tokens") + 1] == "4096"

    argv_17o = jobs["17_olmo3_7b"].argv
    assert "--eval-math-max-new-tokens" in argv_17o
    assert argv_17o[argv_17o.index("--eval-math-max-new-tokens") + 1] == "4096"
    assert "--seeds" in argv_17o and "--out-prefix" in argv_17o

    argv_17q = jobs["17_qwen3_8b"].argv
    assert "--eval-math-max-new-tokens" not in argv_17q
    assert "--seeds" in argv_17q and "--out-prefix" in argv_17q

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
    argv_17q = jobs["17_qwen3_8b"].argv
    assert gp.CODER_7_BASE in argv_17q
    assert any("AceCoder-Qwen2.5-Coder-7B-Base-Rule" in x for x in argv_17q)

    # 2. Step 14 hard-math teacher evals & Step 15 compute-budget curves + 14B compile->RELEX
    assert "14c_teacher_hard_math_7b" in jobs
    assert "14c_teacher_hard_math_14b" in jobs
    for name in ("15_grpo_1.7B", "15_grpo_8B", "15_grpo_14B"):
        argv = jobs[name].argv
        assert "--eval-curve" in argv
        assert "--curve-seed" in argv and argv[argv.index("--curve-seed") + 1] == "42"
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
        assert "--reuse-r1-cache" in argv
        assert "--reuse-base-eval-json" in argv
        assert len(jobs[name].requires) == 1
    assert "13_diag_llama31_8b_base" not in jobs
    # Step 15 offline (5 fused) & OPD (5 fused) & Step 18/19 CT-OPD (3 fused) + Step 17/20 base-eval reuse
    for scale in ("0.6B", "1.7B", "1.7B_code_base_v2", "4B", "8B"):
        assert f"15_offline_{scale}" in jobs
        assert f"15_offline_{scale}_s42" not in jobs
        assert "--seeds" in jobs[f"15_offline_{scale}"].argv
        assert f"15_opd_{scale}" in jobs
        assert f"15_direct_opd_{scale}_s42" not in jobs
        assert "--methods" in jobs[f"15_opd_{scale}"].argv and "--seeds" in jobs[f"15_opd_{scale}"].argv
    for ct_job in ("18_ct_opd_llama31_8b", "18_ct_opd_olmo_to_qwen3_8b", "19_ct_opd_qwen35_9b"):
        assert ct_job in jobs and "--seeds" in jobs[ct_job].argv
        assert f"{ct_job}_s42" not in jobs
    assert "--reuse-base-eval-json" in jobs["17_qwen3_8b"].argv
    assert "--reuse-base-eval-json" in jobs["20_sweeps_4B"].argv
    assert "--reuse-base-eval-json" in jobs["20_sweeps_8B"].argv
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
        out = load_unlabeled_code_calibration_prompts(n_prompts=1, seed=42, prompt_mode="base")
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
            "dummy",
            seqs,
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


def test_verifier_audit_fixes_helpers_bigint_halfbrace_and_syntax():
    # Helper functions defined before entry_point (HumanEval/32, 38, 50) must be preserved when model re-emits entry_point
    he_prompt = "import math\n\ndef poly(xs, x):\n    return sum(c * x**i for i, c in enumerate(xs))\n\ndef find_zero(xs):\n    \"\"\"Return root.\"\"\"\n"
    he_completion = "```python\ndef find_zero(xs):\n    return poly(xs, 0.0)\n```"
    out = extract_python_code(he_completion, prompt_prefix=he_prompt, entry_point="find_zero")
    assert "def poly(xs, x):" in out and "def find_zero(xs):" in out

    # Unclosed bare fence after prose containing English "for"/"from"/"if" must extract code, not prose
    prose_fence = "Here is a Python solution for the problem:\n```\ndef foo(x):\n    return x * 2"
    assert extract_python_code(prose_fence) == "def foo(x):\n    return x * 2"

    # Bare example block before ```python block must pick the ```python block
    ex_then_py = "Example:\n```\nInput: 3\nOutput: 6\n```\nSolution:\n```python\ndef solve(x):\n    return x * 2\n```"
    assert extract_python_code(ex_then_py) == "def solve(x):\n    return x * 2\n"

    # Base-mode inline closing fence followed by prose + another block must extract the leading base code
    inline_close = "    return x + 1```\nExplanation:\n```python\nprint(add(1, 2))\n```"
    assert extract_python_code(inline_close) == "    return x + 1"

    # Arbitrary-precision big integers AND >4300-digit degenerate outputs must not collide or raise ValueError
    assert not math_answers_match(str(10**20), str(10**20 + 1), use_sympy=False)
    assert math_answers_match(str(10**20), str(10**20), use_sympy=False)
    assert not math_answers_match("0" * 5000, "1", use_sympy=False)
    assert math_answers_match("0" * 5000, "0", use_sympy=False)
    assert not math_answers_match("1" * 5000, "1" * 4999 + "2", use_sympy=False)
    assert math_answers_match("-" + "9" * 5000, "-" + "9" * 5000, use_sympy=False)

    # Comma-separated lists of tuples/intervals AND thousands-comma vs number lists
    assert math_answers_match("(1, 1/2), (3, 4)", r"(1, \frac{1}{2}), (3, 4)", use_sympy=False)
    assert math_answers_match("[0, 0.5], [2, 3]", r"[0, \frac{1}{2}], [2, 3]", use_sympy=False)
    assert math_answers_match("1,000", "1000", use_sympy=False)
    assert not math_answers_match("1, 123", "1123", use_sympy=False)
    assert math_answers_match("1.0, 123", "1, 123", use_sympy=False)

    # Half-braced \frac1{2} and \frac{1}2 normalization (works both with and without SymPy)
    assert math_answers_match(r"\frac1{2}", "0.5", use_sympy=False)
    assert math_answers_match(r"\frac{1}2", "0.5", use_sympy=False)
    assert math_answers_match(r"\frac1{20}", "0.05", use_sympy=False)
    if HAS_SYMPY:
        assert math_answers_match(r"\frac1{2}", r"\frac{1}{2}", use_sympy=True)
        assert math_answers_match(r"\frac{1}2", r"\frac{1}{2}", use_sympy=True)

    # Fast syntax pre-filter + SandboxSlots in-process semaphore
    assert _verifiers._syntax_valid("def f(x):\n    return x + 1\n")
    assert not _verifiers._syntax_valid("def f(x:\n    return\n")
    slots = _verifiers.SandboxSlots(n=2)
    fd = slots.acquire()
    try:
        assert slots._sem._value == 1  # type: ignore[attr-defined]
    finally:
        slots.release(fd)
    assert slots._sem._value == 2  # type: ignore[attr-defined]


def test_gpu_profile_and_default_recipe_and_pipeline_hardening():
    import ast
    import os
    import scripts.gpu_pipeline as gp

    # 1. Verify default_recipe.py bugfix: compile_fork_default_multiseed uses fork_compile_default (NOT alltok_raw_arm)
    src_dr = (ROOT / "src/compiler/default_recipe.py").read_text(encoding="utf-8")
    tree = ast.parse(src_dr)
    fn_sources = {
        node.name: ast.get_source_segment(src_dr, node) or ""
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }
    assert 'method="fork_compile_default"' in fn_sources["compile_fork_default_multiseed"]
    assert "method=ALLTOK_RAW_ARM" not in fn_sources["compile_fork_default_multiseed"]
    assert "method=ALLTOK_RAW_ARM" in fn_sources["compile_alltok_raw_arm_multiseed"]

    # 2. Verify gpu_profile detects qwen35, unthrottles 80GB limits, and enables 14B sleep mode
    import types
    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    patch_ctx = mock.patch.dict(sys.modules, {"torch": fake_torch}) if not HAS_TORCH else mock.MagicMock()
    with patch_ctx:
        spec = importlib.util.spec_from_file_location("gpu_profile_standalone", ROOT / "src/eval_harness/gpu_profile.py")
        assert spec and spec.loader
        gprof = importlib.util.module_from_spec(spec)
        sys.modules["gpu_profile_standalone"] = gprof
        spec.loader.exec_module(gprof)
    assert gprof.is_hybrid_or_vlm_model("artifacts/checkpoints/online/qwen35_9b_grpo/final")
    p80 = gprof.GPUProfile(
        has_cuda=True, gpu_total_gb=80.0, host_ram_gb=128.0, sm_major=8, sm_minor=0, has_flash_attn=False
    )
    p_h100 = gprof.GPUProfile(
        has_cuda=True, gpu_total_gb=80.0, host_ram_gb=128.0, sm_major=9, sm_minor=0, has_flash_attn=True
    )
    assert gprof.recommend_vllm_limits("Qwen/Qwen3.5-9B-Base", 2048, profile=p80) == (512, 32768)
    assert gprof.recommend_vllm_limits("Qwen/Qwen3-8B-Base", 2048, enable_lora=False, profile=p80) == (1536, 65536)
    assert gprof.recommend_vllm_limits("Qwen/Qwen3-14B-Base", 2048, enable_lora=True, profile=p80) == (512, 32768)
    assert gprof.recommend_vllm_limits("Qwen/Qwen3-14B-Base", 2048, enable_lora=False, profile=p80) == (768, 49152)
    assert gprof.best_kv_cache_dtype("Qwen/Qwen3-8B-Base", profile=p80) == "auto"
    assert gprof.best_kv_cache_dtype("Qwen/Qwen3-8B-Base", profile=p_h100) == "auto"
    assert gprof.best_kv_cache_dtype("Qwen/Qwen3.5-9B-Base", profile=p_h100) == "auto"
    with mock.patch.dict(os.environ, {"RLVR_KV_CACHE_DTYPE": "fp8"}):
        assert gprof.best_kv_cache_dtype("Qwen/Qwen3-8B-Base", profile=p_h100) == "fp8"
        assert gprof.best_kv_cache_dtype("Qwen/Qwen3-8B-Base", profile=p80) == "auto"
        assert gprof.best_kv_cache_dtype("Qwen/Qwen3.5-9B-Base", profile=p_h100) == "auto"
    assert gprof.best_vllm_quantization("Qwen/Qwen3-8B-Base", profile=p_h100) is None
    with mock.patch.dict(os.environ, {"RLVR_VLLM_QUANTIZATION": "fp8"}):
        assert gprof.best_vllm_quantization("Qwen/Qwen3-8B-Base", profile=p_h100) == "fp8"
        assert gprof.best_vllm_quantization("Qwen/Qwen3-8B-Base", profile=p80) is None
        assert gprof.best_vllm_quantization("Qwen/Qwen3.5-9B-Base", profile=p_h100) is None
    ok_14b, util_14b, sleep_14b = gprof.can_colocate_vllm_rollouts_with_sleep("Qwen/Qwen3-14B-Base", 64, profile=p80)
    assert ok_14b and sleep_14b and util_14b >= 0.45

    # Local merged/RELEX directory config.json fallback detects 14B and Qwen3.5 VLM even with opaque dir name
    import json
    import tempfile
    with tempfile.TemporaryDirectory(prefix="vllm_merged_opaque_") as td:
        Path(td, "config.json").write_text(json.dumps({"hidden_size": 5120, "num_hidden_layers": 40}), encoding="utf-8")
        assert gprof.is_14b_plus_model(td)
        assert not gprof.is_mid_7b_9b_model(td)
        Path(td, "config.json").write_text(json.dumps({"model_type": "qwen3_5", "vision_config": {}}), encoding="utf-8")
        assert gprof.is_hybrid_or_vlm_model(td)

    # 3. Verify gpu_pipeline backup ignores ct_r1/ct_r2/pool caches and sharding preserves ALL dependencies (N=2,3,4)
    src_gp = (ROOT / "scripts/gpu_pipeline.py").read_text(encoding="utf-8")
    for pat in ('"**/ct_r1_*"', '"**/ct_r2_*"', '"**/pool_*"'):
        assert pat in src_gp, f"Missing backup ignore pattern {pat}"
    jobs = gp.build_jobs()
    job_names = {j.name for j in jobs}
    for expected_fused in ("15_grpo_8B", "15_grpo_14B", "16_grpo_olmo", "18_grpo_llama31_8b", "19_grpo_qwen35_9b"):
        assert expected_fused in job_names, f"Missing fused GRPO job {expected_fused}"
    assert not any("_grpo_" in nm and nm.endswith("_s42") for nm in job_names), "Legacy per-seed GRPO jobs should be fused"
    with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2,3"}):
        assert gp.detect_visible_gpu_ids("auto") == ["2", "3"]
        assert gp.detect_visible_gpu_ids("1") == ["2"]
    all_producers = {o: j.name for j in jobs for o in j.outputs}
    for n_shards in (2, 3, 4):
        shards = [gp.partition_jobs_by_shard(jobs, k, n_shards) for k in range(1, n_shards + 1)]
        assert sum(len(sh) for sh in shards) == len(jobs)
        seen = set()
        for sh in shards:
            shard_names = {j.name for j in sh}
            assert seen.isdisjoint(shard_names)
            seen |= shard_names
            for j in sh:
                for req in j.requires:
                    if req in all_producers:
                        assert all_producers[req] in shard_names, (
                            f"N={n_shards}: {j.name} separated from producer {all_producers[req]} for {req}"
                        )

    # 4. Verify run_offline_baselines appends compute ledger BEFORE vLLM eval and _move_optimizer_state skips "step"
    src_ob = (ROOT / "scripts/run_offline_baselines.py").read_text(encoding="utf-8")
    assert src_ob.index("trackers_sft[s].append_ledger(") < src_ob.index("evaluate_variants_single_vllm_session(")
    for rel in ("scripts/run_online_baselines.py", "scripts/run_online_ct_opd.py"):
        src_on = (ROOT / rel).read_text(encoding="utf-8")
        assert 'if k == "step":' in src_on, f"{rel} must skip AdamW state['step'] in _move_optimizer_state"


def test_torch_relex_inplace_matches_state_dict_and_runner_helpers():
    if not HAS_TORCH:
        return
    import torch
    import torch.nn as nn
    from src.compiler.rank_adapter import attach_rank_adapters, unwrap_rank_adapters_no_merge
    from src.online.relex import extrapolate_relex_lora_inplace, extrapolate_relex_lora_into_base_sd

    torch.manual_seed(0)

    class _Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(16, 16, bias=False)
            self.v_proj = nn.Linear(16, 16, bias=False)

    m = _Toy().to(torch.bfloat16)
    base_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    ads = attach_rank_adapters(m, rank=4, target_suffixes=("q_proj", "v_proj"))
    snaps = []
    for step in range(1, 6):
        snap = {}
        for name, ad in ads.items():
            with torch.no_grad():
                ad.lora_A.normal_(0.0, 0.05)
                ad.lora_B.normal_(0.0, 0.05)
            snap[name] = {"lora_A": ad.lora_A.detach().cpu().to(torch.bfloat16).clone(),
                          "lora_B": ad.lora_B.detach().cpu().to(torch.bfloat16).clone(),
                          "scale": ad.scale}
        snaps.append((step, snap))

    ref_sd, ref_stats = extrapolate_relex_lora_into_base_sd(base_sd, snaps, target_step=20, out_dtype=torch.bfloat16)
    unwrap_rank_adapters_no_merge(m)
    inp_stats = extrapolate_relex_lora_inplace(m, snaps, target_step=20)
    assert ref_stats["n_tensors_extrapolated"] == inp_stats["n_tensors_extrapolated"] == 2
    for k, ref_v in ref_sd.items():
        assert torch.equal(m.state_dict()[k].cpu(), ref_v), f"Mismatch on {k}"

    if HAS_NUMPY:
        from src.eval_harness.benchmarks import BenchmarkSpec
        from src.eval_harness.runner import _ljf_suite_sort_key, _snap_vllm_lora_rank, recommend_max_model_len
        assert _snap_vllm_lora_rank(65) == 128
        assert _snap_vllm_lora_rank(64) == 64
        assert recommend_max_model_len(["humaneval_plus", "livecodebench"]) >= 3072
        sp_aime = BenchmarkSpec(name="aime_24_26", kind="math", items=[], n_samples=8, max_new_tokens=4096)
        sp_gsm = BenchmarkSpec(name="gsm8k", kind="math", items=[], n_samples=4, max_new_tokens=4096)
        assert _ljf_suite_sort_key(sp_aime) > _ljf_suite_sort_key(sp_gsm)


if __name__ == "__main__":
    test_extract_python_code_unclosed_fences_and_base_closing_fence()
    test_math_verifier_large_integers_and_unbracketed_lists()
    test_runner_per_suite_max_new_tokens_override()
    test_gpu_pipeline_eviction_invalidates_fetched_and_olmo_eval_budgets()
    test_locked_reviewer_hardening_jobs_in_gpu_pipeline()
    test_code_calibration_loader_filters_mbpp_task_ids()
    test_oov_tokens_masked_not_replaced_with_eos()
    test_verifier_audit_fixes_helpers_bigint_halfbrace_and_syntax()
    test_gpu_profile_and_default_recipe_and_pipeline_hardening()
    test_torch_relex_inplace_matches_state_dict_and_runner_helpers()
    print("ALL AUDIT REGRESSION TESTS PASSED")
