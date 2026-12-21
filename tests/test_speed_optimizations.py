"""Unit tests for hardware-aware speed optimizations (GPU profiler, early-stop criteria, PEFT export)."""

from __future__ import annotations

import json
import torch
import torch.nn as nn

from src.compiler.rank_adapter import RankKLinear
from src.eval_harness.gpu_profile import (
    GPUProfile,
    best_kv_cache_dtype,
    can_colocate_vllm_rollouts,
    is_14b_plus_model,
    is_mid_7b_9b_model,
    recommend_compile_limits,
    recommend_vllm_limits,
)
from src.online.vllm_rollout import BatchStopStringsCriteria, _export_live_lora_to_peft_dir


def test_gpu_profile_40gb_vs_80gb_limits():
    prof_40 = GPUProfile(has_cuda=True, gpu_total_gb=39.5, host_ram_gb=83.0, sm_major=8, sm_minor=0, has_flash_attn=True)
    prof_80_a100 = GPUProfile(has_cuda=True, gpu_total_gb=79.2, host_ram_gb=128.0, sm_major=8, sm_minor=0, has_flash_attn=True)
    prof_80_h100 = GPUProfile(has_cuda=True, gpu_total_gb=79.2, host_ram_gb=128.0, sm_major=9, sm_minor=0, has_flash_attn=True)

    assert prof_40.is_40gb_or_less and not prof_40.is_80gb_class and not prof_40.supports_fp8_kv
    assert prof_80_a100.is_80gb_class and not prof_80_a100.supports_fp8_kv
    assert prof_80_h100.is_80gb_class and prof_80_h100.supports_fp8_kv

    # Strict regex model-size classification ("1.7B" must NOT match "7B"!)
    assert not is_mid_7b_9b_model("Qwen/Qwen3-1.7B-Base")
    assert not is_mid_7b_9b_model("Qwen/Qwen3-0.6B-Base")
    assert is_mid_7b_9b_model("Qwen/Qwen3-8B-Base")
    assert is_mid_7b_9b_model("allenai/Olmo-3-1025-7B")
    assert is_14b_plus_model("Qwen/Qwen3-14B-Base")
    assert not is_14b_plus_model("Qwen/Qwen3-4B-Base")

    # Exact bf16 parity by default across A100 & H100
    assert best_kv_cache_dtype("Qwen/Qwen3-14B-Base", "auto", profile=prof_80_h100) == "auto"

    # 14B vLLM limits: tight on 40GB, full-throttle on 80GB
    assert recommend_vllm_limits("Qwen/Qwen3-14B-Base", 5632, profile=prof_40) == (32, 4096)
    assert recommend_vllm_limits("Qwen/Qwen3-14B-Base", 2048, profile=prof_40) == (64, 4096)
    assert recommend_vllm_limits("Qwen/Qwen3-14B-Base", 6144, enable_lora=False, profile=prof_80_h100) == (384, 16384)
    assert recommend_vllm_limits("Qwen/Qwen3-14B-Base", 2048, enable_lora=True, profile=prof_80_h100) == (256, 16384)

    # Compile limits scale cleanly from 40GB -> 80GB without overriding explicit smaller cache_bs
    lim_40 = recommend_compile_limits(
        "Qwen/Qwen2.5-14B", "Qwen/Qwen3-14B-Base", requested_micro_bs=16, requested_cache_bs=24, requested_grad_ckpt=False, profile=prof_40
    )
    lim_80 = recommend_compile_limits(
        "Qwen/Qwen2.5-14B", "Qwen/Qwen3-14B-Base", requested_micro_bs=16, requested_cache_bs=24, requested_grad_ckpt=False, profile=prof_80_h100
    )
    lim_80_small = recommend_compile_limits(
        "Qwen/Qwen2.5-7B", "Qwen/Qwen3-8B-Base", requested_micro_bs=8, requested_cache_bs=6, requested_grad_ckpt=False, profile=prof_80_h100
    )
    assert lim_40["micro_bs"] == 2 and lim_40["cache_bs_m2"] == 8 and lim_40["grad_ckpt"] is True
    assert lim_80["micro_bs"] == 8 and lim_80["cache_bs_m2"] == 24 and lim_80["grad_ckpt"] is True
    assert lim_80_small["cache_bs_m2"] == 24

    from src.eval_harness.gpu_profile import can_keep_student_on_gpu_during_teacher

    assert not can_keep_student_on_gpu_during_teacher("Qwen/Qwen2.5-14B", "Qwen/Qwen3-8B-Base", profile=prof_40)
    assert not can_keep_student_on_gpu_during_teacher("Qwen/Qwen2.5-14B", "Qwen/Qwen3-14B-Base", profile=prof_80_h100)
    assert can_keep_student_on_gpu_during_teacher("Qwen/Qwen2.5-14B", "Qwen/Qwen3-8B-Base", profile=prof_80_h100)

    # Colocated vLLM rollouts: off on 40GB-8B (non-sleep) / 14B / Qwen3.5 / full-param; ON for <=8B LoRA on 80GB
    assert can_colocate_vllm_rollouts("Qwen/Qwen3-8B-Base", 64, profile=prof_40) == (False, 0.0)
    assert can_colocate_vllm_rollouts("Qwen/Qwen3-14B-Base", 64, profile=prof_80_h100) == (False, 0.0)
    assert can_colocate_vllm_rollouts("Qwen/Qwen3.5-9B-Base", 64, profile=prof_80_h100) == (False, 0.0)
    assert can_colocate_vllm_rollouts("Qwen/Qwen3-8B-Base", 0, profile=prof_80_h100) == (False, 0.0)
    assert can_colocate_vllm_rollouts("Qwen/Qwen3-8B-Base", 64, has_teachers_in_vram=True, profile=prof_80_h100) == (False, 0.0)
    assert can_colocate_vllm_rollouts("Qwen/Qwen3-8B-Base", 64, has_teachers_in_vram=False, profile=prof_80_h100) == (True, 0.35)
    assert can_colocate_vllm_rollouts("Qwen/Qwen3-1.7B-Base", 64, has_teachers_in_vram=True, profile=prof_80_h100) == (True, 0.25)

    # 24GB L4 & 40GB A100 colocated vLLM rollouts + sleep-mode tiers
    from src.eval_harness.gpu_profile import can_colocate_vllm_rollouts_with_sleep

    prof_24 = GPUProfile(has_cuda=True, gpu_total_gb=22.5, host_ram_gb=52.0, sm_major=8, sm_minor=9, has_flash_attn=False)
    assert can_colocate_vllm_rollouts_with_sleep("Qwen/Qwen3-0.6B-Base", 64, profile=prof_24) == (True, 0.30, False)
    assert can_colocate_vllm_rollouts_with_sleep("Qwen/Qwen3-1.7B-Base", 64, profile=prof_24) == (True, 0.30, False)
    assert can_colocate_vllm_rollouts_with_sleep("Qwen/Qwen3-4B-Base", 64, profile=prof_24) == (True, 0.72, True)
    assert can_colocate_vllm_rollouts_with_sleep("Qwen/Qwen3-8B-Base", 64, profile=prof_24) == (False, 0.0, False)
    assert can_colocate_vllm_rollouts_with_sleep("Qwen/Qwen3-4B-Base", 64, profile=prof_40) == (True, 0.35, False)
    assert can_colocate_vllm_rollouts_with_sleep("Qwen/Qwen3-8B-Base", 64, profile=prof_40) == (True, 0.62, True)
    assert can_colocate_vllm_rollouts_with_sleep("Qwen/Qwen3-14B-Base", 64, profile=prof_80_h100) == (True, 0.65, True)

    # L4 unthrottled vLLM limits & suite alias canonicalization
    assert recommend_vllm_limits("Qwen/Qwen3-0.6B-Base", 4096, profile=prof_24) == (384, 8192)
    assert recommend_vllm_limits("Qwen/Qwen3-1.7B-Base", 4096, profile=prof_24) == (320, 8192)
    assert recommend_vllm_limits("Qwen/Qwen2.5-7B-Instruct", 4096, profile=prof_24) == (96, 4096)
    from src.eval_harness.benchmarks import canonical_suite_name

    assert canonical_suite_name("mmlu_500") == "mmlu_nonmath"
    assert canonical_suite_name("math500") == "math500"


def test_batch_stop_strings_criteria_per_row_cadence():
    class _FakeTok:
        vocab = {1: "a", 2: "b", 3: "\n\nProblem:", 9: "<eos>"}

        def decode(self, ids, skip_special_tokens=True):
            return "".join(self.vocab.get(int(i), "x") for i in ids)

    crit = BatchStopStringsCriteria(_FakeTok(), ["\n\nProblem:"], prompt_len=2, eos_token_id=[9, 10], check_every=4)

    # Not at cadence multiple (gen_len=3) -> [False, False]
    ids_3 = torch.tensor([[1, 1, 3, 1, 1], [1, 1, 9, 1, 1]])
    assert crit(ids_3, None).tolist() == [False, False]

    # At cadence multiple (gen_len=4), row 0 stopped, row 1 still active -> [True, False]
    ids_4_partial = torch.tensor([[1, 1, 1, 3, 1, 1], [1, 1, 1, 2, 1, 2]])
    assert crit(ids_4_partial, None).tolist() == [True, False]

    # At cadence multiple (gen_len=8), row 0 stays True and row 1 hits EOS -> [True, True]
    ids_8_done = torch.tensor([[1, 1, 1, 3, 1, 1, 1, 1, 1, 1], [1, 1, 1, 2, 1, 2, 1, 9, 1, 1]])
    assert crit(ids_8_done, None).tolist() == [True, True]


def test_direct_in_memory_peft_export(tmp_path):
    base_lin = nn.Linear(16, 8, bias=False)
    ad = RankKLinear(base_lin, rank=4)
    with torch.no_grad():
        ad.lora_A.fill_(0.5)
        ad.lora_B.fill_(2.0)
        ad.scale = 0.5
    out = _export_live_lora_to_peft_dir({"model.layers.0.self_attn.q_proj": ad}, tmp_path / "peft")
    cfg = json.loads((tmp_path / "peft" / "adapter_config.json").read_text())
    assert cfg["r"] == 4 and cfg["target_modules"] == ["q_proj"]
    from safetensors.torch import load_file

    st = load_file(str(tmp_path / "peft" / "adapter_model.safetensors"))
    assert "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight" in st
    assert torch.allclose(st["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"].float(), torch.ones((8, 4)))


def test_chunked_chosen_logprob_exact_forward_and_backward():
    from src.compiler.offline_compiler import _ChunkedChosenLogProbFn

    torch.manual_seed(0)
    for use_bias in (False, True):
        h1 = torch.randn(37, 24, dtype=torch.float32, requires_grad=True)
        h2 = h1.detach().clone().requires_grad_(True)
        w = torch.randn(64, 24, dtype=torch.float32)
        b = torch.randn(64, dtype=torch.float32) if use_bias else None
        t = torch.randint(0, 64, (37,))
        weights_loss = torch.randn(37)

        # Reference naive full-vocab log_softmax
        lg = torch.nn.functional.linear(h1, w, b)
        lp_ref = torch.nn.functional.log_softmax(lg, dim=-1).gather(-1, t.unsqueeze(-1)).squeeze(-1)
        (lp_ref * weights_loss).sum().backward()

        # Chunked autograd function (chunk_size=7 to exercise uneven tail)
        lp_fast = _ChunkedChosenLogProbFn.apply(h2, t, w, b, 7)
        (lp_fast * weights_loss).sum().backward()

        assert torch.allclose(lp_fast, lp_ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(h2.grad, h1.grad, atol=1e-5, rtol=1e-5)


def test_ljf_interleaved_multi_lora_scatter_exact(monkeypatch):
    import sys
    import types
    from src.eval_harness.benchmarks import BenchmarkSpec
    from src.eval_harness.runner import VLLMEvaluator

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.SamplingParams = lambda **kw: kw  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    class _FakeCand:
        def __init__(self, text):
            self.text = text
            self.token_ids = [1, 2, 3]

    class _FakeOut:
        def __init__(self, text):
            self.outputs = [_FakeCand(text)]

    class _FakeLLM:
        def __init__(self):
            self.seen_prompts = []

        def generate(self, prompts, sps, lora_request=None, use_tqdm=True):
            self.seen_prompts = list(prompts)
            return [_FakeOut(f"{p}|{lr}") for p, lr in zip(prompts, lora_request)]

    ev = object.__new__(VLLMEvaluator)
    ev.llm = _FakeLLM()
    ev.seed = 42

    short_spec = BenchmarkSpec(
        name="short_suite", kind="math", n_samples=1, max_new_tokens=512,
        items=[{"id": "s0", "prompt": "S0"}, {"id": "s1", "prompt": "S1"}],
    )
    long_spec = BenchmarkSpec(
        name="long_suite", kind="math", n_samples=1, max_new_tokens=4096,
        items=[{"id": "l0", "prompt": "L0"}, {"id": "l1", "prompt": "L1"}],
    )
    by_var, _ = ev.generate_multi_lora_chunk(
        [short_spec, long_spec],
        [("v1", "LORA1", 42), ("v2", "LORA2", 123)],
    )
    # Longest-job-first AND adapter-grouped per suite to minimize Punica multi-LoRA fragmentation
    assert ev.llm.seen_prompts == ["L0", "L1", "L0", "L1", "S0", "S1", "S0", "S1"]
    assert by_var["v1"]["long_suite"][0] == [["L0|LORA1"], ["L1|LORA1"]]
    assert by_var["v2"]["long_suite"][0] == [["L0|LORA2"], ["L1|LORA2"]]
    assert by_var["v1"]["short_suite"][0] == [["S0|LORA1"], ["S1|LORA1"]]
    assert by_var["v2"]["short_suite"][0] == [["S0|LORA2"], ["S1|LORA2"]]


def test_compute_tracker_stage_seconds_property():
    from src.eval_harness.accounting import ComputeTracker

    tr = ComputeTracker(run_id="t1", scale="1.7B", method="test")
    tr.record_stage("prefix_gen", 12.5)
    tr.record_stage("logit_cache", 7.5)
    assert tr.stage_seconds["prefix_gen"] == 12.5
    assert tr.stage_seconds["logit_cache"] == 7.5


class _CharTok:
    """Toy tokenizer: one token per character (id = ord(ch)); id 0 is a special token."""

    eos_token_id = 0

    def decode(self, ids, skip_special_tokens=True):
        ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        return "".join(chr(i) for i in ids if not (skip_special_tokens and i == 0))


def _ids(text):
    return [ord(c) for c in text]


def test_peft_export_reproduces_rank_adapter_forward(tmp_path):
    from safetensors.torch import load_file

    torch.manual_seed(0)
    ad = RankKLinear(nn.Linear(16, 8, bias=False), rank=4)
    with torch.no_grad():
        ad.lora_A.normal_()
        ad.lora_B.normal_()
    ad.scale = 0.7
    _export_live_lora_to_peft_dir({"model.layers.0.mlp.up_proj": ad}, tmp_path / "peft")
    cfg = json.loads((tmp_path / "peft" / "adapter_config.json").read_text())
    st = load_file(str(tmp_path / "peft" / "adapter_model.safetensors"))
    a = st["base_model.model.model.layers.0.mlp.up_proj.lora_A.weight"].float()
    b = st["base_model.model.model.layers.0.mlp.up_proj.lora_B.weight"].float()

    x = torch.randn(5, 16)
    peft_out = ad.base(x) + (x @ a.T @ b.T) * (cfg["lora_alpha"] / cfg["r"])  # PEFT/vLLM LoRA formula
    with torch.no_grad():
        ours = ad(x)
    assert torch.allclose(peft_out, ours, atol=2e-2, rtol=2e-2)  # bf16 export tolerance


def test_truncate_at_stop_strings_matches_hf_rule():
    from src.online.vllm_rollout import truncate_at_stop_strings

    tok = _CharTok()
    ids = torch.tensor(_ids("x = \\boxed{4}\n\nProblem: next"))
    g_len, text = truncate_at_stop_strings(tok, ids, ["\n\nProblem:", "\nProblem:"])
    assert text == "x = \\boxed{4}" and g_len == len("x = \\boxed{4}")
    g_len2, text2 = truncate_at_stop_strings(tok, torch.tensor(_ids("no stop here")), ["\n\nProblem:"])
    assert (g_len2, text2) == (len("no stop here"), "no stop here")
    # The script-level name used by HF rollout paths is the same function
    from scripts.run_online_baselines import _truncate_at_stop_strings

    assert _truncate_at_stop_strings is truncate_at_stop_strings


def test_vllm_rollouts_drop_stop_string_tokens(monkeypatch):
    import sys
    import types

    from src.online.vllm_rollout import ColocatedVLLMRolloutEngine

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.SamplingParams = lambda **kw: kw  # type: ignore[attr-defined]
    fake_lora = types.ModuleType("vllm.lora.request")
    fake_lora.LoRARequest = lambda *a: a  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.lora", types.ModuleType("vllm.lora"))
    monkeypatch.setitem(sys.modules, "vllm.lora.request", fake_lora)

    class _Cand:
        def __init__(self, gen_text, shown_text):
            self.token_ids = _ids(gen_text)
            self.text = shown_text

    class _Out:
        def __init__(self, prompt, cands):
            self.prompt_token_ids = _ids(prompt)
            self.outputs = cands

    class _LLM:
        def generate(self, prompts, sp, lora_request=None, use_tqdm=False):
            # vLLM keeps the stop-string tokens in token_ids but strips them from text
            return [
                _Out(
                    prompts[0],
                    [_Cand("ans \\boxed{2}\n\nProblem:", "ans \\boxed{2}"), _Cand("ends cleanly", "ends cleanly")],
                )
            ]

    eng = object.__new__(ColocatedVLLMRolloutEngine)
    eng.llm = _LLM()
    eng.tokenizer = _CharTok()
    eng.max_prompt_len = 64
    eng._step_counter = 0
    eng._prev_step_dir = None
    monkeypatch.setattr("src.online.vllm_rollout._export_live_lora_to_peft_dir", lambda ads, d: str(d))
    import tempfile
    from pathlib import Path

    eng._tmp_root = Path(tempfile.mkdtemp())
    rolls = eng.generate_rollouts(["Q: "], {}, group_size=2, stop_strings=["\n\nProblem:", "\nProblem:"])
    assert [r["text"] for r in rolls] == ["ans \\boxed{2}", "ends cleanly"]
    assert rolls[0]["g_len"] == len("ans \\boxed{2}") and rolls[1]["g_len"] == len("ends cleanly")
    assert rolls[0]["ids"].tolist() == _ids("Q: ans \\boxed{2}")


def test_grouped_prefix_generation_fuses_groups_with_per_request_seed_and_lora(monkeypatch):
    import sys
    import types

    from src.compiler import offline_compiler as oc

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    calls = []

    class _Out:
        def __init__(self, prompt, gen_ids):
            self.prompt_token_ids = _ids(prompt)
            self.outputs = [types.SimpleNamespace(token_ids=gen_ids)]

    class _LLM:
        def __init__(self, **kw):
            self.kw = kw

        def generate(self, prompts, sps, lora_request=None, use_tqdm=True):
            calls.append((list(prompts), sps, lora_request))
            sps_l = sps if isinstance(sps, list) else [sps] * len(prompts)
            lr_l = lora_request if isinstance(lora_request, list) else [lora_request] * len(prompts)
            outs = []
            for p, sp, lr in zip(prompts, sps_l, lr_l):
                tag = sp["seed"] * 10 + (lr[1] if lr is not None else 0)
                n_gen = 4 if p.endswith("short") else 9  # <8 generated tokens get dropped
                outs.append(_Out(p, [tag] * n_gen))
            return outs

    created = {}

    def _make_llm(**kw):
        created.update(kw)
        return _LLM(**kw)

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = _make_llm  # type: ignore[attr-defined]
    fake_vllm.SamplingParams = lambda **kw: kw  # type: ignore[attr-defined]
    fake_lora = types.ModuleType("vllm.lora.request")
    fake_lora.LoRARequest = lambda name, lid, path: (name, lid, path)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.lora", types.ModuleType("vllm.lora"))
    monkeypatch.setitem(sys.modules, "vllm.lora.request", fake_lora)

    groups = [
        {"prompts": ["a0", "a1 short", "a2"], "seed": 1, "lora_path": "/l/a"},
        {"prompts": ["b0", "b1"], "seed": 2, "lora_path": "/l/b"},
    ]
    res = oc.generate_unlabeled_prefixes_vllm_grouped("/nonexistent/model", groups, max_lora_rank=1)
    assert len(calls) == 1  # one fused generate() call
    assert created["max_loras"] == 2 and created["enable_lora"] is True
    # Per-group split, original prompt indices, and each request used its own group's seed + adapter
    assert [s["prompt_idx"] for s in res[0]] == [0, 2] and [s["prompt_idx"] for s in res[1]] == [0, 1]
    assert {int(s["ids"][-1]) for s in res[0]} == {1 * 10 + 1}
    assert {int(s["ids"][-1]) for s in res[1]} == {2 * 10 + 2}

    # Mixed LoRA / no-LoRA groups stay on the per-group path
    calls.clear()
    mixed = [{"prompts": ["c0"], "seed": 3, "lora_path": None}, {"prompts": ["d0"], "seed": 4, "lora_path": "/l/d"}]
    res2 = oc.generate_unlabeled_prefixes_vllm_grouped("/nonexistent/model", mixed)
    assert len(calls) == 2 and created["max_loras"] == 1
    assert int(res2[0][0]["ids"][-1]) == 30 and int(res2[1][0]["ids"][-1]) == 42


def test_prefix_stop_strings_match_prompt_format():
    """Instruct (chat) code responses open with ```python: a ``` stop would truncate them to ~0 tokens."""
    from src.compiler.default_recipe import prefix_stop_strings
    from src.online.vllm_rollout import truncate_at_stop_strings

    assert prefix_stop_strings("code", "instruct") == ()
    assert "```" in prefix_stop_strings("code", "base")
    assert prefix_stop_strings("math", "base") == prefix_stop_strings("math", "instruct") == ("\n\nProblem:", "\nProblem:")
    chat_reply = "```python\ndef f(x):\n    return x\n```"
    tok = _CharTok()
    ids = torch.tensor(_ids(chat_reply))
    n_base, _ = truncate_at_stop_strings(tok, ids, list(prefix_stop_strings("code", "base")))
    assert n_base <= 1  # demonstrates the bug the instruct setting avoids
    assert not prefix_stop_strings("code", "instruct")
