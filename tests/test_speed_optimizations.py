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
    assert recommend_vllm_limits("Qwen/Qwen3-14B-Base", 6144, profile=prof_80_h100) == (256, 32768)
    assert recommend_vllm_limits("Qwen/Qwen3-14B-Base", 2048, profile=prof_80_h100) == (512, 32768)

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
    assert lim_40["micro_bs"] == 2 and lim_40["cache_bs_m2"] == 4 and lim_40["grad_ckpt"] is True
    assert lim_80["micro_bs"] == 4 and lim_80["cache_bs_m2"] == 12 and lim_80["grad_ckpt"] is True
    assert lim_80_small["cache_bs_m2"] == 6

    # Colocated vLLM rollouts: off on 40GB / 14B / Qwen3.5 / full-param; ON for <=8B LoRA on 80GB
    assert can_colocate_vllm_rollouts("Qwen/Qwen3-8B-Base", 64, profile=prof_40) == (False, 0.0)
    assert can_colocate_vllm_rollouts("Qwen/Qwen3-14B-Base", 64, profile=prof_80_h100) == (False, 0.0)
    assert can_colocate_vllm_rollouts("Qwen/Qwen3.5-9B-Base", 64, profile=prof_80_h100) == (False, 0.0)
    assert can_colocate_vllm_rollouts("Qwen/Qwen3-8B-Base", 0, profile=prof_80_h100) == (False, 0.0)
    assert can_colocate_vllm_rollouts("Qwen/Qwen3-8B-Base", 64, has_teachers_in_vram=True, profile=prof_80_h100) == (False, 0.0)
    assert can_colocate_vllm_rollouts("Qwen/Qwen3-8B-Base", 64, has_teachers_in_vram=False, profile=prof_80_h100) == (True, 0.35)
    assert can_colocate_vllm_rollouts("Qwen/Qwen3-1.7B-Base", 64, has_teachers_in_vram=True, profile=prof_80_h100) == (True, 0.25)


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
