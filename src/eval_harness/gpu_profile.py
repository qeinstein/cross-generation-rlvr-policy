"""Hardware-aware VRAM, Compute Capability, and Attention auto-profiler.

Eliminates hardcoded 40GB throttles when running on 80GB+ GPUs (A100-80GB / H100 / H200)
while preserving strict OOM safety on 24GB L4 and 40GB A100 GPUs and exact bf16 parity
across A100 and H100 evaluations.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass

import torch

_RE_14B_PLUS = re.compile(r"(?<![0-9.])(?:14|32|70|72)b(?![a-z0-9])", re.IGNORECASE)
_RE_MID_7B_9B = re.compile(r"(?<![0-9.])(?:7|8|9)b(?![a-z0-9])", re.IGNORECASE)


@dataclass(frozen=True)
class GPUProfile:
    has_cuda: bool
    gpu_total_gb: float
    host_ram_gb: float
    sm_major: int
    sm_minor: int
    has_flash_attn: bool

    @property
    def is_80gb_class(self) -> bool:
        return self.gpu_total_gb >= 70.0

    @property
    def is_40gb_or_less(self) -> bool:
        return self.gpu_total_gb < 50.0

    @property
    def supports_fp8_kv(self) -> bool:
        return self.has_cuda and (self.sm_major > 8 or (self.sm_major == 8 and self.sm_minor >= 9))


@functools.lru_cache(maxsize=1)
def get_gpu_profile() -> GPUProfile:
    has_cuda = bool(torch.cuda.is_available())
    if has_cuda:
        props = torch.cuda.get_device_properties(0)
        gpu_gb = float(props.total_memory) / (1024.0**3)
        sm_major, sm_minor = int(props.major), int(props.minor)
    else:
        gpu_gb, sm_major, sm_minor = 0.0, 0, 0

    try:
        import psutil

        ram_gb = float(psutil.virtual_memory().total) / (1024.0**3)
    except Exception:
        ram_gb = 64.0

    # Actually import flash_attn to catch broken CUDA/PyTorch ABI mismatches cleanly
    try:
        import flash_attn  # noqa: F401

        has_fa = True
    except Exception:
        has_fa = False

    return GPUProfile(
        has_cuda=has_cuda,
        gpu_total_gb=gpu_gb,
        host_ram_gb=ram_gb,
        sm_major=sm_major,
        sm_minor=sm_minor,
        has_flash_attn=has_fa,
    )


def _read_local_config(model_id: str) -> dict | None:
    """Read config.json when `model_id` is a local checkpoint directory (e.g. merged/RELEX temp dirs)."""
    import json
    from pathlib import Path

    p = Path(model_id)
    cfg_p = p / "config.json"
    if not cfg_p.is_file():
        return None
    try:
        return json.loads(cfg_p.read_text(encoding="utf-8"))
    except Exception:
        return None


def is_hybrid_or_vlm_model(model_id: str) -> bool:
    low = model_id.lower()
    if any(tok in low for tok in ("qwen3.5", "qwen3_5", "qwen35", "mamba", "hybrid", "deltanet")):
        return True
    cfg = _read_local_config(model_id)
    if cfg is not None:
        mt = str(cfg.get("model_type", "")).lower()
        name_ref = str(cfg.get("_name_or_path", "")).lower()
        if cfg.get("vision_config") is not None or any(
            tok in mt or tok in name_ref for tok in ("qwen3.5", "qwen3_5", "qwen35", "mamba", "hybrid", "deltanet")
        ):
            return True
    return False


def is_14b_plus_model(model_id: str) -> bool:
    if _RE_14B_PLUS.search(model_id):
        return True
    cfg = _read_local_config(model_id)
    if cfg is not None:
        if _RE_14B_PLUS.search(str(cfg.get("_name_or_path", ""))):
            return True
        tcfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        h = int(tcfg.get("hidden_size", 0) or 0)
        nl = int(tcfg.get("num_hidden_layers", 0) or 0)
        if h >= 5120 and nl >= 40:
            return True
    return False


def is_mid_7b_9b_model(model_id: str) -> bool:
    if _RE_MID_7B_9B.search(model_id):
        return True
    if is_14b_plus_model(model_id):
        return False
    cfg = _read_local_config(model_id)
    if cfg is not None:
        if _RE_MID_7B_9B.search(str(cfg.get("_name_or_path", ""))):
            return True
        tcfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        h = int(tcfg.get("hidden_size", 0) or 0)
        nl = int(tcfg.get("num_hidden_layers", 0) or 0)
        if 3584 <= h < 5120 and nl >= 28:
            return True
    return False


def is_mha_high_kv_model(model_id: str) -> bool:
    """True for full-MHA models (num_key_value_heads >= 24, e.g. OLMo-3-7B = 0.50 MiB/tok BF16 KV)."""
    if "olmo" in model_id.lower():
        return True
    cfg = _read_local_config(model_id)
    if cfg is not None:
        if "olmo" in str(cfg.get("_name_or_path", "")).lower():
            return True
        tcfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        n_kv = int(tcfg.get("num_key_value_heads", 0) or 0)
        if n_kv >= 24:
            return True
    return False


def best_attn_implementation(model_id: str, requested: str = "auto", *, profile: GPUProfile | None = None) -> str:
    """Choose flash_attention_2 when importable and safe; otherwise sdpa."""
    if requested != "auto":
        return requested
    prof = profile or get_gpu_profile()
    if prof.has_cuda and prof.sm_major >= 8 and prof.has_flash_attn and not is_hybrid_or_vlm_model(model_id):
        return "flash_attention_2"
    return "sdpa"


def best_kv_cache_dtype(model_id: str, requested: str = "auto", *, profile: GPUProfile | None = None) -> str:
    """Exact BF16 KV cache ('auto') by default for 100% parity with Steps 5-13 across A100 and H100.
    Optional override via env `RLVR_KV_CACHE_DTYPE=fp8` (ignored on hybrid/VLM models or SM < 9).
    """
    import os

    if requested != "auto":
        return requested
    env_override = os.environ.get("RLVR_KV_CACHE_DTYPE", "").strip()
    if env_override:
        prof = profile or get_gpu_profile()
        if env_override.lower() == "fp8" and (not prof.has_cuda or prof.sm_major < 9 or is_hybrid_or_vlm_model(model_id)):
            return "auto"
        return env_override
    return "auto"


def best_vllm_quantization(model_id: str, *, profile: GPUProfile | None = None) -> str | None:
    """Exact BF16 by default (None); explicit opt-in via env `RLVR_VLLM_QUANTIZATION=fp8` on H100+ (SM >= 9)."""
    import os

    req = os.environ.get("RLVR_VLLM_QUANTIZATION", "").strip().lower()
    if not req or req in ("none", "bf16", "auto"):
        return None
    prof = profile or get_gpu_profile()
    if req == "fp8" and (not prof.has_cuda or prof.sm_major < 9 or is_hybrid_or_vlm_model(model_id)):
        return None
    return req


def recommend_vllm_limits(
    model_id: str,
    max_model_len: int,
    *,
    enable_lora: bool = False,
    profile: GPUProfile | None = None,
) -> tuple[int, int]:
    """Return (max_num_seqs, max_num_batched_tokens) tuned to actual effective GPU VRAM & LoRA mode."""
    import os

    prof = profile or get_gpu_profile()
    is_14b = is_14b_plus_model(model_id)
    is_mid = is_mid_7b_9b_model(model_id)
    is_hybrid = is_hybrid_or_vlm_model(model_id)
    is_mha = is_mha_high_kv_model(model_id)
    low = model_id.lower()

    # Respect co-packing GPU util cap so 3-way H100 co-packed jobs don't allocate 80GB-sized CUDA graphs!
    cap_str = os.environ.get("RLVR_VLLM_GPU_UTIL_CAP", "").strip()
    try:
        util_cap = min(1.0, max(0.1, float(cap_str))) if cap_str else 1.0
    except ValueError:
        util_cap = 1.0
    eff_vram_gb = prof.gpu_total_gb * util_cap

    if eff_vram_gb >= 70.0:
        if is_hybrid:
            return 512, 16384
        if is_mha and max_model_len >= 4096:
            # OLMo-3-7B full-MHA (32 KV heads = 0.50 MiB/tok -> ~118k BF16 KV tokens on 80GB H100).
            # With LJF long-suite interleaving, 192 (or 256 for <=5632 mixed math+code) avoids preemption!
            if enable_lora:
                return 96, 8192
            return (256, 8192) if max_model_len <= 5632 else (192, 8192)
        if is_14b:
            if enable_lora:
                return 256, 16384
            return (384, 16384) if max_model_len >= 4096 else (512, 16384)
        if is_mid:
            return (768, 16384) if enable_lora else (1024, 16384)
        if max_model_len <= 3072:
            return 1536, 16384
        return (1024, 16384) if enable_lora else (1024, 16384)

    # 24GB L4 / 40GB A100 / co-packed H100 safe & unthrottled limits
    if is_14b:
        return (32 if max_model_len >= 4096 else 64), 4096
    if is_hybrid:
        return (128 if eff_vram_gb < 30.0 else 256), (8192 if eff_vram_gb < 30.0 else 16384)
    if eff_vram_gb < 30.0:
        if is_mha:
            return (16 if max_model_len >= 4096 else 64), 4096
        if is_mid:
            # Qwen2.5-7B GQA-4 = 56 KiB/tok (~98k KV on 24GB L4 at 0.94 util); Qwen3-8B GQA-8 = 144 KiB/tok (~33k KV)
            if "qwen2.5" in low or "qwen-2.5" in low or "coder-7b" in low or "acecoder" in low:
                return 96, 4096
            return (32 if max_model_len >= 4096 else 64), 4096
        if any(t in low for t in ("4b", "3b")):
            return (192 if max_model_len >= 4096 else 256), 8192
        if "0.6b" in low:
            return (384 if max_model_len >= 4096 else 512), 8192
        # <=2B (1.5B / 1.7B): 3.4 GiB weights -> ~147k BF16 KV tokens on L4; 320-384 seqs saturates GDDR6!
        return (320 if max_model_len >= 4096 else 384), 8192
    if is_mid or is_mha:
        return (128 if max_model_len >= 4096 else 256), 8192
    return 512, 16384


def recommend_compile_limits(
    m1_id: str,
    m2_id: str,
    *,
    requested_micro_bs: int,
    requested_cache_bs: int,
    requested_grad_ckpt: bool,
    profile: GPUProfile | None = None,
) -> dict[str, int | bool]:
    """VRAM-aware batch sizes & grad checkpointing for offline compilation (unthrottled on 80GB+)."""
    import os

    prof = profile or get_gpu_profile()
    is_14b_m2 = is_14b_plus_model(m2_id)
    is_mid_m2 = is_mid_7b_9b_model(m2_id)
    is_14b_m1 = is_14b_plus_model(m1_id)
    is_mid_m1 = is_mid_7b_9b_model(m1_id)
    is_4b_m2 = (not is_14b_m2) and (not is_mid_m2) and any(t in m2_id.lower() for t in ("4b", "3b"))
    force_gc = os.environ.get("RLVR_FORCE_GRAD_CKPT", "").strip() == "1"

    if prof.is_80gb_class:
        is_hyb_m2 = is_hybrid_or_vlm_model(m2_id)
        # Non-hybrid 7B-8B uses ~41GB without grad_ckpt at micro_bs=8 on 80GB (1.35x-1.45x faster!).
        grad_ckpt_eff = bool(is_14b_m2 or is_hyb_m2 or (is_mid_m2 and force_gc))
        return {
            "vllm_max_num_seqs": 512 if is_14b_m2 else 1024,
            "cache_bs_m2": max(requested_cache_bs, 20) if is_14b_m2 else max(requested_cache_bs, 24),
            "cache_bs_m1": max(requested_cache_bs, 20) if is_14b_m1 else max(requested_cache_bs, 24),
            "softmax_chunk": 2048 if (is_14b_m2 or is_14b_m1 or is_hyb_m2) else 4096,
            "grad_ckpt": grad_ckpt_eff,
            "micro_bs": min(
                max(requested_micro_bs, 8),
                8 if (is_14b_m2 or (is_mid_m2 and not grad_ckpt_eff)) else (16 if (is_mid_m2 and grad_ckpt_eff) else 16),
            ),
        }

    is_l4 = prof.gpu_total_gb < 30.0
    return {
        "vllm_max_num_seqs": 64 if is_14b_m2 else 512,
        "cache_bs_m2": min(requested_cache_bs, 8) if is_14b_m2 else (min(requested_cache_bs, 12) if (is_mid_m2 or (is_l4 and is_4b_m2)) else requested_cache_bs),
        "cache_bs_m1": min(requested_cache_bs, 8) if (is_14b_m1 or (is_l4 and is_mid_m1)) else min(16, requested_cache_bs),
        "softmax_chunk": 512 if (is_14b_m2 or is_14b_m1 or is_mid_m2 or (is_l4 and is_mid_m1)) else 2048,
        "grad_ckpt": bool(requested_grad_ckpt or is_14b_m2 or is_mid_m2 or (is_l4 and is_4b_m2)),
        "micro_bs": min(requested_micro_bs, 2 if is_14b_m2 else (4 if (is_mid_m2 or (is_l4 and is_4b_m2)) else requested_micro_bs)),
    }


def can_keep_student_on_gpu_during_teacher(
    m1_id: str,
    m2_id: str,
    *,
    profile: GPUProfile | None = None,
) -> bool:
    """True when M2_base + one M1 teacher + inference activations fit comfortably in VRAM together."""
    prof = profile or get_gpu_profile()
    if not prof.is_80gb_class:
        return False
    # 14B (28GB) + 14B (28GB) + activations (~10GB) = 66GB (< 80GB), <=9B (18GB) + 14B (28GB) = 46GB
    return not (is_14b_plus_model(m1_id) and is_14b_plus_model(m2_id))


def _is_small_2b_or_less_model(model_id: str) -> bool:
    """True for <=2B standard models (e.g. Qwen3-0.6B, Qwen2.5-1.5B, Qwen3-1.7B)."""
    if is_14b_plus_model(model_id) or is_mid_7b_9b_model(model_id) or is_hybrid_or_vlm_model(model_id):
        return False
    low = model_id.lower()
    if any(tok in low for tok in ("4b", "3b", "olmo")):
        return False
    return True


def can_colocate_vllm_rollouts(
    model_id: str,
    lora_rank: int,
    *,
    has_teachers_in_vram: bool = False,
    profile: GPUProfile | None = None,
) -> tuple[bool, float]:
    """Decide whether a persistent colocated vLLM LoRA rollout engine fits beside the trainer.

    Returns (enabled, vllm_gpu_memory_utilization).
    Enabled on >=70GB GPUs for <=9B CausalLMs, on 40GB-class GPUs for <=4B, and on 24GB-class
    GPUs (e.g. L4) for <=2B models (0.6B/1.7B) when teachers are not pinned in VRAM.
    """
    prof = profile or get_gpu_profile()
    if lora_rank <= 0 or is_14b_plus_model(model_id) or is_hybrid_or_vlm_model(model_id):
        return False, 0.0
    if prof.is_80gb_class:
        if is_mid_7b_9b_model(model_id):
            if has_teachers_in_vram:
                return False, 0.0
            # 8B weights (~16 GB) + ~12 GB KV cache = 28 GB (0.35 of 80 GB), leaving ~50 GB for PyTorch trainer
            return True, 0.35
        # <=4B models (~8 GB weights) fit comfortably with 0.25 of 80 GB (~20 GB); cap to 0.20 when co-packed
        import os

        cap = os.environ.get("RLVR_VLLM_GPU_UTIL_CAP", "").strip()
        if cap:
            try:
                return True, min(0.20, max(0.14, float(cap) * 0.45))
            except ValueError:
                pass
        return True, 0.25
    if has_teachers_in_vram:
        return False, 0.0
    # 40GB A100: <=4B (~8 GB weights) fits comfortably with 0.35 (~14 GB), leaving ~26 GB for trainer
    if prof.gpu_total_gb >= 38.0 and not is_mid_7b_9b_model(model_id):
        return True, 0.35
    # 24GB L4: <=2B (0.6B=1.2GB, 1.7B=3.4GB) fits cleanly with 0.30 (~6.75 GB), leaving ~15.7 GB for trainer
    if prof.gpu_total_gb >= 20.0 and _is_small_2b_or_less_model(model_id):
        return True, 0.30
    return False, 0.0


def can_colocate_vllm_rollouts_with_sleep(
    model_id: str,
    lora_rank: int,
    *,
    has_teachers_in_vram: bool = False,
    profile: GPUProfile | None = None,
) -> tuple[bool, float, bool]:
    """Extended colocation check returning (enabled, vllm_gpu_memory_utilization, use_sleep_mode).

    Enables level-1 vLLM sleep + pinned CPU student offload for:
      - 14B+ standard CausalLMs on >=70GB GPUs with >=90GB host RAM (0.65 util -> 52GB while student offloaded)
      - 7B-9B standard CausalLMs on 40GB-class GPUs with >=48GB host RAM (0.62 util)
      - 3B-4B standard CausalLMs on 24GB-class GPUs (L4) with >=40GB host RAM (0.72 util -> 1-wave 32x768 rollouts!)
    """
    prof = profile or get_gpu_profile()
    ok, util = can_colocate_vllm_rollouts(
        model_id, lora_rank, has_teachers_in_vram=has_teachers_in_vram, profile=prof
    )
    if ok:
        return True, util, False
    if lora_rank <= 0 or is_hybrid_or_vlm_model(model_id) or has_teachers_in_vram:
        return False, 0.0, False
    if prof.is_80gb_class and is_14b_plus_model(model_id) and prof.host_ram_gb >= 90.0:
        return True, 0.65, True
    if prof.gpu_total_gb >= 38.0 and not prof.is_80gb_class and is_mid_7b_9b_model(model_id) and prof.host_ram_gb >= 48.0:
        return True, 0.62, True
    if (
        20.0 <= prof.gpu_total_gb < 38.0
        and not is_14b_plus_model(model_id)
        and not is_mid_7b_9b_model(model_id)
        and any(tok in model_id.lower() for tok in ("4b", "3b"))
        and prof.host_ram_gb >= 40.0
    ):
        return True, 0.72, True
    return False, 0.0, False
