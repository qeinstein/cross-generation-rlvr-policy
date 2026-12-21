"""General Rank-r LoRA adapter wrapper compatible with eval_harness.model_loader."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

TARGET_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
HYBRID_LINEAR_SUFFIXES = ("in_proj_qkv", "in_proj_z", "in_proj_qkvz", "out_proj")
ALL_TARGET_SUFFIXES = TARGET_SUFFIXES + HYBRID_LINEAR_SUFFIXES


class RankKLinear(nn.Module):
    """Frozen linear base layer plus trainable fp32 Rank-r factor B @ A (zero-initialized B)."""

    def __init__(self, base: nn.Linear, rank: int = 1):
        super().__init__()
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = int(rank)
        self.lora_A = nn.Parameter(
            torch.empty(self.rank, self.in_features, dtype=torch.float32, device=base.weight.device)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(self.out_features, self.rank, dtype=torch.float32, device=base.weight.device)
        )
        self.scale = 1.0
        self.reset_adapter()

    def reset_adapter(self) -> None:
        nn.init.normal_(self.lora_A, mean=0.0, std=1.0 / math.sqrt(self.in_features))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        scale = self.scale
        if scale == 0.0:
            return out
        # Cast tiny (r, d) adapter factors to x.dtype instead of copying huge (B, L, d) activations to fp32.
        # Scale tiny lora_A (only when scale != 1.0) and fuse out + h @ B^T via torch.addmm to save HBM bandwidth.
        a = self.lora_A.to(dtype=x.dtype)
        if scale != 1.0:
            a = a * scale
        b = self.lora_B.to(dtype=x.dtype)
        h = F.linear(x, a)
        return torch.addmm(out.reshape(-1, self.out_features), h.reshape(-1, self.rank), b.t()).view_as(out)


def attach_rank_adapters(
    model: nn.Module,
    *,
    rank: int = 1,
    target_suffixes: tuple[str, ...] = ALL_TARGET_SUFFIXES,
    exclude_prefixes: tuple[str, ...] = ("visual", "model.visual", "vision_tower", "vision_model"),
) -> dict[str, RankKLinear]:
    """Attach RankKLinear wrappers to all matching text-decoder linear projections in-place."""
    adapters: dict[str, RankKLinear] = {}
    for name, module in list(model.named_modules()):
        if any(name == p or name.startswith(p + ".") for p in exclude_prefixes):
            continue
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in target_suffixes:
                wrapped = RankKLinear(child, rank=rank)
                setattr(module, child_name, wrapped)
                full_name = f"{name}.{child_name}" if name else child_name
                adapters[full_name] = wrapped
    return adapters


def save_rank_adapters(
    adapters: dict[str, RankKLinear], path: str | Path, *, dtype: torch.dtype | None = None
) -> int:
    """Save adapter factors atomically in the canonical .pt format expected by MergedModelContext."""
    import os
    import threading

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        k: {
            "lora_A": v.lora_A.detach().to(device="cpu", dtype=dtype) if dtype is not None else v.lora_A.detach().cpu(),
            "lora_B": v.lora_B.detach().to(device="cpu", dtype=dtype) if dtype is not None else v.lora_B.detach().cpu(),
        }
        for k, v in adapters.items()
    }
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        torch.save(state, tmp_path)
        os.replace(tmp_path, out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return int(out_path.stat().st_size)


def load_rank_adapters(adapters: dict[str, RankKLinear], path: str | Path) -> int:
    """Load saved .pt adapter factors back into attached RankKLinear wrappers in-place."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    n_loaded = 0
    for k, tensors in state.items():
        if k not in adapters:
            raise KeyError(f"Saved adapter module '{k}' not found in attached adapters")
        ad = adapters[k]
        with torch.no_grad():
            ad.lora_A.copy_(tensors["lora_A"].to(device=ad.lora_A.device, dtype=ad.lora_A.dtype))
            ad.lora_B.copy_(tensors["lora_B"].to(device=ad.lora_B.device, dtype=ad.lora_B.dtype))
        n_loaded += 1
    return n_loaded


def merge_and_unwrap_rank_adapters(model: nn.Module) -> int:
    """Merge all attached RankKLinear adapters into their base nn.Linear weights and unwrap them.

    Leaves `model` as a clean standard HF model ready for `save_pretrained()` and vLLM loading.
    """
    n_unwrapped = 0
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, RankKLinear):
                with torch.no_grad():
                    delta = (child.lora_B.float() @ child.lora_A.float()) * float(child.scale)
                    child.base.weight.data.add_(delta.to(device=child.base.weight.device, dtype=child.base.weight.dtype))
                setattr(module, child_name, child.base)
                n_unwrapped += 1
    return n_unwrapped


def unwrap_rank_adapters_no_merge(model: nn.Module) -> int:
    """Unwrap all attached RankKLinear wrappers WITHOUT merging, recovering exact frozen base weights W_0."""
    n_unwrapped = 0
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, RankKLinear):
                setattr(module, child_name, child.base)
                n_unwrapped += 1
    return n_unwrapped


class TemporarilyMergedLoRA:
    """Context manager that temporarily merges RankKLinear adapters into base weights for fast decoding.

    Eliminates ~200x per-token LoRA kernel launches & dtype casts during autoregressive `model.generate()`,
    while backing up clean base weights on CPU so restoration on exit has ZERO bf16 ULP drift.
    Pass a shared `cached_base_cpu` dict across training steps to copy frozen base weights to CPU ONCE
    at step 0 instead of every step (saving ~1.5 TB PCIe traffic on 80-step 9B/14B runs).
    """

    def __init__(
        self,
        adapters: dict[str, RankKLinear] | None,
        *,
        cached_base_cpu: dict[str, torch.Tensor] | None = None,
    ):
        self.adapters = adapters
        self._cached_base_cpu = cached_base_cpu
        self._backups: dict[str, tuple[torch.Tensor, float]] = {}

    def __enter__(self):
        if not self.adapters:
            return self
        try:
            with torch.no_grad():
                for name, ad in self.adapters.items():
                    orig_scale = float(ad.scale)
                    if orig_scale == 0.0:
                        continue
                    if self._cached_base_cpu is not None:
                        clean_w = self._cached_base_cpu.get(name)
                        if clean_w is None:
                            clean_w = ad.base.weight.detach().to("cpu", copy=True)
                            try:
                                clean_w = clean_w.pin_memory()
                            except Exception:
                                pass
                            self._cached_base_cpu[name] = clean_w
                    else:
                        clean_w = ad.base.weight.detach().to("cpu", copy=True)
                    self._backups[name] = (clean_w, orig_scale)
                    delta = (ad.lora_B.float() @ ad.lora_A.float()) * orig_scale
                    ad.base.weight.data.add_(delta.to(device=ad.base.weight.device, dtype=ad.base.weight.dtype))
                    ad.scale = 0.0
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if not self._backups or not self.adapters:
            return False
        with torch.no_grad():
            for name, (clean_w, orig_scale) in self._backups.items():
                ad = self.adapters[name]
                ad.base.weight.data.copy_(clean_w.to(device=ad.base.weight.device, non_blocking=True))
                ad.scale = orig_scale
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                torch.cuda.synchronize()
        self._backups.clear()
        return False
