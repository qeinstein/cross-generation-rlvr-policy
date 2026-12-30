"""Fast in-place Rank-k / multi-adapter merging into /dev/shm (RAM) or tempdir for vLLM."""

from __future__ import annotations

import gc
import hashlib
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence


@dataclass(frozen=True)
class PreMergedDir:
    """Marker representing an already-merged safetensors checkpoint dir (e.g. RELEX) for in-place vLLM reload."""

    path: str


@dataclass(frozen=True)
class LazyMergedDir:
    """Lazy on-demand merged checkpoint dir: calls `builder()` on __enter__ and rmtree's it on __exit__ (1x /dev/shm!)."""

    builder: Callable[[], str]


@dataclass(frozen=True)
class AdapterSpec:
    path: str
    scale: float = 1.0

    @classmethod
    def parse(cls, raw: str) -> "AdapterSpec":
        """Parse 'path/to/adapter.pt:1.5' or 'path/to/adapter.pt'."""
        if ":" in raw and not raw.endswith(":"):
            p, s = raw.rsplit(":", 1)
            try:
                return cls(path=p, scale=float(s))
            except ValueError:
                pass
        return cls(path=raw, scale=1.0)


def merge_rank_adapters_into_model(model, adapter_specs: Sequence[AdapterSpec]) -> int:
    """Merge one or more saved Rank-k .pt adapters into an in-memory PyTorch model in-place.

    Supports arbitrary linear combinations W <- W + sum_i scale_i * (lora_B_i @ lora_A_i),
    enabling single-adapter evaluation and multi-domain additive composition (Step 17).
    Returns total number of linear weight matrices updated.
    """
    import torch

    named_modules = dict(model.named_modules())
    n_updated = 0
    for spec in adapter_specs:
        state = torch.load(spec.path, map_location="cpu", weights_only=True)
        for mod_name, tensors in state.items():
            if mod_name not in named_modules:
                raise KeyError(f"Adapter module '{mod_name}' not found in base model")
            mod = named_modules[mod_name]
            lora_A = tensors["lora_A"].float()  # (r, d_in)
            lora_B = tensors["lora_B"].float()  # (d_out, r)
            delta = (lora_B @ lora_A) * float(spec.scale)
            with torch.no_grad():
                mod.weight.data.add_(delta.to(device=mod.weight.device, dtype=mod.weight.dtype))
            n_updated += 1
    return n_updated


def export_adapters_as_peft_dir(
    adapter_specs: Sequence[AdapterSpec],
    out_dir: str | Path,
    rename: tuple[str, str] | None = None,
) -> tuple[str, int]:
    """Export one or more Rank-k .pt adapters as a tiny PEFT LoRA directory for zero-restart vLLM.

    rename = (old, new) replaces the start of every module name, for checkpoints that nest the language model deeper.

    Mathematically exact even for multi-adapter sums:
      sum_i scale_i * (B_i @ A_i) == B_cat @ A_cat
    where B_cat = [scale_1 * B_1, ..., scale_m * B_m] and A_cat = [A_1; ...; A_m] (rank = sum r_i).
    Setting lora_alpha = r makes PEFT's scaling factor (lora_alpha / r) == 1.0 identically.
    Returns (peft_dir_str, effective_rank).
    """
    import json
    import torch

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    per_mod_A: dict[str, list[torch.Tensor]] = {}
    per_mod_B: dict[str, list[torch.Tensor]] = {}
    target_suffixes: set[str] = set()

    for spec in adapter_specs:
        state = torch.load(spec.path, map_location="cpu", weights_only=True)
        for mod_name, tensors in state.items():
            a = tensors["lora_A"].float()  # (r, d_in)
            b = tensors["lora_B"].float() * float(spec.scale)  # (d_out, r)
            per_mod_A.setdefault(mod_name, []).append(a)
            per_mod_B.setdefault(mod_name, []).append(b)
            target_suffixes.add(mod_name.rsplit(".", 1)[-1])

    if not per_mod_A:
        raise ValueError("No adapter tensors found in adapter_specs")

    peft_state: dict[str, torch.Tensor] = {}
    ranks: set[int] = set()
    for mod_name in sorted(per_mod_A.keys()):
        a_cat = torch.cat(per_mod_A[mod_name], dim=0).to(torch.bfloat16).contiguous()
        b_cat = torch.cat(per_mod_B[mod_name], dim=1).to(torch.bfloat16).contiguous()
        ranks.add(int(a_cat.shape[0]))
        prefix = f"base_model.model.{mod_name.replace(*rename, 1) if rename else mod_name}"
        peft_state[f"{prefix}.lora_A.weight"] = a_cat
        peft_state[f"{prefix}.lora_B.weight"] = b_cat

    if len(ranks) != 1:
        raise ValueError(f"Non-uniform adapter ranks across modules: {ranks}")
    eff_rank = next(iter(ranks))

    # Save weights (prefer safetensors for vLLM speed, fall back to adapter_model.bin)
    try:
        from safetensors.torch import save_file

        save_file(peft_state, str(out_path / "adapter_model.safetensors"))
    except ImportError:
        torch.save(peft_state, out_path / "adapter_model.bin")

    cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": eff_rank,
        "lora_alpha": eff_rank,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": sorted(target_suffixes),
    }
    with open(out_path / "adapter_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    return str(out_path), eff_rank


def should_prefer_merged_vllm(model_path: str, *, revision: str | None = None) -> bool:
    """Return True for multimodal or hybrid architectures (e.g. Qwen3.5 Gated DeltaNet) where exact weight merge is safer than vLLM LoRA."""
    try:
        from transformers import AutoConfig

        kw: dict = {"trust_remote_code": True}
        if revision is not None:
            kw["revision"] = revision
        hf_cfg = AutoConfig.from_pretrained(model_path, **kw)
        mtype = str(getattr(hf_cfg, "model_type", "")).lower()
        return getattr(hf_cfg, "vision_config", None) is not None or "qwen3_5" in mtype
    except Exception:
        return False


def _estimate_model_merge_bytes(model_path: str) -> int:
    """Estimate merged bf16 checkpoint bytes + 4 GB headroom from local shards or model name."""
    from src.eval_harness.gpu_profile import is_14b_plus_model, is_mid_7b_9b_model

    p = Path(model_path)
    if p.is_dir():
        st_bytes = sum(f.stat().st_size for f in p.glob("*.safetensors"))
        if st_bytes > 0:
            return st_bytes + 4 * 1024**3
    low = model_path.lower()
    if any(t in low for t in ("32b", "70b", "72b")):
        return 68 * 1024**3
    if is_14b_plus_model(model_path):
        return 33 * 1024**3
    if is_mid_7b_9b_model(model_path) or "olmo" in low:
        return 21 * 1024**3
    if any(t in low for t in ("4b", "3b")):
        return 12 * 1024**3
    return 8 * 1024**3


def _choose_fast_merge_dir(estimated_bytes: int = 35 * 1024**3, *, model_path: str | None = None) -> str:
    """Prefer RAM-backed /dev/shm when it has ample free space; otherwise fall back to disk.

    Preserves a sanitized model basename tag in the directory prefix so downstream `gpu_profile`
    size/architecture heuristics stay accurate even when invoked on the merged temp dir.
    """
    import re as _re

    need = _estimate_model_merge_bytes(model_path) if model_path is not None else estimated_bytes
    tag = ""
    if model_path:
        safe = _re.sub(r"[^A-Za-z0-9._-]+", "_", Path(model_path).name).strip("_")[:40]
        if safe:
            tag = f"{safe}_"
    prefix = f"vllm_merged_{tag}"
    shm = Path("/dev/shm")
    if shm.exists() and os.access(shm, os.W_OK):
        free = shutil.disk_usage(shm).free
        if free > need:
            return tempfile.mkdtemp(prefix=prefix, dir=str(shm))
    return tempfile.mkdtemp(prefix=prefix)


def _patch_safetensors_dir(
    base_model: str,
    revision: str | None,
    deltas: dict[str, "torch.Tensor"],
    out_dir: str,
) -> bool:
    """Symlink unmodified files/shards from `base_model` and patch ONLY shards touched by `deltas`.

    `deltas` maps full safetensors weight key (e.g. `model.layers.0.self_attn.q_proj.weight`) -> fp32/bf16 delta.
    Peak RAM is ~1 shard (~4 GB even on 14B). Returns False if `base_model` is not locally cached as
    safetensors or any key in `deltas` is absent from the shard index.
    """
    import json

    try:
        from safetensors import safe_open
        from safetensors.torch import save_file
    except ImportError:
        return False

    if not deltas:
        return False

    p = Path(base_model)
    if p.is_dir():
        src_dir = p
    else:
        try:
            from huggingface_hub import snapshot_download

            src_dir = Path(snapshot_download(base_model, revision=revision, local_files_only=True))
        except Exception:
            return False

    idx_path = src_dir / "model.safetensors.index.json"
    single_path = src_dir / "model.safetensors"
    if idx_path.is_file():
        weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
    elif single_path.is_file():
        with safe_open(str(single_path), framework="pt", device="cpu") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}
    else:
        return False

    if not weight_map or not all(k in weight_map for k in deltas):
        return False

    modified_shards = {weight_map[k] for k in deltas}
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    for shard_name in modified_shards:
        if not (src_dir / shard_name).is_file():
            return False

    # Symlink all unmodified files (tokenizer, config, index, untouched shards) in O(1)
    for item in src_dir.iterdir():
        if item.name.startswith(".") or item.name in modified_shards or not item.is_file():
            continue
        dst = out_p / item.name
        if not dst.exists():
            os.symlink(item.resolve(), dst)

    # Patch only modified shards in parallel (safe_open/torch/save_file release GIL -> 3-4x faster!)
    # Each value in `deltas` is either a precomputed Tensor or a list of (scale, lora_B, lora_A) factors
    # computed on the fly per tensor inside the thread pool (50GB -> <0.3GB peak RAM + 3-4x faster!).
    def _patch_one_shard(shard_name: str) -> None:
        shard_src = (src_dir / shard_name).resolve()
        tensors_out: dict[str, Any] = {}
        with safe_open(str(shard_src), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            for tk in f.keys():
                t = f.get_tensor(tk)
                if tk in deltas:
                    dv = deltas[tk]
                    if isinstance(dv, list):
                        acc = t.float()
                        for sc, lb, la in dv:
                            acc.addmm_(lb.float(), la.float(), beta=1.0, alpha=float(sc))
                        t = acc.to(dtype=t.dtype)
                    else:
                        t = (t.float() + dv.float()).to(dtype=t.dtype)
                tensors_out[tk] = t
        save_file(tensors_out, str(out_p / shard_name), metadata=meta or None)
        del tensors_out

    mod_list = sorted(modified_shards)
    if len(mod_list) <= 1:
        for sn in mod_list:
            _patch_one_shard(sn)
    else:
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(mod_list))) as ex:
            list(ex.map(_patch_one_shard, mod_list))
    return True


def _try_fast_safetensors_merge(
    base_model: str,
    revision: str | None,
    adapters: Sequence[AdapterSpec],
    out_dir: str,
) -> bool:
    """Zero-HF-overhead streaming safetensors merge into `out_dir` (5-10x faster, <0.3 GB peak delta RAM)."""
    import torch

    factors: dict[str, list[tuple[float, torch.Tensor, torch.Tensor]]] = {}
    for spec in adapters:
        state = torch.load(spec.path, map_location="cpu", weights_only=True)
        sc = float(spec.scale)
        for mod_name, tensors in state.items():
            wkey = mod_name if mod_name.endswith(".weight") else f"{mod_name}.weight"
            factors.setdefault(wkey, []).append((sc, tensors["lora_B"], tensors["lora_A"]))
    ok = _patch_safetensors_dir(base_model, revision, factors, out_dir)
    del factors
    return ok


class MergedModelContext:
    """Context manager that returns a model path ready for vLLM.

    - If no adapters are given, yields `base_model` directly (zero I/O).
    - If adapters are given, merges them in bf16 on CPU, saves to `/dev/shm` (or tempdir),
      and cleans up automatically on exit.
    """

    def __init__(
        self,
        base_model: str,
        adapters: Sequence[AdapterSpec] = (),
        *,
        revision: str | None = None,
        keep_merged_dir: str | None = None,
    ):
        self.base_model = base_model
        self.adapters = list(adapters)
        self.revision = revision
        self.keep_merged_dir = keep_merged_dir
        self._tmp_dir: str | None = None
        self.merge_sec: float = 0.0

    def __enter__(self) -> str:
        if not self.adapters:
            return self.base_model

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t0 = time.perf_counter()
        if self.keep_merged_dir:
            out_dir = self.keep_merged_dir
            os.makedirs(out_dir, exist_ok=True)
        else:
            out_dir = _choose_fast_merge_dir(model_path=self.base_model)
            self._tmp_dir = out_dir

        def _materialize(target_dir: str) -> None:
            if not _try_fast_safetensors_merge(self.base_model, self.revision, self.adapters, target_dir):
                load_kwargs = dict(
                    torch_dtype=torch.bfloat16,
                    device_map="cpu",
                    low_cpu_mem_usage=True,
                    trust_remote_code=True,
                )
                if self.revision is not None:
                    load_kwargs["revision"] = self.revision
                try:
                    model = AutoModelForCausalLM.from_pretrained(self.base_model, **load_kwargs)
                except (ValueError, KeyError):
                    try:
                        from transformers import AutoModelForImageTextToText

                        model = AutoModelForImageTextToText.from_pretrained(self.base_model, **load_kwargs)
                    except Exception:
                        from transformers import AutoModel

                        model = AutoModel.from_pretrained(self.base_model, **load_kwargs)
                merge_rank_adapters_into_model(model, self.adapters)
                model.save_pretrained(target_dir, safe_serialization=True, max_shard_size="8GB")
                del model
                gc.collect()

                tok_kw = {"trust_remote_code": True}
                if self.revision is not None:
                    tok_kw["revision"] = self.revision
                tok = AutoTokenizer.from_pretrained(self.base_model, **tok_kw)
                tok.save_pretrained(target_dir)

        try:
            try:
                _materialize(out_dir)
            except OSError as exc:
                import errno

                # Multi-GPU safeguard: if /dev/shm fills up mid-merge under concurrent workers, retry on disk!
                if exc.errno == errno.ENOSPC and self._tmp_dir and str(out_dir).startswith("/dev/shm"):
                    print(f"[MergedModelContext] /dev/shm ENOSPC during merge; retrying on disk", flush=True)
                    shutil.rmtree(out_dir, ignore_errors=True)
                    out_dir = tempfile.mkdtemp(prefix="vllm_merged_disk_")
                    self._tmp_dir = out_dir
                    _materialize(out_dir)
                else:
                    raise
        except BaseException:
            if self._tmp_dir and os.path.exists(self._tmp_dir):
                shutil.rmtree(self._tmp_dir, ignore_errors=True)
                self._tmp_dir = None
            raise

        self.merge_sec = round(time.perf_counter() - t0, 2)
        return out_dir

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._tmp_dir and os.path.exists(self._tmp_dir):
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
        return False
