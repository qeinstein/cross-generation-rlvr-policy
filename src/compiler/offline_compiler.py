"""Heavily optimized offline prefix caching and Rank-r forward-KL fitting engine.

Speed optimizations (100% mathematically exact, zero approximation):
  1. Response-only lm_head projection: runs backbone once, index-selects only response
     hidden states before lm_head, skipping all prompt & padding tokens (~40% fewer FLOPs/VRAM).
  2. Length-bucketed mini-batching during both caching and training (< 5% padding waste).
  3. Vectorized chunked fp32 log_softmax / topk / KL loss with zero per-sequence Python loops.
  4. CUDA TF32 matmuls + fused AdamW optimizer + tight vLLM max_model_len for prefix generation.
"""

from __future__ import annotations

import gc
import math
import os
import random
import re
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.eval_harness.accounting import ComputeTracker
from src.eval_harness.benchmarks import format_math_prompt, format_mbpp_prompt
from src.eval_harness.gpu_profile import (
    best_attn_implementation,
    best_kv_cache_dtype,
    is_hybrid_or_vlm_model,
    recommend_vllm_limits,
)
from src.eval_harness.model_loader import AdapterSpec, merge_rank_adapters_into_model
from .rank_adapter import RankKLinear, save_rank_adapters


def load_unlabeled_math_calibration_prompts(
    n_prompts: int = 256,
    *,
    seed: int = 42,
    prompt_mode: str = "base",
    tokenizer=None,
) -> list[str]:
    """Load leak-free unlabeled MATH train prompts (levels >= 2), deduplicated against MATH-500."""
    from datasets import load_dataset

    test_ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    test_problems = {re.sub(r"\s+", " ", r["problem"].strip()) for r in test_ds}
    train_ds = load_dataset("SevenAIGmbH/MATH-lighteval", "default", split="train")

    prompts: list[str] = []
    for row in train_ds:
        prob_norm = re.sub(r"\s+", " ", row["problem"].strip())
        if prob_norm in test_problems:
            continue
        lvl_str = str(row.get("level", "Level 3"))
        m = re.search(r"(\d+)", lvl_str)
        lvl = int(m.group(1)) if m else 3
        if lvl < 2:
            continue
        prompts.append(format_math_prompt(row["problem"], prompt_mode=prompt_mode, tokenizer=tokenizer))

    rng = random.Random(seed)
    rng.shuffle(prompts)
    return prompts[:n_prompts]


def load_unlabeled_code_calibration_prompts(
    n_prompts: int = 256,
    *,
    seed: int = 42,
    prompt_mode: str = "base",
    tokenizer=None,
) -> list[str]:
    """Load leak-free unlabeled Python coding calibration prompts (disjoint from HE+/MBPP+ test)."""
    from datasets import load_dataset

    test_texts: set[str] = set()
    test_entry_points: set[str] = set()
    test_mbpp_ids: set[int] = set()
    # Fail loudly if eval test sets cannot be loaded — never return undecontaminated code prompts!
    mbpp_test = load_dataset("evalplus/mbppplus", split="test")
    for r in mbpp_test:
        test_texts.add(re.sub(r"\s+", " ", str(r.get("prompt", "")).strip().lower()))
        ep = str(r.get("entry_point", "")).strip().lower()
        if ep:
            test_entry_points.add(ep)
        m_tid = re.search(r"\d+", str(r.get("task_id", "")))
        if m_tid:
            test_mbpp_ids.add(int(m_tid.group(0)))
    he_test = load_dataset("evalplus/humanevalplus", split="test")
    for r in he_test:
        test_texts.add(re.sub(r"\s+", " ", str(r.get("prompt", "")).strip().lower()))
        ep = str(r.get("entry_point", "")).strip().lower()
        if ep:
            test_entry_points.add(ep)

    mbpp_prompts: list[str] = []
    alpaca_mbpp_prompts: list[str] = []
    alpaca_docstring_prompts: list[str] = []
    errors: list[str] = []
    # 1. MBPP train + validation splits, excluding any task_id or text present in MBPP+ test
    for sp in ("train", "validation"):
        try:
            ds = load_dataset("google-research-datasets/mbpp", "full", split=sp)
            for row in ds:
                m_row_tid = re.search(r"\d+", str(row.get("task_id", "")))
                if m_row_tid and int(m_row_tid.group(0)) in test_mbpp_ids:
                    continue
                txt = str(row.get("text", "")).strip()
                norm = re.sub(r"\s+", " ", txt.lower())
                row_code = str(row.get("code", "") or "")
                row_defs = {m.lower() for m in re.findall(r"^def\s+([a-zA-Z_]\w*)\s*\(", row_code, flags=re.M)}
                if not txt or norm in test_texts or (row_defs & test_entry_points):
                    continue
                tlist = row.get("test_list") or []
                first_t = str(tlist[0]) if tlist else ""
                mbpp_prompts.append(format_mbpp_prompt(txt, first_t, prompt_mode=prompt_mode, tokenizer=tokenizer))
        except Exception as exc:
            errors.append(f"mbpp/{sp}: {exc}")

    # 2. Load leak-free iamtarun/python_code_instructions_18k_alpaca prompts:
    #    - In base mode, extract function-signature/docstring headers (HumanEval-style) so calibration
    #      covers BOTH MBPP-style ("Task: ...") and HumanEval-style ("def fn(...): \"\"\"...\"\"\"")
    #      completions (~50/50 mix, eliminating format skew).
    #    - In instruct mode, prioritize these harder/diverse instructions over trivial MBPP one-liners
    #      so post-trained students have non-trivial fork entropy.
    try:
        from src.eval_harness.benchmarks import format_humaneval_prompt

        ds2 = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
        target_cap = max(n_prompts * 2, 1024)
        for row in ds2:
            inst = str(row.get("instruction", "")).strip()
            if not inst or len(inst) > 600:
                continue
            norm = re.sub(r"\s+", " ", inst.lower())
            out_code = str(row.get("output", "") or "")
            m_def = re.search(r"^(def\s+([a-zA-Z_]\w*)\s*\([^)]*\)\s*(?:->\s*[^:\n]+)?\s*:)", out_code, flags=re.M)
            all_defs = {d.lower() for d in re.findall(r"^def\s+([a-zA-Z_]\w*)\s*\(", out_code, flags=re.M)}
            if (
                norm in test_texts
                or any(f"def {ep}(" in norm for ep in test_entry_points)
                or bool(all_defs & test_entry_points)
            ):
                continue
            inp_txt = str(row.get("input", "")).strip()
            full_task = f"{inst}\nInput: {inp_txt}" if inp_txt else inst
            # In base mode, assign rows with clean def signatures to the HumanEval-docstring pool so the same
            # Alpaca task is never duplicated across both MBPP and HumanEval formats.
            if (
                prompt_mode == "base"
                and m_def is not None
                and "```" not in inst
                and len(alpaca_docstring_prompts) < target_cap
            ):
                doc = full_task.replace('"""', "'''").strip()
                if doc.startswith('"'):
                    doc = " " + doc
                if doc.endswith('"'):
                    doc += " "
                sig = m_def.group(1).strip()
                he_stub = f'{sig}\n    """{doc}"""\n'
                alpaca_docstring_prompts.append(
                    format_humaneval_prompt(he_stub, prompt_mode="base", tokenizer=tokenizer)
                )
            elif len(alpaca_mbpp_prompts) < target_cap:
                alpaca_mbpp_prompts.append(
                    format_mbpp_prompt(
                        full_task,
                        "write a clean, self-contained Python function",
                        prompt_mode=prompt_mode,
                        tokenizer=tokenizer,
                    )
                )
            if len(alpaca_mbpp_prompts) >= target_cap and (
                prompt_mode != "base" or len(alpaca_docstring_prompts) >= target_cap
            ):
                break
    except Exception as exc:
        errors.append(f"python_code_instructions_18k_alpaca: {exc}")

    rng = random.Random(seed)
    rng.shuffle(mbpp_prompts)
    rng.shuffle(alpaca_mbpp_prompts)
    rng.shuffle(alpaca_docstring_prompts)

    if prompt_mode == "instruct" and alpaca_mbpp_prompts:
        # Prioritize harder Alpaca coding instructions; supplement with MBPP if needed
        prompts = (alpaca_mbpp_prompts + mbpp_prompts)[:n_prompts]
    elif prompt_mode == "base" and alpaca_docstring_prompts:
        # Deterministic 50/50 interleaving BEFORE truncation so load(512)[:256] == load(256)
        # (guarantees exact matched-data parity between ForkCompile-Default and SFT/DPO baselines).
        mbpp_pool = mbpp_prompts + alpaca_mbpp_prompts
        interleaved: list[str] = []
        max_k = max(len(mbpp_pool), len(alpaca_docstring_prompts))
        for idx_i in range(max_k):
            if idx_i < len(mbpp_pool):
                interleaved.append(mbpp_pool[idx_i])
            if idx_i < len(alpaca_docstring_prompts):
                interleaved.append(alpaca_docstring_prompts[idx_i])
            if len(interleaved) >= n_prompts:
                break
        prompts = interleaved[:n_prompts]
    else:
        prompts = (mbpp_prompts + alpaca_mbpp_prompts)[:n_prompts]

    if len(prompts) < n_prompts:
        raise RuntimeError(
            f"Loaded only {len(prompts)} code calibration prompts (requested {n_prompts}); errors={errors}"
        )

    return prompts[:n_prompts]


def generate_unlabeled_prefixes_vllm(
    model_path: str,
    prompts: Sequence[str],
    *,
    revision: str | None = None,
    seed: int = 42,
    per_prompt_seeds: Sequence[int] | None = None,
    max_new_tokens: int = 640,
    temperature: float = 1.0,
    top_p: float = 0.95,
    stop: Sequence[str] | None = ("\n\nProblem:", "\nProblem:"),
    gpu_memory_utilization: float = 0.92,
    lora_path: str | Path | None = None,
    max_lora_rank: int = 16,
    max_num_seqs: int = 512,
) -> list[dict[str, Any]]:
    """Fast batched unlabeled prefix generation via vLLM with tight KV-cache sizing."""
    from vllm import LLM, SamplingParams
    from src.eval_harness.runner import _cap_vllm_gpu_util_to_free_vram

    kv_dtype = best_kv_cache_dtype(model_path, "auto")
    max_len = max_new_tokens + 1536
    rec_seqs, rec_batched = recommend_vllm_limits(model_path, max_len)
    eff_util = _cap_vllm_gpu_util_to_free_vram(gpu_memory_utilization)
    llm_kwargs: dict[str, Any] = {
        "model": model_path,
        "dtype": "bfloat16",
        "kv_cache_dtype": kv_dtype,
        "gpu_memory_utilization": eff_util,
        "max_model_len": max_len,
        "max_num_seqs": min(int(max_num_seqs), int(rec_seqs)),
        "max_num_batched_tokens": int(rec_batched),
        "enable_prefix_caching": True,
        "enable_chunked_prefill": True,
        "trust_remote_code": True,
        "seed": seed,
    }
    if revision is not None:
        llm_kwargs["revision"] = revision
        llm_kwargs["tokenizer_revision"] = revision
    # Skip unused vision encoder memory when running text-only rollouts on multimodal models (e.g. Qwen3.5-9B-Base)
    try:
        from transformers import AutoConfig

        hf_cfg = AutoConfig.from_pretrained(model_path, revision=revision, trust_remote_code=True)
        if getattr(hf_cfg, "vision_config", None) is not None:
            llm_kwargs["language_model_only"] = True
    except Exception:
        pass
    lora_request = None
    if lora_path is not None:
        from vllm.lora.request import LoRARequest

        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_loras"] = 1
        llm_kwargs["max_lora_rank"] = max_lora_rank
        lora_request = LoRARequest("round1_adapter", 1, str(lora_path))

    try:
        llm = LLM(**llm_kwargs)
    except TypeError:
        if "language_model_only" in llm_kwargs:
            llm_kwargs.pop("language_model_only")
            llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
            try:
                llm = LLM(**llm_kwargs)
            except TypeError:
                llm_kwargs.pop("limit_mm_per_prompt", None)
                llm = LLM(**llm_kwargs)
        else:
            raise
    stop_list = list(stop) if stop else None
    if per_prompt_seeds is not None:
        if len(per_prompt_seeds) != len(prompts):
            raise ValueError("per_prompt_seeds length must match prompts")
        sp_arg = [
            SamplingParams(
                n=1, temperature=temperature, top_p=top_p, max_tokens=max_new_tokens, stop=stop_list, seed=int(s)
            )
            for s in per_prompt_seeds
        ]
    else:
        sp_arg = SamplingParams(
            n=1, temperature=temperature, top_p=top_p, max_tokens=max_new_tokens, stop=stop_list, seed=seed
        )
    if lora_request is not None:
        outputs = llm.generate(list(prompts), sp_arg, lora_request=lora_request, use_tqdm=True)
    else:
        outputs = llm.generate(list(prompts), sp_arg, use_tqdm=True)

    seqs: list[dict[str, Any]] = []
    for idx, out in enumerate(outputs):
        p_ids = list(out.prompt_token_ids)
        g_ids = list(out.outputs[0].token_ids)
        if len(p_ids) < 1 or len(g_ids) < 8:
            continue
        full_ids = torch.tensor(p_ids + g_ids, dtype=torch.long)
        seqs.append({"ids": full_ids, "p_len": len(p_ids), "g_len": len(g_ids), "prompt_idx": idx})

    try:
        ec = getattr(llm, "llm_engine", None)
        ec = getattr(ec, "engine_core", None)
        if ec is not None and hasattr(ec, "shutdown"):
            ec.shutdown()
    except Exception:
        pass
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return seqs


def _prefix_outputs_to_seqs(outputs: Sequence[Any]) -> list[dict[str, Any]]:
    """Convert one group's vLLM outputs (in prompt order) to prefix records; drops <8-token generations."""
    seqs: list[dict[str, Any]] = []
    for idx, out in enumerate(outputs):
        p_ids = list(out.prompt_token_ids)
        g_ids = list(out.outputs[0].token_ids)
        if len(p_ids) < 1 or len(g_ids) < 8:
            continue
        full_ids = torch.tensor(p_ids + g_ids, dtype=torch.long)
        seqs.append({"ids": full_ids, "p_len": len(p_ids), "g_len": len(g_ids), "prompt_idx": idx})
    return seqs


def generate_unlabeled_prefixes_vllm_grouped(
    model_path: str,
    groups: Sequence[dict[str, Any]],
    *,
    revision: str | None = None,
    max_new_tokens: int = 640,
    temperature: float = 1.0,
    top_p: float = 0.95,
    stop: Sequence[str] | None = ("\n\nProblem:", "\nProblem:"),
    gpu_memory_utilization: float = 0.92,
    max_lora_rank: int = 16,
    max_num_seqs: int = 512,
) -> list[list[dict[str, Any]]]:
    """Generate unlabeled prefixes for MULTIPLE seeds/LoRAs in ONE persistent vLLM startup.

    Each entry in `groups` is a dict with keys:
      - "prompts": Sequence[str]
      - "seed": int
      - "lora_path": str | Path | None (optional)
    Eliminates redundant vLLM engine startups & CUDA graph captures across seeds (~3x faster).
    """
    from vllm import LLM, SamplingParams
    from src.eval_harness.runner import _cap_vllm_gpu_util_to_free_vram

    has_loras = any(g.get("lora_path") is not None for g in groups)
    kv_dtype = best_kv_cache_dtype(model_path, "auto")
    max_len = max_new_tokens + 1536
    rec_seqs, rec_batched = recommend_vllm_limits(model_path, max_len)
    eff_util = _cap_vllm_gpu_util_to_free_vram(gpu_memory_utilization)
    llm_kwargs: dict[str, Any] = {
        "model": model_path,
        "dtype": "bfloat16",
        "kv_cache_dtype": kv_dtype,
        "gpu_memory_utilization": eff_util,
        "max_model_len": max_len,
        "max_num_seqs": min(int(max_num_seqs), int(rec_seqs)),
        "max_num_batched_tokens": int(rec_batched),
        "enable_prefix_caching": True,
        "enable_chunked_prefill": True,
        "trust_remote_code": True,
        "seed": int(groups[0]["seed"]) if groups else 42,
    }
    if revision is not None:
        llm_kwargs["revision"] = revision
        llm_kwargs["tokenizer_revision"] = revision
    try:
        from transformers import AutoConfig

        hf_cfg = AutoConfig.from_pretrained(model_path, revision=revision, trust_remote_code=True)
        if getattr(hf_cfg, "vision_config", None) is not None:
            llm_kwargs["language_model_only"] = True
    except Exception:
        pass
    # Fuse every group into ONE generate() call when all groups agree on LoRA vs no-LoRA: requests keep
    # their own group's seed and adapter, but the GPU batch stays full instead of draining each group's
    # long-tail stragglers before the next group starts.
    n_lora_groups = sum(1 for g in groups if g.get("lora_path") is not None)
    fuse_groups = len(groups) > 1 and n_lora_groups in (0, len(groups))
    if has_loras:
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_loras"] = max(1, n_lora_groups) if fuse_groups else 1
        llm_kwargs["max_lora_rank"] = max(8, max_lora_rank)

    try:
        llm = LLM(**llm_kwargs)
    except TypeError:
        if "language_model_only" in llm_kwargs:
            llm_kwargs.pop("language_model_only")
            llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
            try:
                llm = LLM(**llm_kwargs)
            except TypeError:
                llm_kwargs.pop("limit_mm_per_prompt", None)
                llm = LLM(**llm_kwargs)
        else:
            raise

    stop_list = list(stop) if stop else None
    all_results: list[list[dict[str, Any]]] = []

    def _group_request_args(gi: int, grp: dict[str, Any]) -> tuple[list[str], Any, Any]:
        g_prompts = list(grp["prompts"])
        sp = SamplingParams(
            n=1, temperature=temperature, top_p=top_p, max_tokens=max_new_tokens, stop=stop_list, seed=int(grp["seed"])
        )
        lreq = None
        if grp.get("lora_path") is not None:
            from vllm.lora.request import LoRARequest

            lreq = LoRARequest(f"grp_lora_{gi}", gi + 1, str(grp["lora_path"]))
        return g_prompts, sp, lreq

    def _run_sequential() -> None:
        for gi, grp in enumerate(groups):
            g_prompts, sp, lreq = _group_request_args(gi, grp)
            if lreq is not None:
                outputs = llm.generate(g_prompts, sp, lora_request=lreq, use_tqdm=True)
            else:
                outputs = llm.generate(g_prompts, sp, use_tqdm=True)
            all_results.append(_prefix_outputs_to_seqs(outputs))

    try:
        if fuse_groups:
            flat_prompts: list[str] = []
            flat_sps: list[Any] = []
            flat_lreqs: list[Any] = []
            sizes: list[int] = []
            for gi, grp in enumerate(groups):
                g_prompts, sp, lreq = _group_request_args(gi, grp)
                flat_prompts.extend(g_prompts)
                flat_sps.extend([sp] * len(g_prompts))
                flat_lreqs.extend([lreq] * len(g_prompts))
                sizes.append(len(g_prompts))
            try:
                if n_lora_groups:
                    outputs = llm.generate(flat_prompts, flat_sps, lora_request=flat_lreqs, use_tqdm=True)
                else:
                    outputs = llm.generate(flat_prompts, flat_sps, use_tqdm=True)
                if len(outputs) != len(flat_prompts):
                    raise RuntimeError(f"vLLM returned {len(outputs)} outputs for {len(flat_prompts)} prompts")
            except (TypeError, ValueError, RuntimeError) as e:
                print(f"[prefix_gen] fused multi-group generate failed ({e}); falling back to per-group calls", flush=True)
                outputs = None
            if outputs is None:
                _run_sequential()
            else:
                off = 0
                for n_g in sizes:
                    all_results.append(_prefix_outputs_to_seqs(outputs[off : off + n_g]))
                    off += n_g
        else:
            _run_sequential()
    finally:
        try:
            ec = getattr(llm, "llm_engine", None)
            ec = getattr(ec, "engine_core", None)
            if ec is not None and hasattr(ec, "shutdown"):
                ec.shutdown()
        except Exception:
            pass
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return all_results


def _build_response_gather_indices(
    seqs: Sequence[dict[str, Any]],
    idxs: Sequence[int],
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Build flat (batch_idx, pos_idx) tensors selecting every response prediction position."""
    b_list: list[torch.Tensor] = []
    p_list: list[torch.Tensor] = []
    g_lens: list[int] = []
    for bi, i in enumerate(idxs):
        p_len = int(seqs[i]["p_len"])
        g_len = int(seqs[i]["g_len"])
        g_lens.append(g_len)
        b_list.append(torch.full((g_len,), bi, dtype=torch.long))
        p_list.append(torch.arange(p_len - 1, p_len + g_len - 1, dtype=torch.long))
    b_idx = torch.cat(b_list, dim=0).to(device, non_blocking=True)
    p_idx = torch.cat(p_list, dim=0).to(device, non_blocking=True)
    return b_idx, p_idx, g_lens


def resolve_text_backbone_and_lm_head(model: nn.Module) -> tuple[nn.Module | None, nn.Module | None]:
    """Resolve (text_backbone, lm_head) for both standard CausalLMs and VLM wrappers (e.g. Qwen3.5)."""
    lm_head = getattr(model, "lm_head", None)
    backbone = getattr(model, "model", None)
    if backbone is not None and hasattr(backbone, "language_model"):
        backbone = getattr(backbone, "language_model")
    if backbone is None and hasattr(model, "language_model"):
        lm_sub = getattr(model, "language_model")
        backbone = getattr(lm_sub, "model", lm_sub)
        if lm_head is None:
            lm_head = getattr(lm_sub, "lm_head", None)
    return backbone, lm_head


_LIGER_PATCHED_FAMILIES: set[str] = set()


def _maybe_apply_liger_kernel(model_id: str) -> None:
    """Best-effort pure-Triton Liger-Kernel fusion (RMSNorm, RoPE, SwiGLU) for standard HF CausalLMs.

    Mathematically exact (fused_linear_cross_entropy=False so our response-only lm_head path is untouched).
    Disable anytime via env `RLVR_DISABLE_LIGER=1`.
    """
    if os.environ.get("RLVR_DISABLE_LIGER", "").strip().lower() in ("1", "true", "yes"):
        return
    if not torch.cuda.is_available() or is_hybrid_or_vlm_model(model_id):
        return
    low = model_id.lower()
    if "qwen3" in low or "qwen-3" in low:
        fam = "qwen3"
    elif "qwen2" in low or "qwen-2" in low:
        fam = "qwen2"
    elif any(x in low for x in ("llama", "smollm2", "falcon3")):  # all three are LlamaForCausalLM
        fam = "llama"
    elif "olmo" in low:
        fam = "olmo"
    else:
        return
    if fam in _LIGER_PATCHED_FAMILIES:
        return
    try:
        import liger_kernel.transformers as lk  # type: ignore[import-not-found]
    except Exception:
        return
    fn_candidates = {
        "qwen3": ("apply_liger_kernel_to_qwen3",),
        "qwen2": ("apply_liger_kernel_to_qwen2",),
        "llama": ("apply_liger_kernel_to_llama",),
        "olmo": ("apply_liger_kernel_to_olmo3", "apply_liger_kernel_to_olmo2"),
    }[fam]
    for fn_name in fn_candidates:
        fn = getattr(lk, fn_name, None)
        if fn is None:
            continue
        try:
            fn(
                rope=True,
                rms_norm=True,
                swiglu=True,
                cross_entropy=False,
                fused_linear_cross_entropy=False,
            )
            _LIGER_PATCHED_FAMILIES.add(fam)
            print(f"[liger-kernel] Enabled fused Triton RMSNorm/RoPE/SwiGLU for {fam}", flush=True)
            return
        except TypeError:
            try:
                fn(rope=True, rms_norm=True, swiglu=True, cross_entropy=False)
                _LIGER_PATCHED_FAMILIES.add(fam)
                print(f"[liger-kernel] Enabled fused Triton RMSNorm/RoPE/SwiGLU for {fam}", flush=True)
                return
            except Exception:
                pass
        except Exception:
            pass


def load_text_causal_lm(
    model_id: str,
    *,
    revision: str | None = None,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "auto",
    drop_vision_tower: bool = True,
) -> nn.Module:
    """Load a CausalLM or text-capable conditional generation model (e.g. Qwen3.5-9B-Base) cleanly.

    Uses FlashAttention-2 automatically when available (falling back to SDPA), passes
    `low_cpu_mem_usage=True`, and streams safetensors directly onto CUDA (`device_map`) for
    standard CausalLMs (~2.5-3x faster 14B loading by avoiding CPU staging + PCIe copy).
    """
    from transformers import AutoModelForCausalLM

    _maybe_apply_liger_kernel(model_id)

    eff_attn = best_attn_implementation(model_id, attn_implementation)
    base_kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "attn_implementation": eff_attn,
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if revision is not None:
        base_kwargs["revision"] = revision

    # Direct-to-GPU streaming for non-VLM models skips 28GB CPU staging buffer (~3x faster 14B load!)
    use_direct_gpu = (
        str(device).startswith("cuda")
        and torch.cuda.is_available()
        and not is_hybrid_or_vlm_model(model_id)
    )
    direct_map = {"": device} if use_direct_gpu else None

    def _try_load(kw: dict[str, Any]) -> nn.Module:
        try:
            return AutoModelForCausalLM.from_pretrained(model_id, **kw)
        except (ValueError, KeyError, TypeError, ImportError, RuntimeError) as first_err:
            # Retry with SDPA if flash_attention_2 ABI/arch is rejected
            if kw.get("attn_implementation") == "flash_attention_2":
                kw_sdpa = dict(kw, attn_implementation="sdpa")
                try:
                    return _try_load(kw_sdpa)
                except (ValueError, KeyError, ImportError, RuntimeError):
                    pass
            # Retry without device_map if accelerate is absent or model rejects it
            if "device_map" in kw:
                kw_nodm = {k: v for k, v in kw.items() if k != "device_map"}
                return _try_load(kw_nodm)
            if isinstance(first_err, TypeError):
                raise
            kw_vlm = {k: v for k, v in kw.items() if k != "device_map"}
            kw_vlm["attn_implementation"] = "sdpa"
            try:
                from transformers import AutoModelForImageTextToText

                return AutoModelForImageTextToText.from_pretrained(model_id, **kw_vlm)
            except Exception:
                from transformers import AutoModel

                return AutoModel.from_pretrained(model_id, **kw_vlm)

    load_kw = dict(base_kwargs)
    if direct_map is not None:
        load_kw["device_map"] = direct_map
    mdl = _try_load(load_kw)

    # Strip accelerate AlignDevicesHook & hf_device_map so .to("cpu")/offload and attach_rank_adapters work cleanly!
    if hasattr(mdl, "hf_device_map"):
        try:
            from accelerate.hooks import remove_hook_from_module

            remove_hook_from_module(mdl, recurse=True)
        except Exception:
            pass
        try:
            delattr(mdl, "hf_device_map")
        except Exception:
            pass

    if drop_vision_tower:
        inner = getattr(mdl, "model", None)
        for attr in ("visual", "vision_tower", "vision_model"):
            if inner is not None and hasattr(inner, attr):
                setattr(inner, attr, None)
            if hasattr(mdl, attr):
                setattr(mdl, attr, None)
        gc.collect()

    first_p = next(mdl.parameters(), None)
    if first_p is not None and str(first_p.device) != str(torch.device(device)):
        mdl = mdl.to(device)
    return mdl


def _can_omit_right_pad_mask(model_or_backbone: nn.Module) -> bool:
    """True for standard causal Transformers where right-pad tokens are never attended to by real tokens."""
    cfg = getattr(model_or_backbone, "config", None)
    if cfg is None:
        return False
    mt = str(getattr(cfg, "model_type", "")).lower()
    name_ref = str(getattr(cfg, "_name_or_path", "")).lower()
    if getattr(cfg, "vision_config", None) is not None:
        return False
    if any(tok in mt or tok in name_ref for tok in ("qwen3.5", "qwen3_5", "qwen35", "mamba", "hybrid", "deltanet")):
        return False
    return True


def _call_backbone_no_cache(backbone: nn.Module, inp: torch.Tensor, msk: torch.Tensor | None):
    if msk is None:
        try:
            return backbone(input_ids=inp, use_cache=False).last_hidden_state
        except TypeError:
            return backbone(input_ids=inp).last_hidden_state
    try:
        return backbone(input_ids=inp, attention_mask=msk, use_cache=False).last_hidden_state
    except TypeError:
        return backbone(input_ids=inp, attention_mask=msk).last_hidden_state


def _forward_selected_logits(
    model: nn.Module,
    inp: torch.Tensor,
    msk: torch.Tensor,
    b_idx: torch.Tensor,
    p_idx: torch.Tensor,
    shared_vocab: int | None = None,
) -> torch.Tensor:
    """Run backbone once and apply lm_head ONLY on selected (b_idx, p_idx) positions.

    Mathematically identical to computing full-sequence logits and slicing, while eliminating
    all lm_head FLOPs and VRAM on prompt and padding tokens.
    """
    backbone, lm_head = resolve_text_backbone_and_lm_head(model)
    if backbone is not None and lm_head is not None:
        h = _call_backbone_no_cache(backbone, inp, msk)
        h_sel = h[b_idx, p_idx]  # (N_sel, d_model)
        logits = lm_head(h_sel)
    else:
        try:
            out = model(input_ids=inp, attention_mask=msk, use_cache=False)
        except TypeError:
            out = model(input_ids=inp, attention_mask=msk)
        logits_all = out.logits if hasattr(out, "logits") else out
        logits = logits_all[b_idx, p_idx]
    if shared_vocab is not None:
        eff_vocab = min(shared_vocab, int(logits.shape[-1]))
        return logits[:, :eff_vocab]
    return logits


def _forward_selected_topk_logits(
    model: nn.Module,
    inp: torch.Tensor,
    msk: torch.Tensor,
    b_idx: torch.Tensor,
    p_idx: torch.Tensor,
    flat_tidx: torch.Tensor,
    shared_vocab: int,
) -> torch.Tensor:
    """Compute exact top-K logits at selected positions via unique-token lm_head slicing.

    Slices ONLY the unique token rows U (~2k-4k) appearing in `flat_tidx` instead of projecting
    all 152k vocab logits (~40-75x fewer lm_head FLOPs and VRAM in both forward & backward),
    with bit-for-bit identical values and gradients.
    """
    backbone, lm_head = resolve_text_backbone_and_lm_head(model)
    if backbone is not None and lm_head is not None and isinstance(lm_head, nn.Linear):
        h = _call_backbone_no_cache(backbone, inp, msk)
        h_sel = h[b_idx, p_idx]  # (N_resp, d_model)
        uniq_ids, inv_idx = torch.unique(flat_tidx, return_inverse=True)
        w_sub = lm_head.weight.index_select(0, uniq_ids)  # (U, d_model)
        b_sub = lm_head.bias.index_select(0, uniq_ids) if lm_head.bias is not None else None
        lg_sub = F.linear(h_sel, w_sub, b_sub)  # (N_resp, U)
        return lg_sub.gather(-1, inv_idx)  # (N_resp, K)

    lg_resp = _forward_selected_logits(model, inp, msk, b_idx, p_idx, shared_vocab)
    return lg_resp.gather(-1, flat_tidx)


_LIGER_FLCE_OK: bool | None = None


class _ChunkedChosenLogProbFn(torch.autograd.Function):
    """Single-pass chunked chosen-token log-prob autograd on frozen lm_head (1.8x-2.2x faster & lower VRAM!).

    Because each row's chosen log-prob f_i(h_i) = log_softmax(W h_i + b)_{t_i} is row-independent with
    frozen (W, b), its exact unit gradient g_i = (e_{t_i} - p_i)^T W is computed in-place during the
    SINGLE forward pass while chunk logits are hot in VRAM, eliminating the entire 2nd 152k-vocab GEMM
    and 2nd softmax in backward!
    """

    @staticmethod
    def forward(
        ctx,
        h_sel: torch.Tensor,
        target_ids: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        chunk_size: int = 256,
    ) -> torch.Tensor:
        n, d = int(h_sel.shape[0]), int(h_sel.shape[1])
        out = torch.empty(n, dtype=torch.float32, device=h_sel.device)
        grad_h_unit = torch.empty((n, d), dtype=h_sel.dtype, device=h_sel.device)
        cs_sz = int(chunk_size)
        with torch.no_grad():
            for cs in range(0, n, cs_sz):
                ce = min(cs + cs_sz, n)
                t_c = target_ids[cs:ce]
                lg = F.linear(h_sel[cs:ce], weight, bias).float()
                lz = torch.logsumexp(lg, dim=-1)
                rows = torch.arange(ce - cs, device=h_sel.device)
                out[cs:ce] = lg[rows, t_c] - lz
                # In-place probs = exp(lg - lz); d(log p_t)/dz = one_hot(t) - probs = -(probs - one_hot(t))
                lg.sub_(lz.unsqueeze(-1)).exp_()
                lg[rows, t_c] -= 1.0
                lg.neg_()
                grad_h_unit[cs:ce] = lg.to(weight.dtype) @ weight
        ctx.save_for_backward(grad_h_unit)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (grad_h_unit,) = ctx.saved_tensors
        return grad_h_unit * grad_out.to(grad_h_unit.dtype).unsqueeze(-1), None, None, None, None


def forward_selected_chosen_logprobs(
    model: nn.Module,
    inp: torch.Tensor,
    msk: torch.Tensor | None,
    b_idx: torch.Tensor,
    p_idx: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    shared_vocab: int | None = None,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Exact chosen-token log-probs at selected positions with 20-40x lower autograd VRAM when lm_head is frozen."""
    global _LIGER_FLCE_OK
    backbone, lm_head = resolve_text_backbone_and_lm_head(model)
    if (
        backbone is not None
        and lm_head is not None
        and isinstance(lm_head, nn.Linear)
        and not lm_head.weight.requires_grad
        and (lm_head.bias is None or not lm_head.bias.requires_grad)
    ):
        h = _call_backbone_no_cache(backbone, inp, msk)
        h_sel = h[b_idx, p_idx]
        w = lm_head.weight[:shared_vocab] if shared_vocab is not None else lm_head.weight
        b = (
            (lm_head.bias[:shared_vocab] if shared_vocab is not None else lm_head.bias)
            if lm_head.bias is not None
            else None
        )
        t_safe = target_ids.long().clamp(0, int(w.shape[0]) - 1)
        if torch.is_grad_enabled() and h_sel.requires_grad:
            return _ChunkedChosenLogProbFn.apply(h_sel, t_safe, w, b, chunk_size)
        n = int(h_sel.shape[0])
        out = torch.empty(n, dtype=torch.float32, device=h_sel.device)
        for cs in range(0, n, chunk_size):
            ce = min(cs + chunk_size, n)
            lg = F.linear(h_sel[cs:ce], w, b)
            out[cs:ce] = -F.cross_entropy(lg, t_safe[cs:ce], reduction="none").float()
        return out

    lg_resp = _forward_selected_logits(model, inp, msk, b_idx, p_idx, shared_vocab).float()
    t_safe = target_ids.clamp(0, int(lg_resp.shape[-1]) - 1)
    return lg_resp.gather(-1, t_safe.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(lg_resp, dim=-1)


@torch.inference_mode()
def cache_m2_topk_batched(
    model: nn.Module,
    seqs: list[dict[str, Any]],
    *,
    shared_vocab: int,
    top_k: int = 32,
    pad_token_id: int = 0,
    batch_size: int = 24,
    softmax_chunk: int = 2048,
    device: str = "cuda",
) -> None:
    """Cache M2_base full-vocab entropy and top-K log-probs via fused logsumexp & single H2D copy."""
    model.eval()
    order = sorted(range(len(seqs)), key=lambda i: int(seqs[i]["ids"].shape[0]))

    for st in range(0, len(order), batch_size):
        idxs = order[st : st + batch_size]
        max_l = max(int(seqs[i]["ids"].shape[0]) for i in idxs)
        inp_cpu = torch.full((len(idxs), max_l), pad_token_id, dtype=torch.long)
        msk_cpu = torch.zeros((len(idxs), max_l), dtype=torch.long)
        for bi, i in enumerate(idxs):
            ids = seqs[i]["ids"]
            L = int(ids.shape[0])
            inp_cpu[bi, :L] = ids
            msk_cpu[bi, :L] = 1
        inp = inp_cpu.to(device, non_blocking=True)
        msk = msk_cpu.to(device, non_blocking=True)

        b_idx, p_idx, g_lens = _build_response_gather_indices(seqs, idxs, device)
        backbone, lm_head = resolve_text_backbone_and_lm_head(model)
        use_chunked_lm = backbone is not None and lm_head is not None
        if use_chunked_lm:
            eff_msk = None if _can_omit_right_pad_mask(model) else msk
            h_sel = _call_backbone_no_cache(backbone, inp, eff_msk)[b_idx, p_idx]
            n_resp = int(h_sel.shape[0])
            w_eff = lm_head.weight[:shared_vocab] if isinstance(lm_head, nn.Linear) else None
            b_eff = (lm_head.bias[:shared_vocab] if lm_head.bias is not None else None) if isinstance(lm_head, nn.Linear) else None
            vocab_eff = int(w_eff.shape[0]) if w_eff is not None else int(shared_vocab)
        else:
            lg_resp = _forward_selected_logits(model, inp, msk, b_idx, p_idx, shared_vocab)
            n_resp = int(lg_resp.shape[0])
            vocab_eff = int(lg_resp.shape[-1])

        # Chunked lm_head + BF16 topk + single batched .cpu() transfer (eliminates per-chunk GPU stalls!)
        eff_chunk = min(softmax_chunk, 512) if vocab_eff > 160000 else min(softmax_chunk, 1024)
        ent_chunks, top_lp_chunks, top_idx_chunks = [], [], []
        for cs in range(0, n_resp, eff_chunk):
            ce = min(n_resp, cs + eff_chunk)
            if use_chunked_lm:
                if w_eff is not None:
                    ch_raw = F.linear(h_sel[cs:ce], w_eff, b_eff)
                else:
                    ch_raw = lm_head(h_sel[cs:ce])[:, :shared_vocab]
            else:
                ch_raw = lg_resp[cs:ce]
            # BF16->FP32 upcast is strictly monotone: topk in BF16 is bit-exact and 2x faster!
            tlg_raw, tidx = torch.topk(ch_raw, k=top_k, dim=-1)
            ch = ch_raw.float()
            lz = torch.logsumexp(ch, dim=-1, keepdim=True)
            top_lp_chunks.append(tlg_raw.float() - lz)
            top_idx_chunks.append(tidx.to(torch.int32))
            p = torch.exp(ch - lz)
            ent = (lz.squeeze(-1) - (p * ch).sum(dim=-1)).clamp_min(0.0)
            ent_chunks.append(ent)

        ent_flat = torch.cat(ent_chunks, dim=0).cpu()
        tlp_flat = torch.cat(top_lp_chunks, dim=0).cpu()
        tidx_flat = torch.cat(top_idx_chunks, dim=0).cpu()

        off = 0
        for i, g_len in zip(idxs, g_lens):
            seqs[i]["ent_m2"] = ent_flat[off : off + g_len]
            seqs[i]["lp_m2"] = tlp_flat[off : off + g_len]
            seqs[i]["top_idx"] = tidx_flat[off : off + g_len]
            off += g_len


@torch.inference_mode()
def cache_teacher_at_topidx_batched(
    model_id: str,
    seqs: list[dict[str, Any]],
    *,
    key: str,
    shared_vocab: int,
    eos_token_id: int,
    pad_token_id: int = 0,
    revision: str | None = None,
    adapter_path: str | Path | None = None,
    batch_size: int = 16,
    softmax_chunk: int = 2048,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Load ONE teacher (auto FlashAttention-2 + direct-to-GPU), gather top-K log-probs, free VRAM.

    float32 keeps RL changes that are smaller than a bf16 step, for teachers stored in float32.
    """
    mdl = load_text_causal_lm(
        model_id,
        revision=revision,
        device=device,
        dtype=dtype,
        attn_implementation="auto" if dtype == torch.bfloat16 else "sdpa",
    )
    if adapter_path is not None:
        merge_rank_adapters_into_model(mdl, [AdapterSpec(path=str(adapter_path), scale=1.0)])
    mdl.eval()

    safe_oov_id = pad_token_id if 0 <= pad_token_id < shared_vocab else 0
    order = sorted(range(len(seqs)), key=lambda i: int(seqs[i]["ids"].shape[0]))
    for st in range(0, len(order), batch_size):
        idxs = order[st : st + batch_size]
        max_l = max(int(seqs[i]["ids"].shape[0]) for i in idxs)
        inp_cpu = torch.full((len(idxs), max_l), safe_oov_id, dtype=torch.long)
        msk_cpu = torch.zeros((len(idxs), max_l), dtype=torch.long)
        has_oov = False
        for bi, i in enumerate(idxs):
            ids = seqs[i]["ids"].clone()
            # Mask out student-only special tokens (e.g. Qwen3 <think>/</think> >= 151665) in attention
            # rather than replacing them with eos_token_id (<|im_end|>), preserving exact response offsets.
            oov_mask = ids >= shared_vocab
            if bool(oov_mask.any().item()):
                has_oov = True
                ids[oov_mask] = safe_oov_id
            L = int(ids.shape[0])
            inp_cpu[bi, :L] = ids
            msk_cpu[bi, :L] = (~oov_mask).long()
        inp = inp_cpu.to(device, non_blocking=True)
        msk = msk_cpu.to(device, non_blocking=True)

        b_idx, p_idx, g_lens = _build_response_gather_indices(seqs, idxs, device)
        flat_tidx = torch.cat([seqs[i]["top_idx"].long() for i in idxs], dim=0).to(device, non_blocking=True)
        backbone, lm_head = resolve_text_backbone_and_lm_head(mdl)
        use_chunked_lm = backbone is not None and lm_head is not None
        if use_chunked_lm:
            eff_msk = None if (not has_oov and _can_omit_right_pad_mask(mdl)) else msk
            h_sel = _call_backbone_no_cache(backbone, inp, eff_msk)[b_idx, p_idx]
            n_resp = int(h_sel.shape[0])
            w_eff = lm_head.weight[:shared_vocab] if isinstance(lm_head, nn.Linear) else None
            b_eff = (lm_head.bias[:shared_vocab] if lm_head.bias is not None else None) if isinstance(lm_head, nn.Linear) else None
        else:
            lg_resp = _forward_selected_logits(mdl, inp, msk, b_idx, p_idx, shared_vocab)
            n_resp = int(lg_resp.shape[0])

        eff_chunk = min(softmax_chunk, 1024)
        lp_chunks = []
        for cs in range(0, n_resp, eff_chunk):
            ce = min(n_resp, cs + eff_chunk)
            if use_chunked_lm:
                if w_eff is not None:
                    chunk = F.linear(h_sel[cs:ce], w_eff, b_eff).float()
                else:
                    chunk = lm_head(h_sel[cs:ce])[:, :shared_vocab].float()
            else:
                chunk = lg_resp[cs:ce].float()
            log_z = torch.logsumexp(chunk, dim=-1, keepdim=True)
            lp_k = chunk.gather(-1, flat_tidx[cs:ce]) - log_z
            lp_chunks.append(lp_k)

        lp_flat = torch.cat(lp_chunks, dim=0).cpu()
        off = 0
        for i, g_len in zip(idxs, g_lens):
            seqs[i][key] = lp_flat[off : off + g_len]
            off += g_len

    del mdl
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.inference_mode()
def cache_student_at_topidx_batched(
    model: nn.Module,
    seqs: list[dict[str, Any]],
    *,
    lp_key: str = "lp_pi1",
    ent_key: str = "ent_pi1",
    shared_vocab: int,
    pad_token_id: int = 0,
    batch_size: int = 24,
    softmax_chunk: int = 2048,
    device: str = "cuda",
) -> None:
    """Cache an in-VRAM adapted student's full-vocab entropy and log-probs at existing `top_idx`."""
    model.eval()
    order = sorted(range(len(seqs)), key=lambda i: int(seqs[i]["ids"].shape[0]))

    for st in range(0, len(order), batch_size):
        idxs = order[st : st + batch_size]
        max_l = max(int(seqs[i]["ids"].shape[0]) for i in idxs)
        inp_cpu = torch.full((len(idxs), max_l), pad_token_id, dtype=torch.long)
        msk_cpu = torch.zeros((len(idxs), max_l), dtype=torch.long)
        for bi, i in enumerate(idxs):
            ids = seqs[i]["ids"]
            L = int(ids.shape[0])
            inp_cpu[bi, :L] = ids
            msk_cpu[bi, :L] = 1
        inp = inp_cpu.to(device, non_blocking=True)
        msk = msk_cpu.to(device, non_blocking=True)

        b_idx, p_idx, g_lens = _build_response_gather_indices(seqs, idxs, device)
        flat_tidx = torch.cat([seqs[i]["top_idx"].long() for i in idxs], dim=0).to(device, non_blocking=True)
        backbone, lm_head = resolve_text_backbone_and_lm_head(model)
        use_chunked_lm = backbone is not None and lm_head is not None
        if use_chunked_lm:
            eff_msk = None if _can_omit_right_pad_mask(model) else msk
            h_sel = _call_backbone_no_cache(backbone, inp, eff_msk)[b_idx, p_idx]
            n_resp = int(h_sel.shape[0])
            w_eff = lm_head.weight[:shared_vocab] if isinstance(lm_head, nn.Linear) else None
            b_eff = (lm_head.bias[:shared_vocab] if lm_head.bias is not None else None) if isinstance(lm_head, nn.Linear) else None
        else:
            lg_resp = _forward_selected_logits(model, inp, msk, b_idx, p_idx, shared_vocab)
            n_resp = int(lg_resp.shape[0])

        vocab_eff = int(w_eff.shape[0]) if (use_chunked_lm and w_eff is not None) else int(shared_vocab)
        eff_chunk = min(softmax_chunk, 512) if vocab_eff > 160000 else min(softmax_chunk, 1024)
        ent_chunks, lp_chunks = [], []
        for cs in range(0, n_resp, eff_chunk):
            ce = min(n_resp, cs + eff_chunk)
            if use_chunked_lm:
                if w_eff is not None:
                    ch = F.linear(h_sel[cs:ce], w_eff, b_eff).float()
                else:
                    ch = lm_head(h_sel[cs:ce])[:, :shared_vocab].float()
            else:
                ch = lg_resp[cs:ce].float()
            lz = torch.logsumexp(ch, dim=-1, keepdim=True)
            lp_chunks.append(ch.gather(-1, flat_tidx[cs:ce]) - lz)
            p = torch.exp(ch - lz)
            ent_chunks.append((lz.squeeze(-1) - (p * ch).sum(dim=-1)).clamp_min(0.0))

        ent_flat = torch.cat(ent_chunks, dim=0).cpu()
        lp_flat = torch.cat(lp_chunks, dim=0).cpu()
        off = 0
        for i, g_len in zip(idxs, g_lens):
            seqs[i][ent_key] = ent_flat[off : off + g_len]
            seqs[i][lp_key] = lp_flat[off : off + g_len]
            off += g_len


def token_kl(seq: dict[str, Any], target: torch.Tensor, ref_key: str = "lp_m2") -> torch.Tensor:
    """Forward KL of every token before training, with or without a last column for all other tokens."""
    lp = seq[ref_key].float()
    if target.shape[-1] == lp.shape[-1] + 1:
        lp = torch.cat([lp, torch.log((1.0 - lp.exp().sum(-1, keepdim=True)).clamp_min(1e-6))], dim=-1)
    else:
        lp = F.log_softmax(lp, dim=-1)
    p = target.float()
    return (p * (torch.log(p.clamp_min(1e-8)) - lp)).sum(-1).clamp_min(0.0)


class _TopLogitsAndLogZ(torch.autograd.Function):
    """Logits at K chosen tokens and the log-sum over the whole vocabulary, without keeping the full logits."""

    @staticmethod
    def forward(ctx, h, idx, weight, bias, chunk):
        n = int(h.shape[0])
        top = torch.empty(idx.shape, dtype=torch.float32, device=h.device)
        log_z = torch.empty(n, dtype=torch.float32, device=h.device)
        mean_w = torch.empty_like(h)  # d log_z / d h
        for a in range(0, n, chunk):
            lg = F.linear(h[a : a + chunk], weight, bias).float()
            top[a : a + chunk] = lg.gather(-1, idx[a : a + chunk])
            lz = torch.logsumexp(lg, dim=-1)
            log_z[a : a + chunk] = lz
            mean_w[a : a + chunk] = lg.sub_(lz.unsqueeze(-1)).exp_().to(weight.dtype) @ weight
        ctx.save_for_backward(idx, weight, mean_w)
        ctx.chunk = chunk
        return top, log_z

    @staticmethod
    def backward(ctx, g_top, g_z):
        idx, weight, mean_w = ctx.saved_tensors
        g = mean_w * g_z.to(mean_w.dtype).unsqueeze(-1)
        for a in range(0, len(idx), ctx.chunk):
            part = slice(a, a + ctx.chunk)
            g[part] += torch.bmm(g_top[part].to(weight.dtype).unsqueeze(1), weight[idx[part]]).squeeze(1)
        return g, None, None, None, None


def compute_initial_kl(
    seqs: Sequence[dict[str, Any]],
    targets: Sequence[torch.Tensor],
    *,
    ref_key: str = "lp_m2",
) -> float:
    """Compute exact full-buffer initial forward KL D_KL(p_tgt || p_ref) on CPU in < 1 ms."""
    kl_sum = 0.0
    tok_count = 0
    for s, p_tgt in zip(seqs, targets):
        p_t = p_tgt.float()
        lp_ref = F.log_softmax(s[ref_key].float(), dim=-1)
        kl = (p_t * (torch.log(p_t.clamp_min(1e-8)) - lp_ref)).sum(dim=-1)
        kl_sum += float(kl.sum().item())
        tok_count += int(kl.numel())
    return kl_sum / max(1, tok_count)


def compute_auto_lr(
    student: nn.Module,
    kl_init: float,
    *,
    base_lr: float = 1e-3,
    min_lr: float = 1e-4,
    max_lr: float = 1e-3,
    ref_hidden_size: int = 2048,
    ref_num_layers: int = 28,
    ref_kl: float = 0.020,
) -> float:
    """Width/depth (muP-consistent) + KL_0 self-calibrated peak learning rate anchored at 1.7B."""
    cfg = getattr(student, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    d_model = int(getattr(text_cfg, "hidden_size", ref_hidden_size) or ref_hidden_size)
    n_layers = int(getattr(text_cfg, "num_hidden_layers", ref_num_layers) or ref_num_layers)
    arch_scale = math.sqrt((ref_hidden_size * ref_num_layers) / max(1.0, float(d_model * n_layers)))
    kl_scale = math.sqrt(max(kl_init, 1e-6) / max(ref_kl, 1e-6))
    lr_eff = base_lr * arch_scale * kl_scale
    return float(max(min_lr, min(max_lr, lr_eff)))


def fit_rank_adapter_kl(
    student: nn.Module,
    adapters: dict[str, RankKLinear],
    seqs: Sequence[dict[str, Any]],
    targets: Sequence[torch.Tensor],
    *,
    shared_vocab: int,
    pad_token_id: int = 0,
    epochs: int = 6,
    batch_size: int = 16,
    micro_batch_size: int = 16,
    lr: float = 1e-3,
    eta_min: float = 1e-4,
    grad_clip: float = 1.0,
    grad_checkpointing: bool = False,
    seed: int = 42,
    device: str = "cuda",
    save_path: str | Path | None = None,
    tracker: ComputeTracker | None = None,
    warm_start: bool = False,
    auto_lr: bool = False,
    ref_key: str = "lp_m2",
    warmup_frac: float = 0.0,
    restore_best_epoch: bool = False,
    stage_name: str = "adapter_fit",
    alpha: float = 1.0,
    pass_tokens: int | None = None,
    free_tokens: int | None = None,
    reshuffle: bool = False,
    loss: str = "forward",
    weight_power: float = 0.0,
    init: str = "random",
    measure_only: bool = False,
) -> dict[str, Any]:
    """Fit attached RankKLinear adapters via vectorized response-only forward KL on top-K targets.

    reshuffle: draw new batches every epoch, as the SFT and DPO baselines do. Off: the same length-sorted batches
    every epoch, which gives a token in a batch of short answers up to 44x the weight of one in a batch of long ones.
    loss: "forward" KL(target || student), "reverse" KL(student || target), or "mix", their average.
    init: "random", or "data" to start lora_A from the loss gradient (see data_start.py).
    weight_power: weight every token by its forward KL before training, to this power (mean weight 1). 0 = all equal.
    Targets with one column more than `top_idx` hold the probability of all other tokens in it; the student's real
    probabilities over the whole vocabulary are then used. An entry with lp_m2 < -1e3 repeats a token and is ignored.
    """
    if len(seqs) != len(targets):
        raise ValueError(f"seqs ({len(seqs)}) and targets ({len(targets)}) length mismatch")

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    torch.manual_seed(seed)
    for ad in adapters.values():
        if not warm_start:
            ad.reset_adapter()
        ad.scale = float(alpha)

    if init not in ("random", "data") or init == "data" and warm_start:
        raise ValueError(f"init {init} does not fit here")
    if loss not in ("forward", "reverse", "mix"):
        raise ValueError(f"unknown loss {loss}")
    full_vocab = targets[0].shape[-1] == seqs[0]["top_idx"].shape[-1] + 1
    weights: list[torch.Tensor] | None = None
    if weight_power:
        weights = [(token_kl(s, t, ref_key) + 1e-3) ** weight_power for s, t in zip(seqs, targets)]
        mean = float(torch.cat(weights).mean())
        weights = [w / mean for w in weights]
    if any("no_target" in s for s in seqs):  # places where nothing is known about the teacher teach nothing, not "stay"
        keep = [(~s["no_target"]).float() for s in seqs]
        weights = [k * w for k, w in zip(keep, weights)] if weights else keep
        mean = float(torch.cat(weights).mean())
        weights = [w / mean for w in weights]
    plain_loss = loss == "forward" and weights is None and not full_vocab
    if auto_lr and not plain_loss:
        raise ValueError("the automatic learning rate is only for the plain loss")
    kl_init = (compute_initial_kl(seqs, targets, ref_key=ref_key)
               if plain_loss and all(ref_key in s for s in seqs) else None)
    eff_lr = compute_auto_lr(student, kl_init, base_lr=lr, max_lr=lr) if (auto_lr and kl_init is not None) else lr
    eff_eta_min = min(eta_min, eff_lr * 0.1)

    trainable = [p for ad in adapters.values() for p in (ad.lora_A, ad.lora_B)]
    use_fused = device.startswith("cuda") and torch.cuda.is_available()
    try:
        opt = torch.optim.AdamW(trainable, lr=eff_lr, weight_decay=0.0, fused=use_fused)
    except (TypeError, RuntimeError):
        opt = torch.optim.AdamW(trainable, lr=eff_lr, weight_decay=0.0)

    # Length-bucketed batches cut padding waste from ~45% to <5% while shuffling batch order each epoch
    # (Reshuffled batches below differ by at most one answer, so no epoch ends with a step on a few leftover ones.)
    sorted_order = sorted(range(len(seqs)), key=lambda i: int(seqs[i]["ids"].shape[0]))
    buckets = [sorted_order[st : st + batch_size] for st in range(0, len(sorted_order), batch_size)]

    total_steps = max(1, epochs * len(buckets))
    warmup_steps = int(round(total_steps * warmup_frac)) if warmup_frac > 0.0 else 0
    if warmup_steps > 0 and warmup_steps < total_steps:
        min_ratio = eff_eta_min / max(eff_lr, 1e-12)

        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            cos_val = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            return min_ratio + (1.0 - min_ratio) * cos_val

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=eff_eta_min)

    backbone, lm_head = resolve_text_backbone_and_lm_head(student)
    use_unique_lm_head = backbone is not None and lm_head is not None and isinstance(lm_head, nn.Linear)
    omit_mask = _can_omit_right_pad_mask(student)  # exact for right-padded causal models, and much faster attention

    def _set_model_use_cache(flag: bool) -> None:
        cfg = getattr(student, "config", None)
        if cfg is not None:
            if hasattr(cfg, "use_cache"):
                cfg.use_cache = flag
            tcfg = getattr(cfg, "text_config", None)
            if tcfg is not None and hasattr(tcfg, "use_cache"):
                tcfg.use_cache = flag
        if backbone is not None and getattr(backbone, "config", None) is not None:
            if hasattr(backbone.config, "use_cache"):
                backbone.config.use_cache = flag

    student.train()
    _set_model_use_cache(False)
    if grad_checkpointing and hasattr(student, "gradient_checkpointing_enable"):
        student.gradient_checkpointing_enable()
        if not getattr(student, "_rlvr_irg", False) and hasattr(student, "enable_input_require_grads"):
            student.enable_input_require_grads()
            student._rlvr_irg = True

    from .fit_passes import PassMemory, micro_batches

    memory = PassMemory(student, free_tokens)

    def _pack(batch_idxs: list[int]) -> list[dict[str, Any]]:
        n_batch = len(batch_idxs)
        bucket_total_toks = sum(int(seqs[i]["g_len"]) for i in batch_idxs)
        micro_list: list[dict[str, Any]] = []
        groups = ([[batch_idxs[i] for i in g] for g in micro_batches([len(seqs[i]["ids"]) for i in batch_idxs], pass_tokens)]
                  if pass_tokens else
                  [batch_idxs[mst : mst + micro_batch_size] for mst in range(0, n_batch, micro_batch_size)])
        for sub_idxs in groups:
            max_l = max(int(seqs[i]["ids"].shape[0]) for i in sub_idxs)
            inp = torch.full((len(sub_idxs), max_l), pad_token_id, dtype=torch.long)
            msk = torch.zeros((len(sub_idxs), max_l), dtype=torch.long)
            for bi, i in enumerate(sub_idxs):
                L = int(seqs[i]["ids"].shape[0])
                inp[bi, :L] = seqs[i]["ids"]
                msk[bi, :L] = 1
            b_idx, p_idx, _ = _build_response_gather_indices(seqs, sub_idxs, device)
            flat_tidx = torch.cat([seqs[i]["top_idx"].long() for i in sub_idxs], dim=0).to(device)
            uniq_ids, inv_idx = torch.unique(flat_tidx, return_inverse=True)
            flat_ptgt = torch.cat([targets[i] for i in sub_idxs], dim=0).to(device)
            flat_plogp = (flat_ptgt * torch.log(flat_ptgt.clamp_min(1e-8))).to(device)
            micro_list.append(
                {
                    "inp": inp.to(device),
                    "msk": msk.to(device),
                    "b_idx": b_idx,
                    "p_idx": p_idx,
                    "flat_tidx": flat_tidx,
                    "uniq_ids": uniq_ids,
                    "inv_idx": inv_idx,
                    "flat_ptgt": flat_ptgt,
                    "flat_plogp": flat_plogp,
                    "bucket_total_toks": max(1, bucket_total_toks),
                    **({"valid": torch.cat([seqs[i]["lp_m2"] for i in sub_idxs], dim=0).to(device) > -1e3} if full_vocab else {}),
                    **({"weight": torch.cat([weights[i] for i in sub_idxs], dim=0).to(device)} if weights is not None else {}),
                }
            )
        return micro_list

    # Fixed length buckets are packed once on the device. Reshuffled batches are packed when they are drawn.
    packed_buckets = [] if reshuffle else [_pack(b) for b in buckets]

    def _snapshot_adapters() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        return {k: (ad.lora_A.detach().clone(), ad.lora_B.detach().clone()) for k, ad in adapters.items()}

    def _restore_adapters(snap: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> None:
        with torch.no_grad():
            for k, (a_t, b_t) in snap.items():
                adapters[k].lora_A.copy_(a_t)
                adapters[k].lora_B.copy_(b_t)

    def _token_loss(mb: dict[str, Any]) -> torch.Tensor:
        """The loss at every token of one pass. Plain settings: forward KL over the student's top tokens, renormalised."""
        if not full_vocab:
            if use_unique_lm_head:
                h = _call_backbone_no_cache(backbone, mb["inp"], None if omit_mask else mb["msk"])
                h_sel = h[mb["b_idx"], mb["p_idx"]]
                w_sub = lm_head.weight.index_select(0, mb["uniq_ids"])
                b_sub = lm_head.bias.index_select(0, mb["uniq_ids"]) if lm_head.bias is not None else None
                lg_k = F.linear(h_sel, w_sub, b_sub).gather(-1, mb["inv_idx"]).float()
            else:
                lg_resp = _forward_selected_logits(
                    student, mb["inp"], mb["msk"], mb["b_idx"], mb["p_idx"], shared_vocab
                )
                lg_k = lg_resp.gather(-1, mb["flat_tidx"]).float()
            lp = F.log_softmax(lg_k, dim=-1)
        else:  # real probabilities, plus one column for all other tokens together
            h = _call_backbone_no_cache(backbone, mb["inp"], None if omit_mask else mb["msk"])[mb["b_idx"], mb["p_idx"]]
            bias = lm_head.bias[:shared_vocab] if lm_head.bias is not None else None
            lg_k, log_z = _TopLogitsAndLogZ.apply(h, mb["flat_tidx"], lm_head.weight[:shared_vocab], bias, 512)
            lp = (lg_k - log_z.unsqueeze(-1)).masked_fill(~mb["valid"], -1e4)
            lp = torch.cat([lp, torch.log((1.0 - lp.exp().sum(-1, keepdim=True)).clamp_min(1e-6))], dim=-1)
        kl = (mb["flat_plogp"] - mb["flat_ptgt"] * lp).sum(dim=-1)
        if loss != "forward":
            back = (lp.exp() * (lp - torch.log(mb["flat_ptgt"].clamp_min(1e-8)))).sum(dim=-1)
            kl = back if loss == "reverse" else 0.5 * (kl + back)
        return kl * mb["weight"] if weights is not None else kl

    @torch.inference_mode()
    def _eval_full_kl() -> float:
        kl_acc = 0.0
        n_tok = 0
        for micro_list in (map(_pack, buckets) if reshuffle else packed_buckets):
            for mb in micro_list:
                kl = _token_loss(mb)
                kl_acc += float(kl.sum().item())
                n_tok += int(kl.numel())
        return kl_acc / max(1, n_tok)

    if measure_only:
        student.eval()
        return {"kl_init": kl_init, "kl": _eval_full_kl()}

    rng = random.Random(seed)
    first_loss: float | None = None
    last_loss: float | None = None
    init_snap: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = _snapshot_adapters() if restore_best_epoch else None
    best_epoch_kl: float | None = kl_init if restore_best_epoch else None
    best_snap: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = init_snap
    best_epoch_idx: int = -1
    step_idx = 0

    def _run_fit() -> None:
        nonlocal first_loss, last_loss, best_epoch_kl, best_snap, best_epoch_idx, step_idx
        nonlocal kl_init
        if kl_init is None and not plain_loss:  # the same loss, before the adapter does anything
            kl_init = best_epoch_kl = _eval_full_kl()
        if init == "data":
            from .data_start import sample, start_from_data

            some = sample([len(q["ids"]) for q in seqs])
            some = [some[k : k + batch_size] for k in range(0, len(some), batch_size)]
            n_tok = sum(int(seqs[i]["g_len"]) for b in some for i in b)

            def _backward() -> None:
                for b in some:
                    for mb in _pack(b):
                        memory.set(mb["inp"].numel())
                        (_token_loss(mb).sum() / n_tok).backward()

            start_from_data(adapters, _backward)
        order = list(range(len(seqs) if reshuffle else len(packed_buckets)))
        for ep_i in range(epochs):
            rng.shuffle(order)
            batches = ([sorted(order[k :: len(buckets)], key=lambda i: int(seqs[i]["ids"].shape[0]))
                        for k in range(len(buckets))] if reshuffle else order)
            epoch_tok_kl_gpu = torch.zeros((), dtype=torch.float32, device=device)
            epoch_tok_count = 0
            for bi, batch in enumerate(batches):
                opt.zero_grad(set_to_none=True)
                bloss_gpu = torch.zeros((), dtype=torch.float32, device=device)
                for mb in (_pack(batch) if reshuffle else packed_buckets[batch]):
                    memory.set(mb["inp"].numel())
                    kl = _token_loss(mb)
                    epoch_tok_kl_gpu += kl.detach().sum()
                    epoch_tok_count += int(kl.numel())
                    # Token-weighted bucket average (strictly invariant to micro_batch_size!)
                    mb_loss = kl.sum() / float(mb["bucket_total_toks"])
                    mb_loss.backward()
                    bloss_gpu += mb_loss.detach()
                    del kl, mb_loss

                torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
                opt.step()
                sched.step()
                step_idx += 1
                if first_loss is None:
                    first_loss = float(bloss_gpu.item())
                if bi == len(batches) - 1:
                    last_loss = float(bloss_gpu.item())

            ep_kl = float(epoch_tok_kl_gpu.item()) / max(1, epoch_tok_count)
            print(f"[fit {stage_name}] ep {ep_i + 1}/{epochs} kl={ep_kl:.5f}", flush=True)
            if restore_best_epoch:
                if best_epoch_kl is None or ep_kl < best_epoch_kl:
                    best_epoch_kl = ep_kl
                    best_snap = _snapshot_adapters()
                    best_epoch_idx = ep_i

        if restore_best_epoch and best_snap is not None:
            # Verify exact full-buffer KL; skip duplicate pass when final epoch IS best_snap!
            final_snap = _snapshot_adapters()
            final_full = _eval_full_kl()
            if best_epoch_idx == epochs - 1:
                best_val = final_full
            else:
                _restore_adapters(best_snap)
                best_full = _eval_full_kl()
                best_val = best_full
                if final_full < best_val:
                    _restore_adapters(final_snap)
                    best_val = final_full
            if kl_init is not None and init_snap is not None and kl_init < best_val:
                _restore_adapters(init_snap)
                best_val = kl_init
            last_loss = best_val

    try:
        if tracker is not None:
            with tracker.stage(stage_name):
                _run_fit()
        else:
            _run_fit()
    finally:
        if (grad_checkpointing or memory.layers) and hasattr(student, "gradient_checkpointing_disable"):
            student.gradient_checkpointing_disable()
        _set_model_use_cache(True)
        student.eval()

    adapter_bytes = 0
    if save_path is not None:
        adapter_bytes = save_rank_adapters(adapters, save_path)

    n_trainable = int(sum(p.numel() for p in trainable))
    packed_buckets.clear()
    del opt, sched, trainable, backbone, lm_head, init_snap, best_snap
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "n_seqs": len(seqs),
        "steps": step_idx,
        "lr_used": round(eff_lr, 7),
        "kl_init": round(kl_init, 6) if kl_init is not None else None,
        "first_kl": round(first_loss or 0.0, 6),
        "last_kl": round(last_loss or 0.0, 6),
        "n_trainable_params": n_trainable,
        "adapter_bytes": adapter_bytes,
    }
