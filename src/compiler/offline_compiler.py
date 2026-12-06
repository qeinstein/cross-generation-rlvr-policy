"""Heavily optimized offline prefix caching and Rank-r forward-KL fitting engine."""

from __future__ import annotations

import gc
import math
import random
import re
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.eval_harness.accounting import ComputeTracker
from src.eval_harness.benchmarks import format_math_prompt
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


def generate_unlabeled_prefixes_vllm(
    model_path: str,
    prompts: Sequence[str],
    *,
    seed: int = 42,
    max_new_tokens: int = 640,
    temperature: float = 1.0,
    top_p: float = 0.95,
    stop: Sequence[str] | None = ("\n\nProblem:", "\nProblem:"),
    gpu_memory_utilization: float = 0.90,
) -> list[dict[str, Any]]:
    """Fast batched unlabeled prefix generation via vLLM, then clean GPU teardown."""
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        enable_prefix_caching=True,
        trust_remote_code=True,
        seed=seed,
    )
    sp = SamplingParams(
        n=1,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_new_tokens,
        stop=list(stop) if stop else None,
        seed=seed,
    )
    outputs = llm.generate(list(prompts), sp, use_tqdm=True)

    seqs: list[dict[str, Any]] = []
    for out in outputs:
        p_ids = list(out.prompt_token_ids)
        g_ids = list(out.outputs[0].token_ids)
        if len(p_ids) < 1 or len(g_ids) < 8:
            continue
        full_ids = torch.tensor(p_ids + g_ids, dtype=torch.long)
        seqs.append({"ids": full_ids, "p_len": len(p_ids), "g_len": len(g_ids)})

    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return seqs


@torch.inference_mode()
def cache_m2_topk_batched(
    model: nn.Module,
    seqs: list[dict[str, Any]],
    *,
    shared_vocab: int,
    top_k: int = 32,
    pad_token_id: int = 0,
    batch_size: int = 8,
    device: str = "cuda",
) -> None:
    """Cache M2_base full-vocab entropy and top-K log-probs using length-sorted batched prefill."""
    model.eval()
    # Sort indices by total sequence length to minimize padding waste
    order = sorted(range(len(seqs)), key=lambda i: int(seqs[i]["ids"].shape[0]))

    for st in range(0, len(order), batch_size):
        idxs = order[st : st + batch_size]
        max_l = max(int(seqs[i]["ids"].shape[0]) for i in idxs)
        inp = torch.full((len(idxs), max_l), pad_token_id, dtype=torch.long, device=device)
        msk = torch.zeros((len(idxs), max_l), dtype=torch.long, device=device)
        for bi, i in enumerate(idxs):
            ids = seqs[i]["ids"]
            L = int(ids.shape[0])
            inp[bi, :L] = ids.to(device)
            msk[bi, :L] = 1

        logits_all = model(input_ids=inp, attention_mask=msk).logits
        eff_vocab = min(shared_vocab, int(logits_all.shape[-1]))
        for bi, i in enumerate(idxs):
            p_len, g_len = seqs[i]["p_len"], seqs[i]["g_len"]
            lg = logits_all[bi, p_len - 1 : p_len + g_len - 1, :eff_vocab].float()
            lp = F.log_softmax(lg, dim=-1)
            ent = -(lp.exp() * lp).sum(dim=-1)
            top_lp, top_idx = torch.topk(lp, k=top_k, dim=-1)
            seqs[i]["ent_m2"] = ent.cpu()
            seqs[i]["top_idx"] = top_idx.to(torch.int32).cpu()
            seqs[i]["lp_m2"] = top_lp.cpu()


@torch.inference_mode()
def cache_teacher_at_topidx_batched(
    model_id: str,
    seqs: list[dict[str, Any]],
    *,
    key: str,
    shared_vocab: int,
    eos_token_id: int,
    pad_token_id: int = 0,
    batch_size: int = 8,
    device: str = "cuda",
) -> None:
    """Load ONE teacher in bf16, gather top-K log-probs via length-sorted batched prefill, then free VRAM."""
    from transformers import AutoModelForCausalLM

    mdl = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to(device)
    mdl.eval()

    order = sorted(range(len(seqs)), key=lambda i: int(seqs[i]["ids"].shape[0]))
    for st in range(0, len(order), batch_size):
        idxs = order[st : st + batch_size]
        max_l = max(int(seqs[i]["ids"].shape[0]) for i in idxs)
        inp = torch.full((len(idxs), max_l), pad_token_id, dtype=torch.long, device=device)
        msk = torch.zeros((len(idxs), max_l), dtype=torch.long, device=device)
        for bi, i in enumerate(idxs):
            ids = seqs[i]["ids"].clone()
            ids[ids >= shared_vocab] = eos_token_id
            L = int(ids.shape[0])
            inp[bi, :L] = ids.to(device)
            msk[bi, :L] = 1

        logits_all = mdl(input_ids=inp, attention_mask=msk).logits
        eff_vocab = min(shared_vocab, int(logits_all.shape[-1]))
        for bi, i in enumerate(idxs):
            p_len, g_len = seqs[i]["p_len"], seqs[i]["g_len"]
            lg = logits_all[bi, p_len - 1 : p_len + g_len - 1, :eff_vocab].float()
            lp = F.log_softmax(lg, dim=-1)
            t_idx = seqs[i]["top_idx"].long().to(device)
            seqs[i][key] = lp.gather(-1, t_idx).cpu()

    del mdl
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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
    micro_batch_size: int = 4,
    lr: float = 1e-3,
    eta_min: float = 1e-4,
    grad_clip: float = 1.0,
    grad_checkpointing: bool = False,
    seed: int = 42,
    device: str = "cuda",
    save_path: str | Path | None = None,
    tracker: ComputeTracker | None = None,
) -> dict[str, Any]:
    """Fit attached RankKLinear adapters via forward KL on cached top-K targets."""
    if len(seqs) != len(targets):
        raise ValueError(f"seqs ({len(seqs)}) and targets ({len(targets)}) length mismatch")

    torch.manual_seed(seed)
    for ad in adapters.values():
        ad.reset_adapter()
        ad.scale = 1.0

    trainable = [p for ad in adapters.values() for p in (ad.lora_A, ad.lora_B)]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
    total_steps = epochs * math.ceil(len(seqs) / batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=eta_min)

    student.train()
    if hasattr(student, "config") and hasattr(student.config, "use_cache"):
        student.config.use_cache = False
    if grad_checkpointing and hasattr(student, "gradient_checkpointing_enable"):
        student.gradient_checkpointing_enable()
        if hasattr(student, "enable_input_require_grads"):
            student.enable_input_require_grads()

    order = list(range(len(seqs)))
    rng = random.Random(seed)
    first_loss: float | None = None
    last_loss: float | None = None
    step_idx = 0

    def _run_fit() -> None:
        nonlocal first_loss, last_loss, step_idx
        for _ in range(epochs):
            rng.shuffle(order)
            for st in range(0, len(order), batch_size):
                batch_idxs = order[st : st + batch_size]
                opt.zero_grad(set_to_none=True)
                bloss = 0.0
                for mst in range(0, len(batch_idxs), micro_batch_size):
                    sub_idxs = batch_idxs[mst : mst + micro_batch_size]
                    max_l = max(int(seqs[i]["ids"].shape[0]) for i in sub_idxs)
                    inp = torch.full((len(sub_idxs), max_l), pad_token_id, dtype=torch.long, device=device)
                    msk = torch.zeros((len(sub_idxs), max_l), dtype=torch.long, device=device)
                    for bi, i in enumerate(sub_idxs):
                        L = int(seqs[i]["ids"].shape[0])
                        inp[bi, :L] = seqs[i]["ids"].to(device)
                        msk[bi, :L] = 1

                    out = student(input_ids=inp, attention_mask=msk)
                    logits_all = out.logits if hasattr(out, "logits") else out
                    eff_vocab = min(shared_vocab, int(logits_all.shape[-1]))

                    mb_loss = torch.tensor(0.0, device=device)
                    tot_toks = 0
                    for bi, i in enumerate(sub_idxs):
                        p_len, g_len = seqs[i]["p_len"], seqs[i]["g_len"]
                        t_idx = seqs[i]["top_idx"].long().to(device)
                        lg_k = logits_all[bi, p_len - 1 : p_len + g_len - 1, :eff_vocab].gather(-1, t_idx).float()
                        lp_stu_k = F.log_softmax(lg_k, dim=-1)
                        p_tgt = targets[i].to(device)
                        kl = (p_tgt * (torch.log(p_tgt.clamp_min(1e-8)) - lp_stu_k)).sum(dim=-1)
                        mb_loss = mb_loss + kl.sum()
                        tot_toks += g_len

                    mb_loss = (mb_loss / max(1, tot_toks)) * (len(sub_idxs) / len(batch_idxs))
                    mb_loss.backward()
                    bloss += float(mb_loss.item())

                torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
                opt.step()
                sched.step()
                step_idx += 1
                if first_loss is None:
                    first_loss = bloss
                last_loss = bloss

    if tracker is not None:
        with tracker.stage("adapter_fit"):
            _run_fit()
    else:
        _run_fit()

    adapter_bytes = 0
    if save_path is not None:
        adapter_bytes = save_rank_adapters(adapters, save_path)

    return {
        "n_seqs": len(seqs),
        "steps": step_idx,
        "first_kl": round(first_loss or 0.0, 6),
        "last_kl": round(last_loss or 0.0, 6),
        "n_trainable_params": int(sum(p.numel() for p in trainable)),
        "adapter_bytes": adapter_bytes,
    }
