# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.4.0",
#   "transformers>=4.51.0",
#   "datasets>=3.0.0",
#   "accelerate>=1.0.0",
#   "huggingface_hub>=0.30.0",
#   "numpy>=1.26.0",
# ]
# ///
"""
Job U2 — Causal Code Instruct -> Instruct Format Ablation:
  Teachers: Qwen/Qwen2.5-Coder-7B-Instruct & TIGER-Lab/AceCoder-Qwen2.5-Coder-7B-Ins-Rule
  Student:  Qwen/Qwen3-1.7B (Instruct) with enable_thinking=False (strictly verified 0 <think> tokens emitted!)

Tests whether Phase 6's Instruct -> Base routine-token effect was caused by format mismatch:
  1. Verifies 151,665 / 151,665 shared vocabulary across all 3 models.
  2. Runs Step-0 absorption vs. entropy-matched sharpening null (Delta_temp) + gamma_CSH on HumanEval+ (120).
  3. Compiles 256-prefix offline Rank-1 variants (zero unit tests):
     - r1_code_inst_alltok_direct_opd (alpha=1.0)
     - r1_code_inst_fork_compiler (alpha=1.0, 1.5)
     - r1_code_inst_fork_2round_moving (alpha=1.0)
  4. Evaluates Base + all 4 variants with merged bf16 weights on HumanEval+ (164, k=8),
     MBPP+ (120, k=8), fixed masked entropy, and HumanEval+ Pass@32/64 (k=64), saving per_problem_correct.
  5. Incremental upload + automatic resume on Fluxx08/res-opd-artifacts/evals/upgrade2_code_instruct_ablation.json.
"""

import argparse
import concurrent.futures
import gc
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGET_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
TEMP_GRID = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10]


def make_he_user_msg(prompt: str) -> str:
    return f"Complete the following Python function. Return only valid Python code inside a ```python``` block.\n\n```python\n{prompt}```"


def make_mbpp_user_msg(text: str, first_test: str) -> str:
    return (
        "Write a Python function to solve the following task. Return only valid Python code inside a ```python``` block.\n"
        f"Your code must pass: {first_test}\n\n"
        f"Task: {text}"
    )


def render_student_chat(tok_s, user_msg: str) -> str:
    return tok_s.apply_chat_template(
        [{"role": "user", "content": user_msg}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def render_teacher_chat(tok_t, user_msg: str) -> str:
    return tok_t.apply_chat_template(
        [{"role": "user", "content": user_msg}],
        tokenize=False,
        add_generation_prompt=True,
    )


def extract_code(raw: str, prompt_prefix: str = "", entry_point: str | None = None) -> str:
    text = raw
    if "```" in text:
        blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
        if blocks:
            text = blocks[-1] if (entry_point and any(entry_point in b for b in blocks)) else blocks[0]
            for b in blocks:
                if entry_point and re.search(rf"\bdef\s+{re.escape(entry_point)}\s*\(", b):
                    text = b
                    break
        else:
            text = text.split("```")[-1]
    if entry_point and prompt_prefix:
        if re.search(rf"\bdef\s+{re.escape(entry_point)}\s*\(", text):
            imports = "\n".join(line for line in prompt_prefix.splitlines() if line.startswith(("import ", "from ")))
            return (imports + "\n\n" + text) if imports else text
        return prompt_prefix + text
    return text


def _run_test(script: str) -> bool:
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True) as f:
            f.write(script)
            f.flush()
            res = subprocess.run([sys.executable, f.name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3.0)
            return res.returncode == 0
    except Exception:
        return False


def verify_scripts(scripts: list[str]) -> list[bool]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        return list(ex.map(_run_test, scripts))


def pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


class Rank1Linear(nn.Module):
    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.lora_A = nn.Parameter(torch.empty(1, self.in_features, dtype=torch.float32, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, 1, dtype=torch.float32, device=base.weight.device))
        self.scale = 1.0
        self.reset_adapter()

    def reset_adapter(self):
        nn.init.normal_(self.lora_A, mean=0.0, std=1.0 / math.sqrt(self.in_features))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.scale == 0.0:
            return out
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


def attach_rank1_adapters(model: nn.Module) -> tuple[dict[str, Rank1Linear], dict[str, torch.Tensor]]:
    adapters = {}
    base_weights_cpu = {}
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in TARGET_SUFFIXES:
                full_name = f"{name}.{child_name}" if name else child_name
                base_weights_cpu[full_name] = child.weight.detach().cpu().clone()
                wrapped = Rank1Linear(child)
                setattr(module, child_name, wrapped)
                adapters[full_name] = wrapped
    return adapters, base_weights_cpu


@torch.no_grad()
def set_merged_adapter_mode(adapters: dict[str, Rank1Linear], base_weights_cpu: dict[str, torch.Tensor], ad_state: dict | None, alpha: float, device: str):
    """Merge adapter into base.weight in bf16 and set scale=0.0 for full native generation speed."""
    for name, mod in adapters.items():
        w = base_weights_cpu[name].to(device=device, dtype=torch.float32)
        if ad_state is not None and alpha != 0.0:
            A = ad_state[name]["lora_A"].to(device=device, dtype=torch.float32)
            B = ad_state[name]["lora_B"].to(device=device, dtype=torch.float32)
            w.add_(B @ A, alpha=alpha)
        mod.base.weight.data.copy_(w.to(mod.base.weight.dtype))
        mod.scale = 0.0


@torch.no_grad()
def restore_pristine_base(adapters: dict[str, Rank1Linear], base_weights_cpu: dict[str, torch.Tensor], device: str):
    for name, mod in adapters.items():
        mod.base.weight.data.copy_(base_weights_cpu[name].to(device=device, dtype=mod.base.weight.dtype))
        mod.scale = 0.0


def extract_adapter_state(adapters: dict[str, Rank1Linear]) -> dict:
    return {k: {"lora_A": m.lora_A.detach().cpu().clone(), "lora_B": m.lora_B.detach().cpu().clone()} for k, m in adapters.items()}


def save_adapter_hub(ad_state: dict, repo_path: str, hf_repo: str):
    tmp = "/tmp/u2_adapter.pt"
    torch.save(ad_state, tmp)
    HfApi().upload_file(path_or_fileobj=tmp, path_in_repo=repo_path, repo_id=hf_repo, repo_type="dataset")


def load_code_datasets(seed: int = 42):
    he = list(load_dataset("evalplus/humanevalplus", split="test"))
    mbpp_plus = list(load_dataset("evalplus/mbppplus", split="test"))
    mbpp_plus_ids = {int(r["task_id"]) for r in mbpp_plus}
    rng = random.Random(seed)
    mbpp_eval = list(mbpp_plus)
    rng.shuffle(mbpp_eval)
    mbpp_eval = mbpp_eval[:120]

    unlabeled_msgs = []
    for sp in ["train", "validation", "test", "prompt"]:
        try:
            ds = load_dataset("google-research-datasets/mbpp", "full", split=sp)
        except Exception:
            continue
        for r in ds:
            if int(r["task_id"]) in mbpp_plus_ids:
                continue
            tlist = r.get("test_list") or []
            if tlist:
                unlabeled_msgs.append(make_mbpp_user_msg(r["text"], tlist[0]))
    rng.shuffle(unlabeled_msgs)
    return unlabeled_msgs[:512], he, mbpp_eval


@torch.inference_mode()
def generate_student_prefixes(model, tok_s, tok_t, user_msgs: list[str], shared_vocab: int, batch_size: int, device: str):
    tok_s.padding_side = "left"
    s_prompts = [render_student_chat(tok_s, m) for m in user_msgs]
    t_prompts_ids = [tok_t.encode(render_teacher_chat(tok_t, m), add_special_tokens=False) for m in user_msgs]

    s_seqs, s_rs, t_seqs, t_rs = [], [], [], []
    think_emitted = 0
    for st in range(0, len(s_prompts), batch_size):
        enc = tok_s(s_prompts[st : st + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=640).to(device)
        in_len = enc["input_ids"].shape[1]
        out = model.generate(
            **enc, max_new_tokens=384, do_sample=True, temperature=0.7, top_p=0.95,
            pad_token_id=tok_s.pad_token_id, eos_token_id=tok_s.eos_token_id,
        )
        for bi in range(out.shape[0]):
            idx = st + bi
            p_ids = enc["input_ids"][bi][enc["attention_mask"][bi] == 1].tolist()
            g_ids = out[bi, in_len:].tolist()
            if tok_s.eos_token_id in g_ids:
                g_ids = g_ids[: g_ids.index(tok_s.eos_token_id) + 1]
            # Verify zero <think> / </think> tokens (151667, 151668) emitted in response
            if any(tid in (151667, 151668) for tid in g_ids) or "<think>" in tok_s.decode(g_ids, skip_special_tokens=False):
                think_emitted += 1
            # Keep strictly shared-vocab tokens (< 151665)
            g_clean = [tid for tid in g_ids if tid < shared_vocab]
            if len(g_clean) > 2:
                s_seqs.append(p_ids + g_clean)
                s_rs.append(len(p_ids))
                tp = t_prompts_ids[idx]
                t_seqs.append(tp + g_clean)
                t_rs.append(len(tp))
    assert think_emitted == 0, f"CRITICAL FORMAT VIOLATION: {think_emitted} responses emitted <think> tokens!"
    return s_seqs, s_rs, t_seqs, t_rs, think_emitted


@torch.inference_mode()
def cache_topk_student(model, seqs, r_starts, pad_id, shared_vocab, topk, batch_size, device):
    cached_idx, cached_lp, cached_ent = [], [], []
    for st in range(0, len(seqs), batch_size):
        mb_s, mb_rs = seqs[st : st + batch_size], r_starts[st : st + batch_size]
        max_len = max(len(s) for s in mb_s)
        input_ids = torch.full((len(mb_s), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(mb_s), max_len), dtype=torch.long, device=device)
        for bi, s in enumerate(mb_s):
            input_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            attn_mask[bi, : len(s)] = 1
        logits = model(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :shared_vocab]
        for bi, (s, rs) in enumerate(zip(mb_s, mb_rs)):
            sl = logits[bi, rs - 1 : len(s) - 1, :].float()
            lp = F.log_softmax(sl, dim=-1)
            vals, inds = torch.topk(lp, k=topk, dim=-1)
            ent = -(lp.exp() * lp).sum(dim=-1)
            cached_idx.append(inds.cpu())
            cached_lp.append(vals.to(torch.float16).cpu())
            cached_ent.append(ent.to(torch.float16).cpu())
        del logits
    return cached_idx, cached_lp, cached_ent


@torch.inference_mode()
def gather_on_indices(model_or_id, seqs, r_starts, topk_indices, pad_id, shared_vocab, batch_size, device, need_ent=False):
    own = isinstance(model_or_id, str)
    if own:
        model = AutoModelForCausalLM.from_pretrained(
            model_or_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
        ).to(device)
        model.eval()
    else:
        model = model_or_id

    out_lp, out_ent = [], []
    for st in range(0, len(seqs), batch_size):
        mb_s, mb_rs = seqs[st : st + batch_size], r_starts[st : st + batch_size]
        max_len = max(len(s) for s in mb_s)
        input_ids = torch.full((len(mb_s), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(mb_s), max_len), dtype=torch.long, device=device)
        for bi, s in enumerate(mb_s):
            input_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            attn_mask[bi, : len(s)] = 1
        logits = model(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :shared_vocab]
        for bi, (s, rs) in enumerate(zip(mb_s, mb_rs)):
            sl = logits[bi, rs - 1 : len(s) - 1, :].float()
            lp = F.log_softmax(sl, dim=-1)
            inds = topk_indices[st + bi].to(device)
            out_lp.append(lp.gather(-1, inds).to(torch.float16).cpu())
            if need_ent:
                out_ent.append((-(lp.exp() * lp).sum(dim=-1)).to(torch.float16).cpu())
        del logits
    if own:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return (out_lp, out_ent) if need_ent else out_lp


def build_targets(anchor_lp, m1b_lp, m1r_lp, anchor_ent, mode: str):
    all_ent = torch.cat([e.float() for e in anchor_ent])
    tau_80 = float(torch.quantile(all_ent, 0.80).item())
    targets = []
    for lp_a, lp_b, lp_r, ent in zip(anchor_lp, m1b_lp, m1r_lp, anchor_ent):
        a, b, r, h = lp_a.float(), lp_b.float(), lp_r.float(), ent.float()
        d_rl = (r - b).clamp(-3.0, 3.0)
        if mode == "alltok_direct_opd":
            tgt = F.softmax(a + d_rl, dim=-1)
        elif mode == "fork_af":
            d_gen = a - b
            same_sign = (d_gen * d_rl) > 0
            mag_res = (d_rl.abs() - d_gen.abs()).clamp(min=0.0)
            g = (h / max(tau_80, 1e-6)).clamp(0.0, 1.0).unsqueeze(-1)
            d_af = torch.where(same_sign, torch.sign(d_rl) * mag_res, g * d_rl).clamp(-3.0, 3.0)
            p_fork = F.softmax(a + d_af, dim=-1)
            p_anc = F.softmax(a, dim=-1)
            is_fork = (h >= tau_80).unsqueeze(-1)
            tgt = torch.where(is_fork, p_fork, p_anc)
        else:
            raise ValueError(mode)
        targets.append(tgt.to(torch.float16))
    return targets


def fit_rank1(model, adapters, seqs, r_starts, topk_indices, target_probs, pad_id, shared_vocab, steps, batch_size, lr, device, seed):
    ts = time.time()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    for m in adapters.values():
        m.reset_adapter()
        m.scale = 1.0
    params = [p for m in adapters.values() for p in (m.lora_A, m.lora_B)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    model.train()
    n = len(seqs)
    order = list(range(n))
    first_kl, last_kl = None, None
    for step in range(steps):
        if (step * batch_size) % n < batch_size:
            rng.shuffle(order)
        idxs = [order[(step * batch_size + j) % n] for j in range(batch_size)]
        mb_s = [seqs[i] for i in idxs]
        mb_rs = [r_starts[i] for i in idxs]
        max_len = max(len(s) for s in mb_s)
        input_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
        for bi, s in enumerate(mb_s):
            input_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            attn_mask[bi, : len(s)] = 1
        opt.zero_grad(set_to_none=True)
        logits = model(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :shared_vocab]
        loss_sum = torch.tensor(0.0, device=device)
        for bi, (i, s, rs) in enumerate(zip(idxs, mb_s, mb_rs)):
            sl = logits[bi, rs - 1 : len(s) - 1, :].float()
            inds = topk_indices[i].to(device)
            stu_lp = F.log_softmax(sl.gather(-1, inds), dim=-1)
            tgt_p = target_probs[i].to(device).float()
            kl = (tgt_p * (torch.log(tgt_p.clamp(min=1e-8)) - stu_lp)).sum(dim=-1).mean()
            loss_sum = loss_sum + kl
        loss = loss_sum / batch_size
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        val = float(loss.item())
        if first_kl is None:
            first_kl = val
        last_kl = val
    model.eval()
    return {"n_seqs": n, "steps": steps, "fit_sec": round(time.time() - ts, 2), "first_kl": round(first_kl, 5), "last_kl": round(last_kl, 5)}


@torch.inference_mode()
def run_code_eval_set(model, tok, rendered_prompts, make_script_fn, k, batch_size, device, measure_entropy=False, check_no_think=True):
    tok.padding_side = "left"
    flat_p = [p for p in rendered_prompts for _ in range(k)]
    flat_out = []
    ent_sum, ent_toks, think_cnt = 0.0, 0, 0
    for st in range(0, len(flat_p), batch_size):
        enc = tok(flat_p[st : st + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
        in_len = enc["input_ids"].shape[1]
        out = model.generate(
            **enc, max_new_tokens=512, do_sample=True, temperature=0.7, top_p=0.95,
            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
        )
        gen_ids = out[:, in_len:]
        if check_no_think:
            think_cnt += int(((gen_ids == 151667) | (gen_ids == 151668)).any(dim=1).sum().item())
        flat_out.extend(tok.batch_decode(gen_ids, skip_special_tokens=True))
        if measure_entropy:
            n_sub = min(4, out.shape[0])
            max_g = min(256, gen_ids.shape[1])
            if max_g > 1:
                sub_ids = out[:n_sub, : in_len + max_g]
                sub_gen = sub_ids[:, in_len:]
                valid_gen = torch.zeros_like(sub_gen, dtype=torch.bool)
                for r in range(n_sub):
                    eos_pos = (sub_gen[r] == tok.eos_token_id).nonzero(as_tuple=True)[0]
                    end_idx = int(eos_pos[0].item()) + 1 if len(eos_pos) > 0 else max_g
                    valid_gen[r, :end_idx] = True
                sub_mask = torch.cat([enc["attention_mask"][:n_sub], valid_gen.long()], dim=1)
                logits = model(input_ids=sub_ids, attention_mask=sub_mask).logits[:, in_len - 1 : -1, :].float()
                lp = F.log_softmax(logits, dim=-1)
                ent = -(lp.exp() * lp).sum(dim=-1)
                ent_sum += float((ent * valid_gen.float()).sum().item())
                ent_toks += int(valid_gen.sum().item())

    scripts = [make_script_fn(i // k, text) for i, text in enumerate(flat_out)]
    passed = verify_scripts(scripts)
    counts = [int(sum(passed[i * k : (i + 1) * k])) for i in range(len(rendered_prompts))]
    res = {
        "n_problems": len(rendered_prompts),
        "n_samples": k,
        "avg_at_k": round(float(np.mean([c / k for c in counts])), 4),
        "pass_at_1": round(float(np.mean([pass_at_k_unbiased(k, c, 1) for c in counts])), 4),
        "pass_at_4": round(float(np.mean([pass_at_k_unbiased(k, c, min(4, k)) for c in counts])), 4),
        "pass_at_k": round(float(np.mean([pass_at_k_unbiased(k, c, k) for c in counts])), 4),
        "zero_solve_count": int(sum(1 for c in counts if c == 0)),
        "think_tag_emissions": think_cnt,
        "per_problem_correct": counts,
    }
    if k >= 64:
        res["curve"] = {f"pass@{kk}": round(float(np.mean([pass_at_k_unbiased(k, c, kk) for c in counts])), 4) for kk in [1, 2, 4, 8, 16, 32, 64]}
    if ent_toks > 0:
        res["sample_mean_entropy"] = round(ent_sum / ent_toks, 4)
        res["entropy_valid_tokens"] = ent_toks
    return res


@torch.inference_mode()
def run_step0_instruct(student_model, tok_s, tok_t, m1_base_id, m1_rl_id, he_120, shared_vocab, device):
    print("[Step 0] Running cold-start audit + absorption vs sharpening null on 120 HumanEval+...", flush=True)
    he_msgs = [make_he_user_msg(r["prompt"]) for r in he_120]
    s_prompts = [render_student_chat(tok_s, m) for m in he_msgs]
    t_prompts = [render_teacher_chat(tok_t, m) for m in he_msgs]

    # 1. Student k=8 cold-start + 2 rollouts/prompt for token scoring
    s_eval = run_code_eval_set(
        student_model, tok_s, s_prompts,
        lambda idx, txt: f"{extract_code(txt, he_120[idx]['prompt'], he_120[idx]['entry_point'])}\n\n{he_120[idx]['test']}\n\ncheck({he_120[idx]['entry_point']})\n",
        k=8, batch_size=192, device=device, measure_entropy=False, check_no_think=True,
    )
    # Generate 2 rollouts/prompt from student for absorption scoring
    s_seqs, s_rs, t_seqs, t_rs, _ = generate_student_prefixes(student_model, tok_s, tok_t, [m for m in he_msgs for _ in range(2)], shared_vocab, 128, device)

    # Score student on s_seqs
    def score_toks(mod_or_id, seqs, rs, pad_id, temp_grid=None):
        own = isinstance(mod_or_id, str)
        mod = AutoModelForCausalLM.from_pretrained(mod_or_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device).eval() if own else mod_or_id
        lps, ents = [], []
        g_lp = {T: [] for T in (temp_grid or [])}
        g_ent = {T: [] for T in (temp_grid or [])}
        for st in range(0, len(seqs), 8):
            mb_s, mb_r = seqs[st : st + 8], rs[st : st + 8]
            ml = max(len(x) for x in mb_s)
            inp = torch.full((len(mb_s), ml), pad_id, dtype=torch.long, device=device)
            msk = torch.zeros((len(mb_s), ml), dtype=torch.long, device=device)
            rmsk = torch.zeros((len(mb_s), ml - 1), dtype=torch.bool, device=device)
            for bi, (x, r0) in enumerate(zip(mb_s, mb_r)):
                inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
                msk[bi, : len(x)] = 1
                rmsk[bi, r0 - 1 : len(x) - 1] = True
            lg = mod(input_ids=inp, attention_mask=msk).logits[:, :-1, :shared_vocab][rmsk].float()
            tg = inp[:, 1:][rmsk]
            lp_f = F.log_softmax(lg, dim=-1)
            lps.append(lp_f.gather(-1, tg.unsqueeze(-1)).squeeze(-1).cpu().numpy())
            ents.append((-(lp_f.exp() * lp_f).sum(dim=-1)).cpu().numpy())
            if temp_grid:
                for T in temp_grid:
                    lpt = F.log_softmax(lg / T, dim=-1)
                    g_lp[T].append(lpt.gather(-1, tg.unsqueeze(-1)).squeeze(-1).cpu().numpy())
                    g_ent[T].append((-(lpt.exp() * lpt).sum(dim=-1)).cpu().numpy())
            del lg, lp_f
        if own:
            del mod; gc.collect(); torch.cuda.empty_cache()
        out = {"lp": np.concatenate(lps), "ent": np.concatenate(ents)}
        if temp_grid:
            out["grid_lp"] = {T: np.concatenate(g_lp[T]) for T in temp_grid}
            out["grid_ent"] = {T: float(np.mean(np.concatenate(g_ent[T]))) for T in temp_grid}
        return out

    sc_m2 = score_toks(student_model, s_seqs, s_rs, tok_s.pad_token_id)
    student_model.to("cpu"); torch.cuda.empty_cache()

    sc_m1b = score_toks(m1_base_id, t_seqs, t_rs, tok_t.pad_token_id, temp_grid=TEMP_GRID)

    # Load m1_rl once for both k=8 cold-start audit and token scoring
    m1_rl_mod = AutoModelForCausalLM.from_pretrained(m1_rl_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device).eval()
    t_eval = run_code_eval_set(
        m1_rl_mod, tok_t, t_prompts,
        lambda idx, txt: f"{extract_code(txt, he_120[idx]['prompt'], he_120[idx]['entry_point'])}\n\n{he_120[idx]['test']}\n\ncheck({he_120[idx]['entry_point']})\n",
        k=8, batch_size=128, device=device, measure_entropy=False, check_no_think=False,
    )
    sc_m1r = score_toks(m1_rl_mod, t_seqs, t_rs, tok_t.pad_token_id)
    del m1_rl_mod; gc.collect(); torch.cuda.empty_cache()
    student_model.to(device)

    s_c = s_eval["per_problem_correct"]
    t_c = t_eval["per_problem_correct"]
    csh = sum(1 for sc, tc in zip(s_c, t_c) if sc == 0 and tc > 0)

    h_m1 = float(np.mean(sc_m1b["ent"]))
    h_m2 = float(np.mean(sc_m2["ent"]))
    best_T = min(TEMP_GRID, key=lambda T: abs(sc_m1b["grid_ent"][T] - h_m2))
    drl = sc_m1r["lp"] - sc_m1b["lp"]
    dgen = sc_m2["lp"] - sc_m1b["lp"]
    dnull = sc_m1b["grid_lp"][best_T] - sc_m1b["lp"]

    tau80 = float(np.percentile(sc_m2["ent"], 80.0))
    ov = {"m1_base_mean_entropy": round(h_m1, 4), "m2_inst_mean_entropy": round(h_m2, 4), "matched_null_T": best_T}
    for mname, msk in [("all_tokens", np.ones_like(drl, dtype=bool)), ("routine_80pct", sc_m2["ent"] < tau80), ("forks_top20pct", sc_m2["ent"] >= tau80)]:
        r_s, g_s, n_s = drl[msk], dgen[msk], dnull[msk]
        def abf(sh):
            s = np.sign(r_s)
            res = s * np.maximum(np.abs(r_s) - np.maximum(s * sh, 0.0), 0.0)
            return 1.0 - float(np.mean(np.abs(res))) / (float(np.mean(np.abs(r_s))) + 1e-12)
        ag, an = abf(g_s), abf(n_s)
        ov[mname] = {
            "n_tokens": int(msk.sum()),
            "mean_abs_delta_rl": round(float(np.mean(np.abs(r_s))), 5),
            "absorbed_frac_gen": round(ag, 4),
            "absorbed_frac_temp_null": round(an, 4),
            "excess_absorption_over_null": round(ag - an, 4),
        }

    return {
        "cold_start_audit": {
            "n_problems": 120,
            "m1_rl_avg_at_8": t_eval["avg_at_k"],
            "m2_inst_avg_at_8": s_eval["avg_at_k"],
            "m1_rl_pass_at_8": t_eval["pass_at_k"],
            "m2_inst_pass_at_8": s_eval["pass_at_k"],
            "cold_start_hard_count": csh,
            "cold_start_hard_frac": round(csh / 120.0, 4),
        },
        "overlap_vs_sharpening_null": ov,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--batch-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = "cuda"
    t0 = time.time()

    m1_base_id = "Qwen/Qwen2.5-Coder-7B-Instruct"
    m1_rl_id = "TIGER-Lab/AceCoder-Qwen2.5-Coder-7B-Ins-Rule"
    m2_inst_id = "Qwen/Qwen3-1.7B"
    shared_vocab = 151665

    tok_s = AutoTokenizer.from_pretrained(m2_inst_id, trust_remote_code=True)
    tok_b = AutoTokenizer.from_pretrained(m1_base_id, trust_remote_code=True)
    tok_r = AutoTokenizer.from_pretrained(m1_rl_id, trust_remote_code=True)
    if tok_s.pad_token_id is None:
        tok_s.pad_token_id = tok_s.eos_token_id
    if tok_r.pad_token_id is None:
        tok_r.pad_token_id = tok_r.eos_token_id

    v_s, v_b, v_r = tok_s.get_vocab(), tok_b.get_vocab(), tok_r.get_vocab()
    shared_cnt = sum(1 for k, idx in v_r.items() if v_b.get(k) == idx and v_s.get(k) == idx)
    assert shared_cnt == shared_vocab, f"Vocab mismatch: {shared_cnt} != {shared_vocab}"
    print(f"[Verified] Exact shared vocabulary: {shared_cnt} / {len(v_r)} across Qwen3-1.7B, Qwen2.5-Coder-7B-Inst, AceCoder-7B.", flush=True)

    cal_msgs, he_items, mbpp_items = load_code_datasets(args.seed)
    he_prompts_s = [render_student_chat(tok_s, make_he_user_msg(r["prompt"])) for r in he_items]
    mbpp_prompts_s = [render_student_chat(tok_s, make_mbpp_user_msg(r["prompt"], r["test_list"][0])) for r in mbpp_items]

    report = {
        "eval_name": "upgrade2_code_instruct_ablation",
        "models": {"m1_base": m1_base_id, "m1_rl": m1_rl_id, "m2_instruct": m2_inst_id, "enable_thinking": False, "shared_vocab": shared_cnt},
        "step0": None,
        "variants": {},
        "pass64": {},
    }
    try:
        prev = json.load(open(hf_hub_download(args.hf_repo, "evals/upgrade2_code_instruct_ablation.json", repo_type="dataset")))
        report["step0"] = prev.get("step0")
        report["variants"] = prev.get("variants", {})
        report["pass64"] = prev.get("pass64", {})
        print(f"[Resume] step0={report['step0'] is not None}, variants={list(report['variants'].keys())}, pass64={list(report['pass64'].keys())}", flush=True)
    except Exception:
        pass

    def upload():
        report["total_wall_sec"] = round(time.time() - t0, 1)
        report["estimated_a100_cost_usd"] = round((report["total_wall_sec"] / 3600.0) * 2.50, 3)
        p = "/tmp/upgrade2_code_instruct_ablation.json"
        with open(p, "w") as f:
            json.dump(report, f, indent=2)
        HfApi().upload_file(path_or_fileobj=p, path_in_repo="evals/upgrade2_code_instruct_ablation.json", repo_id=args.hf_repo, repo_type="dataset")

    model = AutoModelForCausalLM.from_pretrained(m2_inst_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device).eval()
    adapters, base_weights_cpu = attach_rank1_adapters(model)
    restore_pristine_base(adapters, base_weights_cpu, device)

    # 1. Step 0
    if report["step0"] is None:
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        report["step0"] = run_step0_instruct(model, tok_s, tok_r, m1_base_id, m1_rl_id, he_items[:120], shared_vocab, device)
        print(f"  [Step 0 Done] gamma_CSH={report['step0']['cold_start_audit']['cold_start_hard_frac']} | forks={report['step0']['overlap_vs_sharpening_null']['forks_top20pct']}", flush=True)
        upload()

    def eval_both(ad_state, alpha):
        set_merged_adapter_mode(adapters, base_weights_cpu, ad_state, alpha, device)
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        r_he = run_code_eval_set(
            model, tok_s, he_prompts_s,
            lambda idx, txt: f"{extract_code(txt, he_items[idx]['prompt'], he_items[idx]['entry_point'])}\n\n{he_items[idx]['test']}\n\ncheck({he_items[idx]['entry_point']})\n",
            k=8, batch_size=args.batch_size, device=device, measure_entropy=True, check_no_think=True,
        )
        r_mb = run_code_eval_set(
            model, tok_s, mbpp_prompts_s,
            lambda idx, txt: "\n".join(mbpp_items[idx].get("test_imports") or []) + "\n" + extract_code(txt) + "\n\n" + mbpp_items[idx]["test"] + "\n",
            k=8, batch_size=args.batch_size, device=device, measure_entropy=False, check_no_think=True,
        )
        restore_pristine_base(adapters, base_weights_cpu, device)
        return {"humaneval_plus": r_he, "mbpp_plus": r_mb}

    # Base eval
    if "qwen3_17b_instruct_base" not in report["variants"]:
        ev_b = eval_both(None, 0.0)
        report["variants"]["qwen3_17b_instruct_base"] = {"eval": ev_b}
        print(f"  -> Base Instruct: HE+={ev_b['humaneval_plus']['avg_at_k']}/{ev_b['humaneval_plus']['pass_at_k']} | MBPP+={ev_b['mbpp_plus']['avg_at_k']}/{ev_b['mbpp_plus']['pass_at_k']}", flush=True)
        upload()

    # 2. Offline Compilation
    saved_states = {}
    need_compile = any(k not in report["variants"] for k in [
        "r1_code_inst_alltok_direct_opd_a1.0",
        "r1_code_inst_fork_compiler_a1.0",
        "r1_code_inst_fork_compiler_a1.5",
        "r1_code_inst_fork_2round_moving_a1.0",
    ])
    if need_compile:
        restore_pristine_base(adapters, base_weights_cpu, device)
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        s_seqs1, s_rs1, t_seqs1, t_rs1, _ = generate_student_prefixes(model, tok_s, tok_r, cal_msgs[:256], shared_vocab, 64, device)
        idx1, lp_m2_1, ent1 = cache_topk_student(model, s_seqs1, s_rs1, tok_s.pad_token_id, shared_vocab, 32, 8, device)
        model.to("cpu"); torch.cuda.empty_cache()
        lp_m1b_1 = gather_on_indices(m1_base_id, t_seqs1, t_rs1, idx1, tok_r.pad_token_id, shared_vocab, 8, device)
        lp_m1r_1 = gather_on_indices(m1_rl_id, t_seqs1, t_rs1, idx1, tok_r.pad_token_id, shared_vocab, 8, device)
        model.to(device)

        # AllTok
        t_all = build_targets(lp_m2_1, lp_m1b_1, lp_m1r_1, ent1, "alltok_direct_opd")
        c_all = fit_rank1(model, adapters, s_seqs1, s_rs1, idx1, t_all, tok_s.pad_token_id, shared_vocab, 96, 8, 5e-4, device, args.seed)
        st_all = extract_adapter_state(adapters)
        saved_states["r1_code_inst_alltok_direct_opd_a1.0"] = (st_all, 1.0)
        save_adapter_hub(st_all, "adapters/r1_code_inst_alltok_direct_opd_s42.pt", args.hf_repo)
        if "r1_code_inst_alltok_direct_opd_a1.0" not in report["variants"]:
            ev = eval_both(st_all, 1.0)
            report["variants"]["r1_code_inst_alltok_direct_opd_a1.0"] = {"compile": c_all, "eval": ev}
            print(f"  -> AllTok: HE+={ev['humaneval_plus']['avg_at_k']} MBPP+={ev['mbpp_plus']['avg_at_k']}", flush=True)
            upload()

        # Fork 1-round
        restore_pristine_base(adapters, base_weights_cpu, device)
        t_fk = build_targets(lp_m2_1, lp_m1b_1, lp_m1r_1, ent1, "fork_af")
        c_fk = fit_rank1(model, adapters, s_seqs1, s_rs1, idx1, t_fk, tok_s.pad_token_id, shared_vocab, 96, 8, 5e-4, device, args.seed)
        st_fk = extract_adapter_state(adapters)
        save_adapter_hub(st_fk, "adapters/r1_code_inst_fork_compiler_s42.pt", args.hf_repo)
        for alpha in [1.0, 1.5]:
            lbl = f"r1_code_inst_fork_compiler_a{alpha}"
            saved_states[lbl] = (st_fk, alpha)
            if lbl not in report["variants"]:
                ev = eval_both(st_fk, alpha)
                report["variants"][lbl] = {"compile": c_fk, "eval": ev}
                print(f"  -> {lbl}: HE+={ev['humaneval_plus']['avg_at_k']} MBPP+={ev['mbpp_plus']['avg_at_k']}", flush=True)
                upload()

        # Fork 2-round moving
        set_merged_adapter_mode(adapters, base_weights_cpu, st_fk, 1.0, device)
        s_seqs2, s_rs2, t_seqs2, t_rs2, _ = generate_student_prefixes(model, tok_s, tok_r, cal_msgs[256:512], shared_vocab, 64, device)
        s_all, sr_all = s_seqs1 + s_seqs2, s_rs1 + s_rs2
        t_all_seqs, tr_all = t_seqs1 + t_seqs2, t_rs1 + t_rs2
        idx_all, lp_pi1_all, ent_pi1_all = cache_topk_student(model, s_all, sr_all, tok_s.pad_token_id, shared_vocab, 32, 8, device)
        restore_pristine_base(adapters, base_weights_cpu, device)
        model.to("cpu"); torch.cuda.empty_cache()
        lp_m1b_all = gather_on_indices(m1_base_id, t_all_seqs, tr_all, idx_all, tok_r.pad_token_id, shared_vocab, 8, device)
        lp_m1r_all = gather_on_indices(m1_rl_id, t_all_seqs, tr_all, idx_all, tok_r.pad_token_id, shared_vocab, 8, device)
        model.to(device)

        t_mov = build_targets(lp_pi1_all, lp_m1b_all, lp_m1r_all, ent_pi1_all, "fork_af")
        c_mov = fit_rank1(model, adapters, s_all, sr_all, idx_all, t_mov, tok_s.pad_token_id, shared_vocab, 128, 8, 5e-4, device, args.seed)
        st_mov = extract_adapter_state(adapters)
        saved_states["r1_code_inst_fork_2round_moving_a1.0"] = (st_mov, 1.0)
        save_adapter_hub(st_mov, "adapters/r1_code_inst_fork_2round_moving_s42.pt", args.hf_repo)
        if "r1_code_inst_fork_2round_moving_a1.0" not in report["variants"]:
            ev = eval_both(st_mov, 1.0)
            report["variants"]["r1_code_inst_fork_2round_moving_a1.0"] = {"compile": c_mov, "eval": ev}
            print(f"  -> Fork 2R Moving: HE+={ev['humaneval_plus']['avg_at_k']} MBPP+={ev['mbpp_plus']['avg_at_k']}", flush=True)
            upload()
        restore_pristine_base(adapters, base_weights_cpu, device)
    else:
        for lbl, rpath, alpha in [
            ("r1_code_inst_alltok_direct_opd_a1.0", "adapters/r1_code_inst_alltok_direct_opd_s42.pt", 1.0),
            ("r1_code_inst_fork_compiler_a1.0", "adapters/r1_code_inst_fork_compiler_s42.pt", 1.0),
            ("r1_code_inst_fork_compiler_a1.5", "adapters/r1_code_inst_fork_compiler_s42.pt", 1.5),
            ("r1_code_inst_fork_2round_moving_a1.0", "adapters/r1_code_inst_fork_2round_moving_s42.pt", 1.0),
        ]:
            st = torch.load(hf_hub_download(args.hf_repo, rpath, repo_type="dataset"), map_location="cpu", weights_only=True)
            saved_states[lbl] = (st, alpha)

    # 3. HumanEval+ Pass@32/64 on Base, AllTok, best 1-round Fork, and 2-round Fork Moving
    best_1r = max(["r1_code_inst_fork_compiler_a1.0", "r1_code_inst_fork_compiler_a1.5"],
                  key=lambda k: report["variants"][k]["eval"]["humaneval_plus"]["avg_at_k"])
    p64_list = [
        ("qwen3_17b_instruct_base", None, 0.0),
        ("r1_code_inst_alltok_direct_opd_a1.0", *saved_states["r1_code_inst_alltok_direct_opd_a1.0"]),
        (best_1r, *saved_states[best_1r]),
        ("r1_code_inst_fork_2round_moving_a1.0", *saved_states["r1_code_inst_fork_2round_moving_a1.0"]),
    ]
    for kname, st_ad, alpha in p64_list:
        if kname in report["pass64"]:
            continue
        print(f"[Pass@64] Evaluating {kname} on HumanEval+ (164 x 64)...", flush=True)
        set_merged_adapter_mode(adapters, base_weights_cpu, st_ad, alpha, device)
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        r64 = run_code_eval_set(
            model, tok_s, he_prompts_s,
            lambda idx, txt: f"{extract_code(txt, he_items[idx]['prompt'], he_items[idx]['entry_point'])}\n\n{he_items[idx]['test']}\n\ncheck({he_items[idx]['entry_point']})\n",
            k=64, batch_size=args.batch_size, device=device, measure_entropy=False, check_no_think=True,
        )
        restore_pristine_base(adapters, base_weights_cpu, device)
        report["pass64"][kname] = r64
        print(f"  -> {kname} Pass@64: {r64['curve']}", flush=True)
        upload()

    upload()
    print("=== UPGRADE2_DONE ===", flush=True)


if __name__ == "__main__":
    main()
