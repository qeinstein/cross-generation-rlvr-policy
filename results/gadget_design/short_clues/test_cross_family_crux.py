import json
import os
import re
import time
import zlib
import lzma
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Import the 32 balanced multi-step math problems from test_bayes_fork.py,
# and also create a strictly positive-only (no "not <wrong>" wording) crux variant
# to cleanly diagnose lexical priming vs true causal localization.
import sys
sys.path.insert(0, os.path.expanduser("~/.cache/rlvr_tmp/dec27_2"))
from test_bayes_fork import PROBLEMS

# Positive-only cruxes (no mention of the wrong formula/value) for all 32 problems, strictly answer-free.
POS_CRUX = [
    "Because the linear term is negative and constant positive, both quadratic factors use subtraction.",
    "Divide 5! by the factorials of the counts of repeated letters L and E.",
    "Rectangle perimeter equals twice the sum of length and width.",
    "Reduce the base modulo the divisor by subtracting 6 from 7 first.",
    "The sum of interior angles of an n-sided polygon is (n - 2) * 180.",
    "Move -7 to the right side by adding 7 to both sides.",
    "Multiply the individual probabilities of independent events.",
    "Square both legs, sum those squares, and take the square root for the hypotenuse.",
    "Use the least common multiple lcm(4, 6) = 12 for the inclusion-exclusion overlap.",
    "Add 1 to both sides of x - 1 = 4 to isolate x.",
    "Apply the 20% discount to the new increased price of 100.",
    "An arithmetic series sum equals half the term count times first plus last.",
    "Triangle area equals one-half times base times height.",
    "The logarithm of a product equals the sum of the individual logarithms.",
    "Exclude only the empty set by subtracting 1 from the total subset count.",
    "Compute average speed as total distance divided by total travel time.",
    "Include the number 12 itself when summing all positive divisors.",
    "Expand (a + b)^2 and subtract 2ab to obtain a^2 + b^2.",
    "Count both residue classes mod 5 whose squares plus one are multiples of 5.",
    "Circle area equals pi times the radius squared.",
    "Divide the ordered pairs by 2! because committee order does not matter.",
    "Multiply x and y together in the final calculation.",
    "Remainder 1 selects the very first entry of the four-term cycle.",
    "Cube the side length (s^3) to find the volume of a cube.",
    "Add 10 to the value of x at the very end.",
    "Subtract the third interior angle from 180 to get the exterior angle.",
    "Compute twice Bob's share to find Alice's share.",
    "Select the largest prime from the prime factorization.",
    "Subtract the total purchase cost from 20 to find the change.",
    "Sum the x-coordinate and y-coordinate of the midpoint.",
    "Square the exponent k at the final step.",
    "Take the complement probability by subtracting 1/6 from 1.",
]

for i, (p, pc) in enumerate(zip(PROBLEMS, POS_CRUX)):
    ans = p["answer"]
    assert not re.search(rf"(?<![0-9A-Za-z]){re.escape(ans)}(?![0-9A-Za-z])", pc), f"Leak on {i}: {ans} in {pc}"


def batch_step_logprobs(model, tokenizer, prefix_list, step_texts):
    """Compute per-token log-prob for each step in step_texts across a batch of prefixes."""
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    full_texts = []
    all_spans = []
    for pref in prefix_list:
        ft = pref
        spans = []
        for s in step_texts:
            sep = " " if (ft and not ft.endswith(("\n", " "))) else ""
            start = len(ft) + len(sep)
            ft = ft + sep + s
            spans.append((start, len(ft)))
        full_texts.append(ft)
        all_spans.append(spans)

    enc = tokenizer(
        full_texts,
        return_offsets_mapping=True,
        return_tensors="pt",
        padding=True,
        add_special_tokens=True,
    )
    input_ids = enc["input_ids"]
    attn_mask = enc["attention_mask"]
    offsets_batch = enc["offset_mapping"].tolist()

    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attn_mask).logits  # [B, L, V]
    log_probs = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
    target_ids = input_ids[:, 1:]
    tok_lp_batch = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1).numpy()

    out = []
    for b in range(len(prefix_list)):
        valid_len = int(attn_mask[b].sum().item())
        spans = all_spans[b]
        offsets = offsets_batch[b]
        step_lps = [[] for _ in step_texts]
        for tok_idx in range(1, valid_len):
            c_start, c_end = offsets[tok_idx]
            if c_end <= c_start:
                continue
            mid = 0.5 * (c_start + c_end)
            for s_i, (a, e) in enumerate(spans):
                if a <= mid <= e:
                    step_lps[s_i].append(float(tok_lp_batch[b, tok_idx - 1]))
                    break
        out.append(step_lps)
    return out


def eval_model_fast(model_path, name):
    t0 = time.time()
    print(f"\n=== {name} ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32)
    model.eval()

    modes = ["crux", "pos_crux", "answer_only", "wrong_crux"]
    # 1. Localization on WRONG trace: delta = base_lp - cond_lp (should spike on err_idx if contradiction works)
    wrong_loc_mean = {m: 0 for m in modes}
    wrong_loc_max = {m: 0 for m in modes}
    # 2. Credit localization on FIXED trace (up to err_idx + fix): omega = cond_lp - base_lp
    #    Does omega spike on the FIX step (err_idx) over pre-error steps (0..err_idx-1)?
    fix_credit_gap = {m: [] for m in modes}  # mean(omega[err_idx]) - mean(omega[pre]) for err_idx > 0
    fix_credit_top1 = {m: 0 for m in modes}  # on err_idx > 0, does argmax_k mean(omega[k]) == err_idx?
    n_pre = 0
    # 3. Repair margin lift at cut point err_idx:
    #    Delta_margin = [lp(fix|cond) - lp(wrong|cond)] - [lp(fix|base) - lp(wrong|base)]
    lift_mean = {m: [] for m in modes}
    lift_sum = {m: [] for m in modes}
    lift_pos = {m: 0 for m in modes}
    base_pref_fix = 0
    cond_pref_fix = {m: 0 for m in modes}

    n = len(PROBLEMS)
    for idx, p in enumerate(PROBLEMS):
        err_i = p["err_idx"]
        wrong_crux = PROBLEMS[(idx + 7) % n]["crux"]

        prefs = [
            f"Problem: {p['problem']}\nSolution:",
            f"Problem: {p['problem']}\nHint: {p['crux']}\nSolution:",
            f"Problem: {p['problem']}\nHint: {POS_CRUX[idx]}\nSolution:",
            f"Problem: {p['problem']}\nFinal answer: {p['answer']}\nSolution:",
            f"Problem: {p['problem']}\nHint: {wrong_crux}\nSolution:",
        ]

        # Batch 1: score wrong trace across all 5 prefixes in ONE forward pass
        w_lps = batch_step_logprobs(model, tokenizer, prefs, p["steps_wrong"])
        base_w = w_lps[0]

        # Batch 2: score fixed trace (steps 0..err_i-1 + step_fix) across all 5 prefixes in ONE forward pass
        fixed_steps = p["steps_wrong"][:err_i] + [p["step_fix"]]
        f_lps = batch_step_logprobs(model, tokenizer, prefs, fixed_steps)
        base_f = f_lps[0]

        base_fix_m = float(np.mean(base_f[err_i]))
        base_wrg_m = float(np.mean(base_w[err_i]))
        base_fix_s = float(np.sum(base_f[err_i]))
        base_wrg_s = float(np.sum(base_w[err_i]))
        base_m_margin = base_fix_m - base_wrg_m
        base_s_margin = base_fix_s - base_wrg_s
        if base_m_margin > 0:
            base_pref_fix += 1
        if err_i > 0:
            n_pre += 1

        for m_idx, m in enumerate(modes):
            cond_w = w_lps[m_idx + 1]
            cond_f = f_lps[m_idx + 1]

            # (1) Wrong-trace localization
            s_mean, s_max = [], []
            for s_i in range(4):
                L = min(len(base_w[s_i]), len(cond_w[s_i]))
                d = np.array(base_w[s_i][:L]) - np.array(cond_w[s_i][:L])
                s_mean.append(float(np.mean(d)))
                s_max.append(float(np.max(d)))
            if int(np.argmax(s_mean)) == err_i:
                wrong_loc_mean[m] += 1
            if int(np.argmax(s_max)) == err_i:
                wrong_loc_max[m] += 1

            # (2) Winning-trace credit localization (omega = cond - base on fixed_steps)
            if err_i > 0:
                om_means = []
                for s_i in range(err_i + 1):
                    L = min(len(base_f[s_i]), len(cond_f[s_i]))
                    om = np.array(cond_f[s_i][:L]) - np.array(base_f[s_i][:L])
                    om_means.append(float(np.mean(om)))
                fix_credit_gap[m].append(om_means[err_i] - float(np.mean(om_means[:err_i])))
                if int(np.argmax(om_means)) == err_i:
                    fix_credit_top1[m] += 1

            # (3) Repair margin lift at cut point err_i
            cond_fix_m = float(np.mean(cond_f[err_i]))
            cond_wrg_m = float(np.mean(cond_w[err_i]))
            cond_fix_s = float(np.sum(cond_f[err_i]))
            cond_wrg_s = float(np.sum(cond_w[err_i]))
            cm_m = cond_fix_m - cond_wrg_m
            cm_s = cond_fix_s - cond_wrg_s
            lm = cm_m - base_m_margin
            ls = cm_s - base_s_margin
            lift_mean[m].append(lm)
            lift_sum[m].append(ls)
            if lm > 0:
                lift_pos[m] += 1
            if cm_m > 0:
                cond_pref_fix[m] += 1

    res = {
        "model": name,
        "elapsed_s": round(time.time() - t0, 1),
        "n_problems": n,
        "n_with_prefix": n_pre,
        "base_pref_fix": round(base_pref_fix / n, 4),
        "modes": {},
    }
    for m in modes:
        res["modes"][m] = {
            "wrong_loc_mean_acc": round(wrong_loc_mean[m] / n, 4),
            "wrong_loc_max_acc": round(wrong_loc_max[m] / n, 4),
            "fix_credit_top1_acc": round(fix_credit_top1[m] / n_pre, 4),
            "fix_credit_gap": round(float(np.mean(fix_credit_gap[m])), 4),
            "repair_lift_mean_lp": round(float(np.mean(lift_mean[m])), 4),
            "repair_lift_sum_lp": round(float(np.mean(lift_sum[m])), 4),
            "repair_lift_pos_rate": round(lift_pos[m] / n, 4),
            "cond_pref_fix": round(cond_pref_fix[m] / n, 4),
        }
    print(json.dumps(res, indent=2), flush=True)
    del model
    return res


if __name__ == "__main__":
    base_dir = Path(os.path.expanduser("~/.cache/rlvr_tmp/research_lane2/m"))
    models = [
        ("SmolLM2-135M (Base)", str(base_dir / "HuggingFaceTB_SmolLM2-135M")),
        ("SmolLM2-135M-Instruct", str(base_dir / "HuggingFaceTB_SmolLM2-135M-Instruct")),
        ("OPT-125m (Base)", str(base_dir / "facebook_opt-125m")),
        ("GPT-2 (Base)", str(base_dir / "openai-community_gpt2")),
        ("Pythia-70m (Base)", str(base_dir / "EleutherAI_pythia-70m")),
    ]
    results = []
    for name, path in models:
        if os.path.exists(path):
            results.append(eval_model_fast(path, name))
    out = Path(os.path.expanduser("~/.cache/rlvr_tmp/dec27_2/cross_family_crux_results.json"))
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {out}", flush=True)
