import os, json, time, gc, math
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(1)
np.random.seed(42)
torch.manual_seed(42)

BASE_DIR = os.path.expanduser("~/.cache/rlvr_tmp/fwdscan")
OUT_DIR = os.path.expanduser("~/.cache/rlvr_tmp/research_lane4")

# Procedural deterministic math/concept probes for Plato's Key alignment (NO shipped teacher traces)
PROBES = []
for a in range(2, 18):
    for b in range(2, 10):
        if len(PROBES) < 128:
            ops = [
                f"Compute {a} + {b} =",
                f"Compute {a} * {b} =",
                f"If x = {a} and y = {b}, then x + y =",
                f"The sum of {a} and {b} is",
            ]
            PROBES.append(ops[len(PROBES) % 4])

# Held-out math reasoning contexts (train split = first 16, test split = last 16)
CONTEXTS = [
    "Problem: Find the sum of all integers from 1 to 10. Solution: To find the sum, we use the formula n(n+1)/2. Here n = 10, so we calculate 10 * 11 / 2 = 55. Wait, let me double check: 1+2+3+4+5+6+7+8+9+10 = 55. Therefore, the answer is 55.",
    "Problem: Solve 3x + 7 = 22. Solution: First subtract 7 from both sides to get 3x = 15. Next divide both sides by 3 to obtain x = 5. Let us verify: 3(5) + 7 = 15 + 7 = 22, which is correct. Thus x = 5.",
    "Problem: What is the area of a triangle with base 8 and height 5? Solution: The area formula is (1/2) * base * height. Substituting base = 8 and height = 5 gives (1/2) * 8 * 5 = 20. Wait, check units: 8 * 5 = 40, divided by 2 is 20.",
    "Problem: A train travels 120 miles in 2 hours. What is its average speed? Solution: Speed equals distance divided by time. So speed = 120 / 2 = 60 miles per hour. Checking: 60 * 2 = 120. The final answer is 60.",
    "Problem: Factor x^2 - 9. Solution: Notice that 9 = 3^2, so this is a difference of squares. Using a^2 - b^2 = (a - b)(a + b), we get (x - 3)(x + 3). Let us expand to check: x^2 + 3x - 3x - 9 = x^2 - 9.",
    "Problem: Find the prime factorization of 36. Solution: Start by dividing 36 by 2 to get 18. Divide 18 by 2 to get 9. Since 9 = 3 * 3, we have 36 = 2^2 * 3^2. Check: 4 * 9 = 36.",
    "Problem: If 2y - 4 = 10, find y. Solution: Add 4 to both sides: 2y = 14. Divide by 2: y = 7. Let me check by plugging y = 7 back in: 2(7) - 4 = 14 - 4 = 10. Therefore y = 7.",
    "Problem: What is 15% of 200? Solution: Convert 15% to a decimal, which is 0.15. Multiply 0.15 by 200. Alternatively, 10% of 200 is 20 and 5% is 10, so 20 + 10 = 30. Hence the answer is 30.",
    "Problem: A rectangle has length 9 and width 4. Find its perimeter. Solution: Perimeter equals 2 * (length + width). First add 9 + 4 = 13. Then multiply by 2 to get 26. Wait, check: 9 + 9 + 4 + 4 = 26.",
    "Problem: Simplify (2^3) * (2^4). Solution: When multiplying powers with the same base, add the exponents. So 3 + 4 = 7, giving 2^7. Computing 2^7: 2*2*2*2*2*2*2 = 128. Check: 8 * 16 = 128.",
    "Problem: Solve x^2 - 5x + 6 = 0. Solution: We need two numbers that multiply to 6 and add to -5. Those numbers are -2 and -3. So (x - 2)(x - 3) = 0, which gives x = 2 or x = 3. Check: 4 - 10 + 6 = 0.",
    "Problem: Find the greatest common divisor of 24 and 36. Solution: The divisors of 24 are 1, 2, 3, 4, 6, 8, 12, 24. For 36 they are 1, 2, 3, 4, 6, 9, 12, 18, 36. The largest common divisor is 12.",
    "Problem: If a fair die is rolled, what is the probability of getting an even number? Solution: There are 6 outcomes: 1, 2, 3, 4, 5, 6. The even outcomes are 2, 4, 6, which is 3 outcomes. So the probability is 3/6 = 1/2.",
    "Problem: Find the slope of the line through (1, 2) and (4, 11). Solution: Slope m = (y2 - y1) / (x2 - x1) = (11 - 2) / (4 - 1) = 9 / 3 = 3. Check: starting at (1, 2), moving right 3 increases y by 9 to 11.",
    "Problem: How many minutes are in 3.5 hours? Solution: Each hour has 60 minutes. Multiply 3.5 by 60: 3 * 60 = 180, and 0.5 * 60 = 30. Adding them gives 180 + 30 = 210 minutes.",
    "Problem: Evaluate 4! + 3!. Solution: First compute 4! = 4 * 3 * 2 * 1 = 24. Next compute 3! = 3 * 2 * 1 = 6. Adding them gives 24 + 6 = 30. Wait, double check: 24 + 6 = 30.",
    # --- Held-out test split (16 contexts) ---
    "Problem: Solve 5x - 8 = 17. Solution: First add 8 to both sides to get 5x = 25. Next divide both sides by 5 to find x = 5. Let us verify: 5(5) - 8 = 25 - 8 = 17. Therefore x = 5.",
    "Problem: Find the area of a circle with radius 3. Solution: The area of a circle is pi * r^2. Since r = 3, r^2 = 9. Therefore the area is 9*pi. Check: radius squared is 3 * 3 = 9.",
    "Problem: What is the sum of the interior angles of a pentagon? Solution: Use the formula (n - 2) * 180 degrees where n is the number of sides. For a pentagon, n = 5, so (5 - 2) * 180 = 3 * 180 = 540 degrees.",
    "Problem: Simplify 3(x + 4) - 2x. Solution: First distribute the 3 to get 3x + 12 - 2x. Then combine like terms: 3x - 2x = x. Thus the simplified expression is x + 12. Check with x = 1: 3(5) - 2 = 13 and 1 + 12 = 13.",
    "Problem: Find the median of 3, 9, 5, 12, 7. Solution: First sort the numbers in ascending order: 3, 5, 7, 9, 12. Since there are 5 numbers, the middle one is the third value, which is 7.",
    "Problem: If 4 notebooks cost 12 dollars, how much do 7 notebooks cost? Solution: First find the price of one notebook: 12 / 4 = 3 dollars. Then multiply by 7: 7 * 3 = 21 dollars. Check: 21 / 7 = 3.",
    "Problem: Compute the hypotenuse of a right triangle with legs 6 and 8. Solution: By the Pythagorean theorem, c^2 = 6^2 + 8^2 = 36 + 64 = 100. Taking the square root gives c = 10.",
    "Problem: What is the remainder when 47 is divided by 5? Solution: Divide 47 by 5: 5 * 9 = 45, which is the largest multiple of 5 below 47. Subtract 45 from 47 to get a remainder of 2.",
    "Problem: Solve for x: x/4 + 3 = 9. Solution: Subtract 3 from both sides: x/4 = 6. Multiply both sides by 4: x = 24. Wait, let me verify: 24/4 + 3 = 6 + 3 = 9. So x = 24.",
    "Problem: Find 20% of 85. Solution: 10% of 85 is 8.5. Therefore 20% is 2 * 8.5 = 17. Alternatively, 0.2 * 85 = 17. Both methods agree on 17.",
    "Problem: Factor x^2 + 7x + 12. Solution: Look for two numbers whose product is 12 and sum is 7. Try 3 and 4: 3 * 4 = 12 and 3 + 4 = 7. Therefore the factored form is (x + 3)(x + 4).",
    "Problem: How many ways can 3 books be arranged on a shelf? Solution: There are 3 choices for the first spot, 2 for the second, and 1 for the third. So the number of permutations is 3! = 3 * 2 * 1 = 6.",
    "Problem: Find the average of 10, 15, 20, and 35. Solution: First compute the sum: 10 + 15 + 20 + 35 = 80. Since there are 4 numbers, divide 80 by 4 to get 20.",
    "Problem: If a = 2 and b = 5, evaluate a^3 + 2b. Solution: First compute a^3 = 2^3 = 8. Next compute 2b = 2 * 5 = 10. Adding them gives 8 + 10 = 18. Check: 8 + 10 = 18.",
    "Problem: Solve 2x + 3y = 12 for y when x = 3. Solution: Substitute x = 3 into the equation: 2(3) + 3y = 12, which is 6 + 3y = 12. Subtract 6 to get 3y = 6, so y = 2.",
    "Problem: What is the least common multiple of 6 and 8? Solution: Multiples of 6 are 6, 12, 18, 24, 30. Multiples of 8 are 8, 16, 24, 32. The smallest common multiple is 24.",
]

def load_model(name):
    path = os.path.join(BASE_DIR, name)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    mod = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, torch_dtype=torch.float32)
    mod.eval()
    return tok, mod

def get_unembed_and_ln(mod):
    # Returns final layernorm module (or identity) and lm_head weight
    lm_head = mod.get_output_embeddings()
    ln = None
    if hasattr(mod, "model") and hasattr(mod.model, "norm"):
        ln = mod.model.norm
    elif hasattr(mod, "model") and hasattr(mod.model, "decoder") and hasattr(mod.model.decoder, "final_layer_norm"):
        ln = mod.model.decoder.final_layer_norm
    elif hasattr(mod, "transformer") and hasattr(mod.transformer, "ln_f"):
        ln = mod.transformer.ln_f
    elif hasattr(mod, "gpt_neox") and hasattr(mod.gpt_neox, "final_layer_norm"):
        ln = mod.gpt_neox.final_layer_norm
    return ln, lm_head

def share_closed(logits_base, true_shift, pred_shift):
    # KL(softmax(base+true) || softmax(base+pred)) vs KL(softmax(base+true) || softmax(base))
    p_target = F.softmax(logits_base + true_shift, dim=-1)
    log_p_target = F.log_softmax(logits_base + true_shift, dim=-1)
    log_p_base = F.log_softmax(logits_base, dim=-1)
    log_p_pred = F.log_softmax(logits_base + pred_shift, dim=-1)
    kl0 = (p_target * (log_p_target - log_p_base)).sum(dim=-1).mean().item()
    kl1 = (p_target * (log_p_target - log_p_pred)).sum(dim=-1).mean().item()
    return 100.0 * (1.0 - kl1 / max(kl0, 1e-8)), kl0, kl1

t0 = time.time()
print("=== STEP 1: Extract smol & smoli (source pair) on CONTEXTS and PROBES ===")
tok_s, mod_s = load_model("smol")
ln_s, head_s = get_unembed_and_ln(mod_s)
L_s = mod_s.config.num_hidden_layers
d_s = mod_s.config.hidden_size
rel_depths = [0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
layer_idxs_s = [max(1, int(round(r * L_s))) for r in rel_depths]
plato_idx_s = int(round(0.65 * L_s))

# 1a. Probes for Plato's Key (last token hidden state at plato_idx_s)
with torch.no_grad():
    probe_H_s = []
    for pr in PROBES:
        ids = tok_s(pr, return_tensors="pt").input_ids
        out = mod_s(ids, output_hidden_states=True)
        probe_H_s.append(out.hidden_states[plato_idx_s][0, -1].numpy())
    probe_H_s = np.stack(probe_H_s)  # [128, d_s]

# 1b. Contexts: base logits, entropy, top-8 candidates, DepthVote features, PerturbSens, FateCompile, and plato hidden states
K = 8
all_smol_data = []
with torch.no_grad():
    for ci, txt in enumerate(CONTEXTS):
        ids = tok_s(txt, return_tensors="pt").input_ids  # [1, T]
        out = mod_s(ids, output_hidden_states=True)
        logits = out.logits[0, :-1]  # [T-1, V]
        probs = F.softmax(logits, dim=-1)
        ent = -(probs * F.log_softmax(logits, dim=-1)).sum(dim=-1)  # [T-1]
        # Top 20% high-entropy positions
        thresh = torch.quantile(ent, 0.80)
        fork_pos = torch.where(ent >= thresh)[0].tolist()
        topv, topi = torch.topk(logits, K, dim=-1)  # [T-1, K]

        # DepthVote features at fork_pos: [len(fork_pos), K, len(rel_depths)*2 + 2]
        depth_feats = []
        h_plato = out.hidden_states[plato_idx_s][0, fork_pos].numpy()  # [F, d_s]
        for pos in fork_pos:
            cands = topi[pos]  # [K]
            # Logit lens across rel_depths
            p_curve = []
            l_curve = []
            for li in layer_idxs_s:
                h_l = out.hidden_states[li][0, pos]
                h_ln = ln_s(h_l) if ln_s is not None else h_l
                ll = head_s(h_ln)
                lp = F.softmax(ll, dim=-1)
                # z-score candidate logits within top-K
                cl = ll[cands]
                cl_z = (cl - cl.mean()) / (cl.std() + 1e-5)
                p_curve.append(lp[cands].numpy())
                l_curve.append(cl_z.numpy())
            p_curve = np.stack(p_curve, axis=-1)  # [K, R]
            l_curve = np.stack(l_curve, axis=-1)  # [K, R]
            l_vel = np.diff(l_curve, axis=-1)     # [K, R-1]
            # Base probs & rank
            bp = probs[pos, cands].numpy()[:, None]
            rk = (np.arange(K) / K)[:, None]
            feat = np.concatenate([p_curve, l_curve, l_vel, bp, rk], axis=-1)  # [K, 3R+1]
            depth_feats.append(feat)
        depth_feats = np.stack(depth_feats)  # [F, K, D_dv]

        # PerturbSens: add 4 isotropic Gaussian perturbations at layer L_s-2 and measure logit variance per candidate
        sens_feats = []
        h_pre = out.hidden_states[L_s - 2][0, fork_pos]  # [F, d_s]
        base_top_lp = F.log_softmax(logits[fork_pos], dim=-1).gather(1, topi[fork_pos])  # [F, K]
        # Approximate sensitivity via direct final-layer residual noise (exact local Jacobian of head+last block)
        h_last = out.hidden_states[L_s][0, fork_pos]  # [F, d_s]
        noise_scale = 0.05 * h_last.norm(dim=-1, keepdim=True) / math.sqrt(d_s)
        deltas_n = []
        for _ in range(6):
            hn = h_last + torch.randn_like(h_last) * noise_scale
            ln_out = head_s(ln_s(hn))
            lp_n = F.log_softmax(ln_out, dim=-1).gather(1, topi[fork_pos])
            deltas_n.append((lp_n - base_top_lp).numpy())
        deltas_n = np.stack(deltas_n, axis=0)  # [6, F, K]
        sens_std = deltas_n.std(axis=0)        # [F, K]
        sens_mean = deltas_n.mean(axis=0)      # [F, K]
        # Also norm of unembedding vector for each candidate
        u_norms = head_s.weight[topi[fork_pos]].norm(dim=-1).numpy()  # [F, K]
        sens_feats = np.stack([sens_std, sens_mean, u_norms, base_top_lp.numpy()], axis=-1)  # [F, K, 4]

        # FateCompile: on a subsample of 4 forks per context (128 forks total), unroll top-4 candidates for H=8 greedy steps
        fate_pos = fork_pos[::max(1, len(fork_pos)//4)][:4]
        fate_feats = []
        for pos in fate_pos:
            prefix = ids[:, :pos+1]  # [1, pos+1]
            cands4 = topi[pos, :4]
            # Batch the 4 candidates!
            batch_ids = torch.cat([prefix.expand(4, -1), cands4[:, None]], dim=1)  # [4, pos+2]
            fut_lp = []
            fut_ent = []
            cur = batch_ids
            for step in range(8):
                o_f = mod_s(cur)
                lg_f = o_f.logits[:, -1, :]
                pr_f = F.softmax(lg_f, dim=-1)
                lpr_f = F.log_softmax(lg_f, dim=-1)
                e_f = -(pr_f * lpr_f).sum(dim=-1)
                nxt = lg_f.argmax(dim=-1)
                lp_chosen = lpr_f.gather(1, nxt[:, None]).squeeze(1)
                fut_lp.append(lp_chosen.numpy())
                fut_ent.append(e_f.numpy())
                cur = torch.cat([cur, nxt[:, None]], dim=1)
            fut_lp = np.stack(fut_lp, axis=-1)   # [4, 8]
            fut_ent = np.stack(fut_ent, axis=-1) # [4, 8]
            # Summary features per candidate: mean_lp, min_lp, mean_ent, ent_slope, early_ent, late_ent, base_lp
            f_mat = np.stack([
                fut_lp.mean(axis=-1),
                fut_lp.min(axis=-1),
                fut_ent.mean(axis=-1),
                fut_ent[:, 0] - fut_ent[:, -1],
                fut_ent[:, :3].mean(axis=-1),
                fut_ent[:, -3:].mean(axis=-1),
                F.log_softmax(logits[pos], dim=-1)[cands4].numpy(),
            ], axis=-1)  # [4, 7]
            # Relative to sibling mean
            f_mat_rel = f_mat - f_mat.mean(axis=0, keepdims=True)
            fate_feats.append(np.concatenate([f_mat, f_mat_rel], axis=-1))  # [4, 14]
        fate_feats = np.stack(fate_feats)  # [len(fate_pos), 4, 14]

        all_smol_data.append({
            "ids": ids[0].numpy(),
            "fork_pos": fork_pos,
            "fate_pos": fate_pos,
            "topi": topi[fork_pos].numpy(),
            "topv": topv[fork_pos].numpy(),
            "base_logits_forks": logits[fork_pos].numpy(),  # save full only on forks? No, save top-8 + shared words!
            "depth_feats": depth_feats,
            "sens_feats": sens_feats,
            "fate_feats": fate_feats,
            "h_plato": h_plato,
        })

del mod_s; gc.collect()
print(f"Loaded & scanned smol in {time.time()-t0:.1f}s")

# Now load smoli to get TRUE post-training shift on the exact same forks & hidden states!
t1 = time.time()
tok_si, mod_si = load_model("smoli")
with torch.no_grad():
    for ci, txt in enumerate(CONTEXTS):
        d = all_smol_data[ci]
        ids = torch.tensor(d["ids"])[None, :]
        out = mod_si(ids, output_hidden_states=True)
        logits_i = out.logits[0, :-1]
        fp = d["fork_pos"]
        topi = torch.tensor(d["topi"])
        # True shift on top-8 candidates
        lp_s = F.log_softmax(torch.tensor(d["base_logits_forks"]), dim=-1)
        lp_i = F.log_softmax(logits_i[fp], dim=-1)
        shift_full = (lp_i - lp_s)  # [F, V]
        d["true_shift_top8"] = shift_full.gather(1, topi).numpy()
        d["true_shift_full"] = shift_full.numpy()
        # Fate true shift
        fate_idx = [fp.index(p) for p in d["fate_pos"]]
        d["true_shift_fate4"] = d["true_shift_top8"][fate_idx, :4]
        # True residual delta at plato_idx_s
        h_plato_i = out.hidden_states[plato_idx_s][0, fp].numpy()
        d["dh_plato"] = h_plato_i - d["h_plato"]
del mod_si; gc.collect()
print(f"Scanned smoli in {time.time()-t1:.1f}s")

# === EVALUATE MECHANISMS A (DepthVote), B (FateCompile), C (PerturbSens) WITHIN-MODEL (train 0..15, test 16..31) ===
def eval_cand_predictor(name, X_tr, Y_tr, L_tr, X_te, Y_te, L_te, ridge=10.0):
    # X: [N, K, F], Y: [N, K] true shift, L: [N, K] base logits
    N_tr, K_, F_ = X_tr.shape
    N_te = X_te.shape[0]
    # Center Y per fork
    Y_tr_c = Y_tr - Y_tr.mean(axis=1, keepdims=True)
    Y_te_c = Y_te - Y_te.mean(axis=1, keepdims=True)
    # Center X per fork so it's purely relative among alternatives
    X_tr_r = X_tr - X_tr.mean(axis=1, keepdims=True)
    X_te_r = X_te - X_te.mean(axis=1, keepdims=True)
    mu = X_tr_r.reshape(-1, F_).mean(0)
    sd = X_tr_r.reshape(-1, F_).std(0) + 1e-5
    Xn_tr = ((X_tr_r - mu) / sd).reshape(-1, F_)
    Xn_te = ((X_te_r - mu) / sd).reshape(-1, F_)
    # Ridge regression
    W = np.linalg.solve(Xn_tr.T @ Xn_tr + ridge * np.eye(F_), Xn_tr.T @ Y_tr_c.reshape(-1))
    pred_te = (Xn_te @ W).reshape(N_te, K_)
    pred_te = pred_te - pred_te.mean(axis=1, keepdims=True)
    # Also optimal scalar temperature baseline on base logits
    L_te_c = L_te - L_te.mean(axis=1, keepdims=True)
    L_tr_c = L_tr - L_tr.mean(axis=1, keepdims=True)
    alpha = (L_tr_c * Y_tr_c).sum() / ((L_tr_c**2).sum() + 1e-8)
    pred_temp = alpha * L_te_c

    sc_pred, kl0, kl1 = share_closed(torch.tensor(L_te), torch.tensor(Y_te_c), torch.tensor(pred_te))
    sc_temp, _, _ = share_closed(torch.tensor(L_te), torch.tensor(Y_te_c), torch.tensor(pred_temp))
    corr = np.corrcoef(pred_te.reshape(-1), Y_te_c.reshape(-1))[0, 1]
    top1_acc = (pred_te.argmax(1) == Y_te_c.argmax(1)).mean() * 100
    print(f"[{name:14s}] corr={corr:+.3f} | top1_pick={top1_acc:4.1f}% (rand {100/K_:.1f}%) | share_closed={sc_pred:+5.1f}% (temp_only={sc_temp:+5.1f}%)")
    return W, mu, sd

X_dv_tr = np.concatenate([d["depth_feats"] for d in all_smol_data[:16]], axis=0)
X_dv_te = np.concatenate([d["depth_feats"] for d in all_smol_data[16:]], axis=0)
X_sn_tr = np.concatenate([d["sens_feats"] for d in all_smol_data[:16]], axis=0)
X_sn_te = np.concatenate([d["sens_feats"] for d in all_smol_data[16:]], axis=0)
Y8_tr = np.concatenate([d["true_shift_top8"] for d in all_smol_data[:16]], axis=0)
Y8_te = np.concatenate([d["true_shift_top8"] for d in all_smol_data[16:]], axis=0)
L8_tr = np.concatenate([d["topv"] for d in all_smol_data[:16]], axis=0)
L8_te = np.concatenate([d["topv"] for d in all_smol_data[16:]], axis=0)

X_ft_tr = np.concatenate([d["fate_feats"] for d in all_smol_data[:16]], axis=0)
X_ft_te = np.concatenate([d["fate_feats"] for d in all_smol_data[16:]], axis=0)
Y4_tr = np.concatenate([d["true_shift_fate4"] for d in all_smol_data[:16]], axis=0)
Y4_te = np.concatenate([d["true_shift_fate4"] for d in all_smol_data[16:]], axis=0)
L4_tr = np.concatenate([d["topv"][[d["fork_pos"].index(p) for p in d["fate_pos"]], :4] for d in all_smol_data[:16]], axis=0)
L4_te = np.concatenate([d["topv"][[d["fork_pos"].index(p) for p in d["fate_pos"]], :4] for d in all_smol_data[16:]], axis=0)

print(f"\n=== WITHIN-MODEL KILL TESTS (smol -> smoli; train forks={len(Y8_tr)}, test forks={len(Y8_te)}, fate test={len(Y4_te)}) ===")
W_dv, mu_dv, sd_dv = eval_cand_predictor("DepthVote", X_dv_tr, Y8_tr, L8_tr, X_dv_te, Y8_te, L8_te, ridge=50.0)
W_sn, mu_sn, sd_sn = eval_cand_predictor("PerturbSens", X_sn_tr, Y8_tr, L8_tr, X_sn_te, Y8_te, L8_te, ridge=50.0)
W_ft, mu_ft, sd_ft = eval_cand_predictor("FateCompile", X_ft_tr, Y4_tr, L4_tr, X_ft_te, Y4_te, L4_te, ridge=50.0)

# === EXPERIMENT D: PLATO'S KEY RESIDUAL-DELTA TRANSPORT (smol -> unseen gpt2, opt, pythia) ===
print("\n=== PLATO'S KEY RESIDUAL-DELTA TRANSPORT (smol -> unseen families) ===")
# Fit smol PCA & linear delta operator g_theta(h_s) -> dh_s on train split ONLY
H_s_tr = np.concatenate([d["h_plato"] for d in all_smol_data[:16]], axis=0)   # [N_tr, d_s]
dH_s_tr = np.concatenate([d["dh_plato"] for d in all_smol_data[:16]], axis=0) # [N_tr, d_s]
H_s_te = np.concatenate([d["h_plato"] for d in all_smol_data[16:]], axis=0)   # [N_te, d_s]
dH_s_te = np.concatenate([d["dh_plato"] for d in all_smol_data[16:]], axis=0) # [N_te, d_s]

# Fit mean shift and linear operator in smol's space (on train split only)
mean_dh_s = dH_s_tr.mean(axis=0)  # [d_s]
mu_H_s = H_s_tr.mean(axis=0)
Xc = H_s_tr - mu_H_s
Yc = dH_s_tr - mean_dh_s
G_lin = np.linalg.solve(Xc.T @ Xc + 100.0 * np.eye(d_s), Xc.T @ Yc)  # [d_s, d_s]
# Check R^2 of G_lin on held-out smol forks
pred_dh_s_te = (H_s_te - mu_H_s) @ G_lin + mean_dh_s
r2_mean = 1.0 - ((dH_s_te - mean_dh_s)**2).sum() / ((dH_s_te)**2).sum()
r2_lin = 1.0 - ((dH_s_te - pred_dh_s_te)**2).sum() / ((dH_s_te)**2).sum()
print(f"Within-smol dh_plato prediction: R2(const_mean)={r2_mean:.3f}, R2(linear_op)={r2_lin:.3f}")

# Check within-smol upper-layer injection ceiling on held-out contexts!
tok_s, mod_s = load_model("smol")
with torch.no_grad():
    # Evaluate KL closed on held-out smol forks when patching layer plato_idx_s with (a) true dh, (b) pred_dh, (c) mean_dh
    def eval_smol_patch(mode):
        kls0, kls1 = [], []
        idx_off = 0
        for ci in range(16, 32):
            d = all_smol_data[ci]
            ids = torch.tensor(d["ids"])[None, :]
            fp = d["fork_pos"]
            n_f = len(fp)
            if mode == "true":
                dh = torch.tensor(d["dh_plato"], dtype=torch.float32)
            elif mode == "lin":
                dh = torch.tensor(pred_dh_s_te[idx_off:idx_off+n_f], dtype=torch.float32)
            elif mode == "mean":
                dh = torch.tensor(np.tile(mean_dh_s, (n_f, 1)), dtype=torch.float32)
            idx_off += n_f
            # Hook at layer plato_idx_s-1 output (which is hidden_states[plato_idx_s])
            def hook_fn(module, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                h2 = h.clone()
                h2[0, fp] = h2[0, fp] + dh
                return (h2,) + out[1:] if isinstance(out, tuple) else h2
            handle = mod_s.model.layers[plato_idx_s - 1].register_forward_hook(hook_fn)
            out_p = mod_s(ids)
            handle.remove()
            lg_p = out_p.logits[0, fp]
            lg_0 = torch.tensor(d["base_logits_forks"])
            sh_t = torch.tensor(d["true_shift_full"])
            sc, kl0, kl1 = share_closed(lg_0, sh_t, lg_p - lg_0)
            kls0.append(kl0); kls1.append(kl1)
        return 100.0 * (1.0 - np.mean(kls1)/np.mean(kls0))

    print(f"Within-smol layer-{plato_idx_s} patch share closed: true_dh={eval_smol_patch('true'):+.1f}%, linear_op={eval_smol_patch('lin'):+.1f}%, const_mean={eval_smol_patch('mean'):+.1f}%")
del mod_s; gc.collect()

# Now test CROSS-FAMILY on unseen gpt2, opt, pythia!
# Shared single-token words between smol and each target model
VOCAB_WORDS = json.load(open(os.path.join(BASE_DIR, "vocab_words.json")))
# Also add space-prefixed variants
CAND_WORDS = list(dict.fromkeys(VOCAB_WORDS + [" " + w for w in VOCAB_WORDS]))

# Precompute smol's true shift on last-token of 16 test contexts (exact string-aligned prompts!)
# Use sentence-level exact prefixes (16 test prompts ending at math decision points)
TEST_PREFIXES = [
    "Problem: Solve 5x - 8 = 17. Solution:",
    "Problem: Solve 5x - 8 = 17. Solution: First add 8 to both sides to get 5x = 25.",
    "Problem: Find the area of a circle with radius 3. Solution:",
    "Problem: Find the area of a circle with radius 3. Solution: The area of a circle is pi * r^2.",
    "Problem: Simplify 3(x + 4) - 2x. Solution:",
    "Problem: Simplify 3(x + 4) - 2x. Solution: First distribute the 3 to get 3x + 12 - 2x.",
    "Problem: Find the median of 3, 9, 5, 12, 7. Solution:",
    "Problem: If 4 notebooks cost 12 dollars, how much do 7 notebooks cost? Solution:",
    "Problem: Compute the hypotenuse of a right triangle with legs 6 and 8. Solution:",
    "Problem: What is the remainder when 47 is divided by 5? Solution:",
    "Problem: Solve for x: x/4 + 3 = 9. Solution:",
    "Problem: Solve for x: x/4 + 3 = 9. Solution: Subtract 3 from both sides: x/4 = 6.",
    "Problem: Find 20% of 85. Solution:",
    "Problem: Factor x^2 + 7x + 12. Solution:",
    "Problem: Find the average of 10, 15, 20, and 35. Solution:",
    "Problem: What is the least common multiple of 6 and 8? Solution:",
]

tok_s, mod_s = load_model("smol")
tok_si, mod_si = load_model("smoli")
smol_pref_shift = []
smol_pref_dh = []
with torch.no_grad():
    for pr in TEST_PREFIXES:
        ids = tok_s(pr, return_tensors="pt").input_ids
        o0 = mod_s(ids, output_hidden_states=True)
        o1 = mod_si(ids, output_hidden_states=True)
        sh = F.log_softmax(o1.logits[0, -1], dim=-1) - F.log_softmax(o0.logits[0, -1], dim=-1)
        smol_pref_shift.append(sh.numpy())
        smol_pref_dh.append((o1.hidden_states[plato_idx_s][0, -1] - o0.hidden_states[plato_idx_s][0, -1]).numpy())
smol_pref_shift = np.stack(smol_pref_shift) # [16, V_s]
smol_pref_dh = np.stack(smol_pref_dh)       # [16, d_s]
del mod_s, mod_si; gc.collect()

# Plato's Key source probe matrix centered & scaled
mu_p_s = probe_H_s.mean(axis=0)
P_s_c = probe_H_s - mu_p_s
scale_s = np.sqrt((P_s_c**2).sum() / len(P_s_c))
P_s_n = P_s_c / scale_s  # [128, d_s]

for tgt in ["gpt2", "opt", "pythia"]:
    tok_t, mod_t = load_model(tgt)
    L_t = mod_t.config.num_hidden_layers
    d_t = mod_t.config.hidden_size
    plato_idx_t = int(round(0.65 * L_t))

    # Build shared single-token vocabulary overlap between smol and tgt
    s_ids, t_ids = [], []
    for w in CAND_WORDS:
        es = tok_s.encode(w, add_special_tokens=False)
        et = tok_t.encode(w, add_special_tokens=False)
        if len(es) == 1 and len(et) == 1:
            s_ids.append(es[0]); t_ids.append(et[0])
    # Deduplicate by t_ids
    seen = set(); s_u, t_u = [], []
    for si, ti in zip(s_ids, t_ids):
        if ti not in seen:
            seen.add(ti); s_u.append(si); t_u.append(ti)

    # Fit Plato's Key on PROBES (centering + orthogonal Procrustes + uniform scale)
    with torch.no_grad():
        probe_H_t = []
        for pr in PROBES:
            ids = tok_t(pr, return_tensors="pt").input_ids
            out = mod_t(ids, output_hidden_states=True)
            probe_H_t.append(out.hidden_states[plato_idx_t][0, -1].numpy())
        probe_H_t = np.stack(probe_H_t)  # [128, d_t]
    mu_p_t = probe_H_t.mean(axis=0)
    P_t_c = probe_H_t - mu_p_t
    scale_t = np.sqrt((P_t_c**2).sum() / len(P_t_c))
    P_t_n = P_t_c / scale_t  # [128, d_t]

    # Orthogonal Procrustes via SVD of P_s_n^T @ P_t_n -> U S V^T, Q = U V^T maps d_s -> d_t (rank min(d_s, d_t))
    M = P_s_n.T @ P_t_n  # [d_s, d_t]
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    Q = U @ Vt  # [d_s, d_t] orthogonal map: h_s_norm @ Q -> h_t_norm
    # Random orthogonal control
    U_r, _, Vt_r = np.linalg.svd(np.random.randn(d_s, d_t), full_matrices=False)
    Q_rand = U_r @ Vt_r

    # Get layer container for hook
    if hasattr(mod_t, "transformer"):
        layer_mod = mod_t.transformer.h[plato_idx_t - 1]
    elif hasattr(mod_t, "model") and hasattr(mod_t.model, "decoder"):
        layer_mod = mod_t.model.decoder.layers[plato_idx_t - 1]
    elif hasattr(mod_t, "gpt_neox"):
        layer_mod = mod_t.gpt_neox.layers[plato_idx_t - 1]

    def eval_tgt_plato(mode, gain=1.0):
        kls0, kls1 = [], []
        with torch.no_grad():
            for pi, pr in enumerate(TEST_PREFIXES):
                ids = tok_t(pr, return_tensors="pt").input_ids
                out0 = mod_t(ids, output_hidden_states=True)
                lg0 = out0.logits[0, -1, t_u]  # [V_shared]
                true_sh = torch.tensor(smol_pref_shift[pi, s_u], dtype=torch.float32)
                true_sh = true_sh - true_sh.mean()

                h_t_cur = out0.hidden_states[plato_idx_t][0, -1].numpy()
                if mode == "oracle_dh":
                    dh_s = smol_pref_dh[pi]
                    dh_t = (dh_s / scale_s) @ Q * scale_t * gain
                elif mode == "lin_op":
                    # Map h_t -> h_s via Q^T, apply smol's linear_op, map back via Q
                    h_s_est = ((h_t_cur - mu_p_t) / scale_t) @ Q.T * scale_s + mu_p_s
                    dh_s = (h_s_est - mu_H_s) @ G_lin + mean_dh_s
                    dh_t = (dh_s / scale_s) @ Q * scale_t * gain
                elif mode == "const_mean":
                    dh_t = (mean_dh_s / scale_s) @ Q * scale_t * gain
                elif mode == "rand_Q":
                    dh_s = smol_pref_dh[pi]
                    dh_t = (dh_s / scale_s) @ Q_rand * scale_t * gain

                dh_t_th = torch.tensor(dh_t, dtype=torch.float32)
                def hook_fn(module, inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    h2 = h.clone()
                    h2[0, -1] = h2[0, -1] + dh_t_th
                    return (h2,) + out[1:] if isinstance(out, tuple) else h2
                hdl = layer_mod.register_forward_hook(hook_fn)
                out1 = mod_t(ids)
                hdl.remove()
                lg1 = out1.logits[0, -1, t_u]
                sc, kl0, kl1 = share_closed(lg0, true_sh, lg1 - lg0)
                kls0.append(kl0); kls1.append(kl1)
        return 100.0 * (1.0 - np.mean(kls1)/np.mean(kls0))

    # Also test cross-family DepthVote on tgt (zero-shot W_dv trained only on smol!)
    ln_t, head_t = get_unembed_and_ln(mod_t)
    layer_idxs_t = [max(1, int(round(r * L_t))) for r in rel_depths]
    kls0_dv, kls1_dv = [], []
    with torch.no_grad():
        for pi, pr in enumerate(TEST_PREFIXES):
            ids = tok_t(pr, return_tensors="pt").input_ids
            out0 = mod_t(ids, output_hidden_states=True)
            lg0_full = out0.logits[0, -1]
            lg0_sh = lg0_full[t_u]
            true_sh = torch.tensor(smol_pref_shift[pi, s_u], dtype=torch.float32)
            # Take top-8 among shared tokens
            topv_t, idx8 = torch.topk(lg0_sh, K)
            cands_t = torch.tensor([t_u[i] for i in idx8.tolist()])
            t_sh8 = true_sh[idx8]
            t_sh8 = t_sh8 - t_sh8.mean()
            p_c, l_c = [], []
            for li in layer_idxs_t:
                h_l = out0.hidden_states[li][0, -1]
                h_ln = ln_t(h_l) if ln_t is not None else h_l
                ll = head_t(h_ln)
                lp = F.softmax(ll, dim=-1)
                cl = ll[cands_t]
                cl_z = (cl - cl.mean()) / (cl.std() + 1e-5)
                p_c.append(lp[cands_t].numpy())
                l_c.append(cl_z.numpy())
            p_c = np.stack(p_c, axis=-1)
            l_c = np.stack(l_c, axis=-1)
            l_v = np.diff(l_c, axis=-1)
            bp = F.softmax(lg0_full, dim=-1)[cands_t].numpy()[:, None]
            rk = (np.arange(K)/K)[:, None]
            ft = np.concatenate([p_c, l_c, l_v, bp, rk], axis=-1)
            ft = ft - ft.mean(axis=0, keepdims=True)
            pred8 = ((ft - mu_dv) / sd_dv) @ W_dv
            pred8 = pred8 - pred8.mean()
            _, kl0, kl1 = share_closed(topv_t, t_sh8, torch.tensor(pred8, dtype=torch.float32))
            kls0_dv.append(kl0); kls1_dv.append(kl1)
    sc_dv_x = 100.0 * (1.0 - np.mean(kls1_dv)/np.mean(kls0_dv))

    print(f"Target={tgt:6s} (shared_V={len(t_u):3d}, L={L_t:2d}, d={d_t:3d}) | PlatoKey: oracle_dh(1.0)={eval_tgt_plato('oracle_dh',1.0):+5.1f}%, oracle_dh(0.3)={eval_tgt_plato('oracle_dh',0.3):+5.1f}%, lin_op(0.3)={eval_tgt_plato('lin_op',0.3):+5.1f}%, const(0.3)={eval_tgt_plato('const_mean',0.3):+5.1f}%, rand_Q(0.3)={eval_tgt_plato('rand_Q',0.3):+5.1f}% | DepthVote_x={sc_dv_x:+5.1f}%")
    del mod_t; gc.collect()

print(f"\nTOTAL TIME: {time.time()-t0:.1f}s")
