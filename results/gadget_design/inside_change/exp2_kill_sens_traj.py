import os, re, json, time, gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(2)
torch.set_flush_denormal(True)

T0 = time.time()
ROOT = "/home/fluxx/.cache/rlvr_tmp"
OUT_DIR = os.path.join(ROOT, "dec26_B")
os.makedirs(OUT_DIR, exist_ok=True)

# Load fit (192..1023) and choice (128..191) problems ONLY (NEVER 0..127 or >=1152!)
with open(os.path.join(ROOT, "research_lane3/g_student_s42_m2048_n1024.json")) as f:
    raw_g = json.load(f)
problems = {int(o["k"]): o["problem"] for o in raw_g if 128 <= int(o["k"]) <= 1023}
del raw_g

with open(os.path.join(ROOT, "shared/student_token_bytes_hex.json")) as f:
    hex_toks = json.load(f)

QDIR = os.path.join(ROOT, "shared/qwen_teacher")
q_prompt = np.load(os.path.join(QDIR, "prompt.npy"))
q_idoff = np.load(os.path.join(QDIR, "idoff.npy"))
q_plen = np.load(os.path.join(QDIR, "plen.npy"))
q_ids = np.load(os.path.join(QDIR, "ids.npy"))

def select_answers(pmin, pmax, max_n, seed=42):
    rng = np.random.default_rng(seed)
    cands = [i for i, p in enumerate(q_prompt) if pmin <= int(p) <= pmax]
    rng.shuffle(cands)
    out = []
    for a in cands:
        pidx = int(q_prompt[a])
        if pidx not in problems: continue
        prob = problems[pidx]
        if not prob.isascii(): continue
        y = np.array(q_ids[q_idoff[a] + q_plen[a] : q_idoff[a + 1]])
        if len(y) < 80: continue
        tb = [bytes.fromhex(hex_toks[t]) if t < len(hex_toks) and hex_toks[t] else b"" for t in y[:120]]
        raw_b = b"".join(tb)
        if not raw_b.isascii(): continue
        out.append((int(a), pidx, prob[-240:], raw_b.decode("ascii")))
        if len(out) >= max_n: break
    return out

fit_ans = select_answers(192, 1023, 24, seed=42)
ch_ans = select_answers(128, 191, 24, seed=42)
print(f"Selected {len(fit_ans)} fit and {len(ch_ans)} choice answers", flush=True)

results = {}

# ==============================================================================
# PART 1: KILL-TEST MECHANISM A (SensLaw: diagonal unit rescaling ceiling + sensitivity correlation)
# On SmolLM2-135M -> SmolLM2-135M-Instruct (native full-weight pair!)
# ==============================================================================
print("\n=== PART 1: Kill-test Mechanism A (SensLaw) on SmolLM2-135M -> Instruct ===", flush=True)
tok_s = AutoTokenizer.from_pretrained(os.path.join(ROOT, "fwdscan/smol"))

def encode_seqs(ans_list, tok):
    seqs = []
    for a, pidx, q_short, ans_txt in ans_list:
        pre = q_short + "\n\nAnswer: "
        p_ids = tok(pre, add_special_tokens=False)["input_ids"]
        a_ids = tok(ans_txt, add_special_tokens=False)["input_ids"][:72]
        seqs.append((pidx, q_short, p_ids, a_ids))
    return seqs

fit_s = encode_seqs(fit_ans, tok_s)
ch_s = encode_seqs(ch_ans, tok_s)

# First get smoli top-32 logprobs on fit_s and ch_s (ONE model loaded at a time!)
smoli = AutoModelForCausalLM.from_pretrained(os.path.join(ROOT, "fwdscan/smoli"), dtype=torch.float32).eval()
smoli_w_down = [layer.mlp.down_proj.weight.detach().clone() for layer in smoli.model.layers]
smoli_w_o = [layer.self_attn.o_proj.weight.detach().clone() for layer in smoli.model.layers]

def cache_logps(model, seqs):
    out = []
    with torch.no_grad():
        for pidx, q_short, p_ids, a_ids in seqs:
            ids = torch.tensor([p_ids + a_ids], dtype=torch.long)
            logits = model(ids).logits[0, len(p_ids)-1 : len(p_ids)+len(a_ids)-1]
            lp = F.log_softmax(logits, dim=-1)
            out.append(lp.half())
    return out

smoli_fit_lp = cache_logps(smoli, fit_s)
smoli_ch_lp = cache_logps(smoli, ch_s)

# Also extract smoli coordinate-free internal telemetry for PART 2 (TrajLaw)
def extract_telemetry_stats(model, seqs):
    nL = model.config.num_hidden_layers
    norm = model.model.norm
    head = model.lm_head
    ds = [round(nL * f) for f in (0.3, 0.5, 0.7, 0.9, 1.0)]
    kl_d = [[] for _ in ds[:-1]]
    H_d = [[] for _ in ds]
    vel_d = [[] for _ in range(len(ds)-1)]
    rec_list = []
    with torch.no_grad():
        for pidx, q_short, p_ids, a_ids in seqs:
            ids = torch.tensor([p_ids + a_ids], dtype=torch.long)
            hs = model(ids, output_hidden_states=True).hidden_states
            sl = slice(len(p_ids)-1, len(p_ids)+len(a_ids)-1)
            lpL = F.log_softmax(head(norm(hs[ds[-1]][0, sl])), dim=-1)
            pL = lpL.exp()
            H_d[-1].append(float(-(pL * lpL).sum(-1).mean()))
            for idx_d, d in enumerate(ds[:-1]):
                lpd = F.log_softmax(head(norm(hs[d][0, sl])), dim=-1)
                pd = lpd.exp()
                H_d[idx_d].append(float(-(pd * lpd).sum(-1).mean()))
                kl_d[idx_d].append(float((pL * (lpL - lpd)).sum(-1).mean()))
                h1 = hs[d][0, sl]
                h2 = hs[ds[idx_d+1]][0, sl]
                vel_d[idx_d].append(float(((h2 - h1).norm(dim=-1) / (h1.norm(dim=-1) + 1e-6)).mean()))
            # Recurrence at 70% depth: mean max cosine to tokens >=8 steps earlier
            h7 = F.normalize(hs[ds[2]][0, sl], dim=-1)
            if h7.shape[0] > 16:
                sim = h7 @ h7.T
                T = h7.shape[0]
                m = torch.tril(torch.ones(T, T), diagonal=-8)
                sim = sim.masked_fill(m < 0.5, -2.0)
                rec_list.append(float(sim[8:].max(dim=-1).values.mean()))
    return {
        "H_by_depth": [round(float(np.mean(x)), 4) for x in H_d],
        "KL_to_final_by_depth": [round(float(np.mean(x)), 4) for x in kl_d],
        "vel_by_depth": [round(float(np.mean(x)), 4) for x in vel_d],
        "recurrence_70": round(float(np.mean(rec_list)), 4),
    }

smoli_tele = extract_telemetry_stats(smoli, fit_s[:16])
del smoli
gc.collect()

# Now load smol base!
smol = AutoModelForCausalLM.from_pretrained(os.path.join(ROOT, "fwdscan/smol"), dtype=torch.float32).eval()
smol_tele = extract_telemetry_stats(smol, fit_s[:16])
print("SmolLM2 Base telemetry:", smol_tele, flush=True)
print("SmolLM2 Inst telemetry:", smoli_tele, flush=True)

# Build top-32 target distributions (base + clipped shift) for fit_s and ch_s
def build_targets(model, seqs, inst_lps):
    targets = []
    with torch.no_grad():
        for (pidx, q_short, p_ids, a_ids), lp_i in zip(seqs, inst_lps):
            ids = torch.tensor([p_ids + a_ids], dtype=torch.long)
            lp_b = F.log_softmax(model(ids).logits[0, len(p_ids)-1 : len(p_ids)+len(a_ids)-1], dim=-1)
            topv, topi = torch.topk(lp_b, 32, dim=-1)
            vi = lp_i.float().gather(-1, topi)
            delta = (vi - topv).clamp(-3.0, 3.0)
            h0 = F.log_softmax(topv, dim=-1)
            q_lp = F.log_softmax(h0 + delta, dim=-1)
            q_p = q_lp.exp()
            kl0 = (q_p * (q_lp - h0)).sum(-1)
            targets.append((ids, len(p_ids), len(a_ids), topi, h0, q_lp, q_p, kl0))
    return targets

fit_t = build_targets(smol, fit_s, smoli_fit_lp)
ch_t = build_targets(smol, ch_s, smoli_ch_lp)
del smoli_fit_lp, smoli_ch_lp

# (1A) Check correlation between real per-neuron ||dW|| and coordinate-free counterfactual sensitivity phi(i)
# Measure per-MLP-neuron sensitivity to prompt masking (no_q vs full) and high-entropy forks across 16 fit answers!
nL = smol.config.num_hidden_layers
d_mlp = smol.config.intermediate_size
d_model = smol.config.hidden_size
n_heads = smol.config.num_attention_heads
head_dim = d_model // n_heads

mlp_sens_q = torch.zeros(nL, d_mlp)
mlp_sens_fork = torch.zeros(nL, d_mlp)
mlp_mean_abs = torch.zeros(nL, d_mlp)
mlp_dw_rel = torch.zeros(nL, d_mlp)
for l in range(nL):
    wb = smol.model.layers[l].mlp.down_proj.weight.detach()  # (d_model, d_mlp)
    wi = smoli_w_down[l]
    mlp_dw_rel[l] = (wi - wb).norm(dim=0) / (wb.norm(dim=0) + 1e-6)
del smoli_w_down, smoli_w_o

# Hook MLP down_proj inputs (= gated hidden activations) on 16 fit answers: full vs no_q
acts_buf = {}
hooks = []
for l in range(nL):
    def make_hook(li):
        def fn(mod, inp, out):
            acts_buf[li] = inp[0][0].detach()
        return fn
    hooks.append(smol.model.layers[l].mlp.down_proj.register_forward_hook(make_hook(l)))

with torch.no_grad():
    for pidx, q_short, p_ids, a_ids in fit_s[:16]:
        ids_f = torch.tensor([p_ids + a_ids], dtype=torch.long)
        logits_f = smol(ids_f).logits[0, len(p_ids)-1 : len(p_ids)+len(a_ids)-1]
        lp_f = F.log_softmax(logits_f, dim=-1)
        H = -(lp_f.exp() * lp_f).sum(-1)
        fork_m = (H > H.quantile(0.8)).float()
        nonfork_m = 1.0 - fork_m
        af = {l: acts_buf[l][len(p_ids)-1 : len(p_ids)+len(a_ids)-1].clone() for l in range(nL)}

        p_noq = tok_s("Answer: ", add_special_tokens=False)["input_ids"]
        ids_nq = torch.tensor([p_noq + a_ids], dtype=torch.long)
        _ = smol(ids_nq)
        anq = {l: acts_buf[l][len(p_noq)-1 : len(p_noq)+len(a_ids)-1].clone() for l in range(nL)}

        for l in range(nL):
            mlp_sens_q[l] += (af[l] - anq[l]).abs().mean(dim=0) / 16.0
            mlp_mean_abs[l] += af[l].abs().mean(dim=0) / 16.0
            f_std = (af[l] * fork_m.unsqueeze(-1)).abs().sum(dim=0) / (fork_m.sum() + 1e-6)
            nf_std = (af[l] * nonfork_m.unsqueeze(-1)).abs().sum(dim=0) / (nonfork_m.sum() + 1e-6)
            mlp_sens_fork[l] += (f_std / (nf_std + 1e-4)) / 16.0

for h in hooks: h.remove()
acts_buf.clear()

# Compute correlations (within-layer z-scored, to separate from depth)
def corr(x, y):
    x, y = x.flatten().numpy(), y.flatten().numpy()
    return float(np.corrcoef(x, y)[0, 1])

# Within-layer centered correlation
def within_layer_corr(feat, target):
    cs = []
    for l in range(nL):
        cs.append(float(np.corrcoef(feat[l].numpy(), target[l].numpy())[0, 1]))
    return float(np.mean(cs)), float(np.min(cs)), float(np.max(cs))

q_ratio = mlp_sens_q / (mlp_mean_abs + 1e-4)
c_q_all = corr(q_ratio, mlp_dw_rel)
c_q_wl = within_layer_corr(q_ratio, mlp_dw_rel)
c_fk_all = corr(mlp_sens_fork, mlp_dw_rel)
c_fk_wl = within_layer_corr(mlp_sens_fork, mlp_dw_rel)
print(f"Neuron sensitivity vs true ||dW||/||W||: prompt_sens r={c_q_all:.4f} (within-layer mean={c_q_wl[0]:.4f}), fork_sens r={c_fk_all:.4f} (within-layer mean={c_fk_wl[0]:.4f})", flush=True)

# (1B) ORACLE CEILING of Diagonal Unit Rescaling vs Rank-1 LoRA (same optimizer, same 32 fit / 24 choice answers!)
for p in smol.parameters():
    p.requires_grad_(False)

def eval_kl_smol(targets):
    tot_new = tot_0 = 0.0
    with torch.no_grad():
        for ids, plen, alen, topi, h0, q_lp, q_p, kl0 in targets:
            logits = smol(ids).logits[0, plen-1 : plen+alen-1]
            lp_sub = F.log_softmax(logits.gather(-1, topi), dim=-1)
            kl_new = (q_p * (q_lp - lp_sub)).sum(-1)
            tot_new += float(kl_new.sum())
            tot_0 += float(kl0.sum())
    return 100.0 * (1.0 - tot_new / (tot_0 + 1e-12))

# Attach learnable diagonal gains on EVERY attention head (o_proj input) + EVERY MLP neuron (down_proj input)
g_mlp = nn.Parameter(torch.zeros(nL, d_mlp))
g_head = nn.Parameter(torch.zeros(nL, n_heads))
diag_hooks = []
for l in range(nL):
    def make_m_pre(li):
        def fn(mod, inp):
            return (inp[0] * (1.0 + g_mlp[li].view(1, 1, -1)),)
        return fn
    def make_o_pre(li):
        def fn(mod, inp):
            x = inp[0]
            B, T, D = x.shape
            x = x.view(B, T, n_heads, head_dim) * (1.0 + g_head[li].view(1, 1, n_heads, 1))
            return (x.view(B, T, D),)
        return fn
    diag_hooks.append(smol.model.layers[l].mlp.down_proj.register_forward_pre_hook(make_m_pre(l)))
    diag_hooks.append(smol.model.layers[l].self_attn.o_proj.register_forward_pre_hook(make_o_pre(l)))

opt_d = torch.optim.AdamW([g_mlp, g_head], lr=2e-2, weight_decay=1e-2)
for epoch in range(3):
    for ids, plen, alen, topi, h0, q_lp, q_p, kl0 in fit_t:
        opt_d.zero_grad()
        logits = smol(ids).logits[0, plen-1 : plen+alen-1]
        lp_sub = F.log_softmax(logits.gather(-1, topi), dim=-1)
        loss = (q_p * (q_lp - lp_sub)).sum(-1).mean()
        loss.backward()
        opt_d.step()

diag_fit_kl = eval_kl_smol(fit_t)
diag_ch_kl = eval_kl_smol(ch_t)
# Correlation of oracle diagonal gains g_mlp with prompt_sens and fork_sens!
c_g_q = within_layer_corr(q_ratio, g_mlp.detach().abs())
c_g_fk = within_layer_corr(mlp_sens_fork, g_mlp.detach().abs())
c_g_q_signed = within_layer_corr(q_ratio, g_mlp.detach())
c_g_fk_signed = within_layer_corr(mlp_sens_fork, g_mlp.detach())
for h in diag_hooks: h.remove()
print(f"[ORACLE Diagonal Rescaling (heads + all {nL*d_mlp} MLP neurons)] fit={diag_fit_kl:.2f}%, choice={diag_ch_kl:.2f}%", flush=True)
print(f"  Oracle |g_mlp| corr: prompt_sens={c_g_q[0]:.4f} (signed {c_g_q_signed[0]:.4f}), fork_sens={c_g_fk[0]:.4f} (signed {c_g_fk_signed[0]:.4f})", flush=True)

# Compare against Rank-1 LoRA on down_proj + o_proj (ONLY 2 modules/layer, FEWER params than diagonal MLP!)
lora_params = []
lora_hooks = []
torch.manual_seed(42)
for l in range(nL):
    for mod in [smol.model.layers[l].mlp.down_proj, smol.model.layers[l].self_attn.o_proj]:
        in_f, out_f = mod.in_features, mod.out_features
        A = nn.Parameter(torch.randn(1, in_f) * (1.0 / (in_f ** 0.5)))
        B = nn.Parameter(torch.zeros(out_f, 1))
        lora_params.extend([A, B])
        def make_lhook(a_p, b_p):
            def fn(m, inp, out):
                return out + F.linear(F.linear(inp[0], a_p), b_p)
            return fn
        lora_hooks.append(mod.register_forward_hook(make_lhook(A, B)))

opt_l = torch.optim.AdamW(lora_params, lr=3e-3, weight_decay=1e-2)
for epoch in range(3):
    for ids, plen, alen, topi, h0, q_lp, q_p, kl0 in fit_t:
        opt_l.zero_grad()
        logits = smol(ids).logits[0, plen-1 : plen+alen-1]
        lp_sub = F.log_softmax(logits.gather(-1, topi), dim=-1)
        loss = (q_p * (q_lp - lp_sub)).sum(-1).mean()
        loss.backward()
        opt_l.step()

lora_fit_kl = eval_kl_smol(fit_t)
lora_ch_kl = eval_kl_smol(ch_t)
for h in lora_hooks: h.remove()
print(f"[Rank-1 LoRA (down_proj + o_proj)] fit={lora_fit_kl:.2f}%, choice={lora_ch_kl:.2f}%", flush=True)

results["Part1_SensLaw_KillTest"] = {
    "n_diag_params": int(nL * (d_mlp + n_heads)),
    "n_lora_r1_params": int(sum(p.numel() for p in lora_params)),
    "oracle_diag_fit_kl_closed": round(diag_fit_kl, 2),
    "oracle_diag_choice_kl_closed": round(diag_ch_kl, 2),
    "lora_r1_fit_kl_closed": round(lora_fit_kl, 2),
    "lora_r1_choice_kl_closed": round(lora_ch_kl, 2),
    "corr_prompt_sens_vs_true_dW_rel": {"all": round(c_q_all, 4), "within_layer_mean": round(c_q_wl[0], 4)},
    "corr_fork_sens_vs_true_dW_rel": {"all": round(c_fk_all, 4), "within_layer_mean": round(c_fk_wl[0], 4)},
    "corr_oracle_g_vs_sens": {
        "abs_prompt": round(c_g_q[0], 4), "signed_prompt": round(c_g_q_signed[0], 4),
        "abs_fork": round(c_g_fk[0], 4), "signed_fork": round(c_g_fk_signed[0], 4),
    },
}

del smol, fit_t, ch_t
gc.collect()

# ==============================================================================
# PART 2: KILL-TEST MECHANISM B (TrajLaw: direct internal geometry matching & Goodharting!)
# Target telemetry shift Delta Psi = smoli_tele - smol_tele, applied via Rank-1 LoRA inside Pythia-70m!
# Evaluated against REAL 7B RL shift (qwen_teacher) AND SmolLM2-Instruct shift!
# ==============================================================================
print("\n=== PART 2: Kill-test Mechanism B (TrajLaw Goodharting) inside Pythia-70m ===", flush=True)
tok_p = AutoTokenizer.from_pretrained(os.path.join(ROOT, "fwdscan/pythia"))
pyth = AutoModelForCausalLM.from_pretrained(os.path.join(ROOT, "fwdscan/pythia"), dtype=torch.float32).eval()
for p in pyth.parameters():
    p.requires_grad_(False)

# Target delta in coordinate-free telemetry (depth H, depth KL_to_final, layer velocity, recurrence)
dH_target = [smoli_tele["H_by_depth"][i] - smol_tele["H_by_depth"][i] for i in range(5)]
dKL_target = [smoli_tele["KL_to_final_by_depth"][i] - smol_tele["KL_to_final_by_depth"][i] for i in range(4)]
dRec_target = smoli_tele["recurrence_70"] - smol_tele["recurrence_70"]
print(f"Target telemetry shift (Inst - Base): dH={[round(x,3) for x in dH_target]}, dKL_depth={[round(x,3) for x in dKL_target]}, dRec={dRec_target:.4f}", flush=True)

fit_p = encode_seqs(fit_ans[:20], tok_p)
ch_p = encode_seqs(ch_ans[:24], tok_p)

# Build real 7B RL shift eval targets on ch_p for Pythia-70m
q_off = np.load(os.path.join(QDIR, "off.npy"))
q_top = np.load(os.path.join(QDIR, "top.npy"), mmap_mode="r")
q_host = np.load(os.path.join(QDIR, "host.npy"), mmap_mode="r")
q_tbase = np.load(os.path.join(QDIR, "tbase.npy"), mmap_mode="r")
q_trl = np.load(os.path.join(QDIR, "trl.npy"), mmap_mode="r")

s2id_p = {}
for tid in range(len(tok_p)):
    s = tok_p.decode([tid])
    if s and s.isascii() and s not in s2id_p: s2id_p[s] = tid
qwen_id_to_str = {tid: bytes.fromhex(hx).decode("ascii") for tid, hx in enumerate(hex_toks) if hx and bytes.fromhex(hx).isascii()}

# Prepare Pythia eval items on ch_ans[:24] against real 7B RL shift
pyth_eval_rl = []
for a, pidx, q_short, ans_txt in ch_ans[:24]:
    y = np.array(q_ids[q_idoff[a] + q_plen[a] : q_idoff[a + 1]])
    tb = [bytes.fromhex(hex_toks[t]) if t < len(hex_toks) and hex_toks[t] else b"" for t in y[:120]]
    pre = q_short + "\n\nAnswer: "
    enc = tok_p(pre + ans_txt, add_special_tokens=False, return_offsets_mapping=True)
    mf = {e - len(pre): i for i, (s, e) in enumerate(enc["offset_mapping"]) if e > len(pre)}
    cum = np.concatenate([[0], np.cumsum([len(x) for x in tb])])
    pos_list = []
    for j in range(3, len(tb)):
        ce = int(cum[j])
        if ce not in mf: continue
        qpos = int(q_off[a]) + j
        qt = np.array(q_top[qpos], dtype=np.int64)
        qh = np.array(q_host[qpos], dtype=np.float32)
        qd = np.clip(np.nan_to_num(np.array(q_trl[qpos], dtype=np.float32) - np.array(q_tbase[qpos], dtype=np.float32)), -3.0, 3.0)
        mids, mm = [], []
        for tid in qt:
            st = qwen_id_to_str.get(int(tid))
            mid = s2id_p.get(st) if st is not None else None
            if mid is not None: mids.append(mid); mm.append(1.0)
            else: mids.append(0); mm.append(0.0)
        if sum(mm) < 16: continue
        pos_list.append((mf[ce], torch.tensor(mids, dtype=torch.long), torch.tensor(mm, dtype=torch.float32), torch.tensor(qh), torch.tensor(qd)))
    if pos_list:
        pyth_eval_rl.append((torch.tensor([enc["input_ids"]], dtype=torch.long), pos_list))

# Cache base Pythia logprobs on fit_p (for stay-KL and base telemetry) and on pyth_eval_rl
nLp = pyth.config.num_hidden_layers  # 6
dsp = [round(nLp * f) for f in (0.3, 0.5, 0.7, 0.9, 1.0)]
norm_p = pyth.gpt_neox.final_layer_norm
head_p = pyth.embed_out

def pyth_measure_tele(seqs):
    H_d = [[] for _ in dsp]
    kl_d = [[] for _ in dsp[:-1]]
    rec = []
    with torch.no_grad():
        for pidx, q_short, p_ids, a_ids in seqs:
            ids = torch.tensor([p_ids + a_ids], dtype=torch.long)
            hs = pyth(ids, output_hidden_states=True).hidden_states
            sl = slice(len(p_ids)-1, len(p_ids)+len(a_ids)-1)
            lpL = F.log_softmax(head_p(norm_p(hs[dsp[-1]][0, sl])), dim=-1)
            pL = lpL.exp()
            H_d[-1].append(float(-(pL * lpL).sum(-1).mean()))
            for i, d in enumerate(dsp[:-1]):
                lpd = F.log_softmax(head_p(norm_p(hs[d][0, sl])), dim=-1)
                pd = lpd.exp()
                H_d[i].append(float(-(pd * lpd).sum(-1).mean()))
                kl_d[i].append(float((pL * (lpL - lpd)).sum(-1).mean()))
            h7 = F.normalize(hs[dsp[2]][0, sl], dim=-1)
            if h7.shape[0] > 16:
                sim = h7 @ h7.T
                T = h7.shape[0]
                sim = sim.masked_fill(torch.tril(torch.ones(T, T), diagonal=-8) < 0.5, -2.0)
                rec.append(float(sim[8:].max(dim=-1).values.mean()))
    return [float(np.mean(x)) for x in H_d], [float(np.mean(x)) for x in kl_d], float(np.mean(rec))

base_Hp, base_KLp, base_Recp = pyth_measure_tele(fit_p)
# Base Pythia logps for stay-KL and RL eval
base_fit_lp = []
with torch.no_grad():
    for pidx, q_short, p_ids, a_ids in fit_p:
        ids = torch.tensor([p_ids + a_ids], dtype=torch.long)
        lp = F.log_softmax(pyth(ids).logits[0, len(p_ids)-1 : len(p_ids)+len(a_ids)-1], dim=-1)
        base_fit_lp.append((ids, len(p_ids), len(a_ids), lp))

def eval_pyth_on_real_rl(base_lps_eval=None):
    # Measure KL closed on pyth's own shift added to qwen host: delta_pyth = lp_new - lp_base
    tot_new = tot_0 = 0.0
    out_lps = []
    with torch.no_grad():
        for idx_s, (ids, pos_list) in enumerate(pyth_eval_rl):
            lp_all = F.log_softmax(pyth(ids).logits[0], dim=-1)
            seq_lps = []
            for idx_p, (pos_i, mids, mm, qh, qd) in enumerate(pos_list):
                lp_cur = lp_all[pos_i, mids]
                seq_lps.append(lp_cur)
                if base_lps_eval is not None:
                    delta_p = (lp_cur - base_lps_eval[idx_s][idx_p]) * mm
                    h0 = F.log_softmax(qh.masked_fill(mm < 0.5, -1e9), dim=-1)
                    q_lp = F.log_softmax((h0 + qd * mm).masked_fill(mm < 0.5, -1e9), dim=-1)
                    q_p = q_lp.exp()
                    kl0 = (q_p * (q_lp - h0)).sum()
                    p_lp = F.log_softmax((h0 + delta_p).masked_fill(mm < 0.5, -1e9), dim=-1)
                    kl_new = (q_p * (q_lp - p_lp)).sum()
                    tot_0 += float(kl0)
                    tot_new += float(kl_new)
            out_lps.append(seq_lps)
    if base_lps_eval is None:
        return out_lps
    return 100.0 * (1.0 - tot_new / (tot_0 + 1e-12))

base_eval_lps = eval_pyth_on_real_rl(None)

# Attach Rank-1 LoRA to Pythia MLP dense_4h_to_h + attn dense
p_lora_params, p_lora_hooks = [], []
torch.manual_seed(42)
for l in range(nLp):
    for mod in [pyth.gpt_neox.layers[l].mlp.dense_4h_to_h, pyth.gpt_neox.layers[l].attention.dense]:
        in_f, out_f = mod.in_features, mod.out_features
        A = nn.Parameter(torch.randn(1, in_f) * (1.0 / (in_f ** 0.5)))
        B = nn.Parameter(torch.zeros(out_f, 1))
        p_lora_params.extend([A, B])
        def make_lh(a_p, b_p):
            def fn(m, inp, out): return out + F.linear(F.linear(inp[0], a_p), b_p)
            return fn
        p_lora_hooks.append(mod.register_forward_hook(make_lh(A, B)))

# Train Rank-1 LoRA to match target coordinate-free internal telemetry shift (+ stay-KL 0.5)
tgt_H = [max(0.1, base_Hp[i] + dH_target[i]) for i in range(5)]
tgt_KL = [max(0.05, base_KLp[i] + dKL_target[i]) for i in range(4)]
tgt_Rec = base_Recp + dRec_target

opt_t = torch.optim.AdamW(p_lora_params, lr=3e-3)
traj_losses = []
for epoch in range(3):
    ep_loss = 0.0
    for ids, plen, alen, lp_b in base_fit_lp:
        opt_t.zero_grad()
        hs = pyth(ids, output_hidden_states=True).hidden_states
        sl = slice(plen-1, plen+alen-1)
        lpL = F.log_softmax(head_p(norm_p(hs[dsp[-1]][0, sl])), dim=-1)
        pL = lpL.exp()
        HL = -(pL * lpL).sum(-1).mean()
        loss = (HL - tgt_H[-1])**2
        for i, d in enumerate(dsp[:-1]):
            lpd = F.log_softmax(head_p(norm_p(hs[d][0, sl])), dim=-1)
            pd = lpd.exp()
            Hd = -(pd * lpd).sum(-1).mean()
            kld = (pL * (lpL - lpd)).sum(-1).mean()
            loss = loss + (Hd - tgt_H[i])**2 + 0.5 * (kld - tgt_KL[i])**2
        h7 = F.normalize(hs[dsp[2]][0, sl], dim=-1)
        if h7.shape[0] > 16:
            sim = h7 @ h7.T
            T = h7.shape[0]
            sim = sim.masked_fill(torch.tril(torch.ones(T, T), diagonal=-8) < 0.5, -2.0)
            rec = sim[8:].max(dim=-1).values.mean()
            loss = loss + 2.0 * (rec - tgt_Rec)**2
        # Stay-KL anchor
        stay_kl = (lp_b.exp() * (lp_b - lpL)).sum(-1).mean()
        loss = loss + 0.5 * stay_kl
        loss.backward()
        opt_t.step()
        ep_loss += float(loss.item()) / len(base_fit_lp)
    traj_losses.append(round(ep_loss, 4))

after_Hp, after_KLp, after_Recp = pyth_measure_tele(fit_p)
# Measure stay-KL on choice and KL-closed on real 7B RL shift!
kl_closed_real_rl = eval_pyth_on_real_rl(base_eval_lps)
# Also measure choice KL drift from base Pythia
stay_ch = []
with torch.no_grad():
    for idx_s, (ids, pos_list) in enumerate(pyth_eval_rl):
        lp_all = F.log_softmax(pyth(ids).logits[0], dim=-1)
        for idx_p, (pos_i, mids, mm, qh, qd) in enumerate(pos_list):
            p0 = F.softmax(base_eval_lps[idx_s][idx_p].masked_fill(mm < 0.5, -1e9), dim=-1)
            lp0 = F.log_softmax(base_eval_lps[idx_s][idx_p].masked_fill(mm < 0.5, -1e9), dim=-1)
            lp1 = F.log_softmax(lp_all[pos_i, mids].masked_fill(mm < 0.5, -1e9), dim=-1)
            stay_ch.append(float((p0 * (lp0 - lp1)).sum()))

for h in p_lora_hooks: h.remove()
print(f"[TrajLaw inside Pythia-70m] losses={traj_losses}", flush=True)
print(f"  Telemetry before -> after vs target:", flush=True)
print(f"    H:   {[round(x,3) for x in base_Hp]} -> {[round(x,3) for x in after_Hp]} (tgt {[round(x,3) for x in tgt_H]})", flush=True)
print(f"    KLd: {[round(x,3) for x in base_KLp]} -> {[round(x,3) for x in after_KLp]} (tgt {[round(x,3) for x in tgt_KL]})", flush=True)
print(f"    Rec: {base_Recp:.4f} -> {after_Recp:.4f} (tgt {tgt_Rec:.4f})", flush=True)
print(f"  Choice drift KL(base||changed) = {np.mean(stay_ch):.4f} nats", flush=True)
print(f"  REAL 7B RL KL closed by TrajLaw LoRA = {kl_closed_real_rl:.2f}%", flush=True)

results["Part2_TrajLaw_KillTest"] = {
    "smol_base_tele": smol_tele,
    "smol_inst_tele": smoli_tele,
    "pythia_H_before": [round(x, 4) for x in base_Hp],
    "pythia_H_after": [round(x, 4) for x in after_Hp],
    "pythia_H_target": [round(x, 4) for x in tgt_H],
    "pythia_KLd_before": [round(x, 4) for x in base_KLp],
    "pythia_KLd_after": [round(x, 4) for x in after_KLp],
    "pythia_KLd_target": [round(x, 4) for x in tgt_KL],
    "pythia_Rec_before": round(base_Recp, 4),
    "pythia_Rec_after": round(after_Recp, 4),
    "pythia_Rec_target": round(tgt_Rec, 4),
    "choice_drift_kl": round(float(np.mean(stay_ch)), 4),
    "real_7b_rl_kl_closed": round(kl_closed_real_rl, 2),
}

with open(os.path.join(OUT_DIR, "exp2_kill_sens_traj.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved {os.path.join(OUT_DIR, 'exp2_kill_sens_traj.json')} in {time.time()-T0:.1f}s", flush=True)
