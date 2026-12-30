import os, json, time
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

# Save verified Part 1 (SensLaw) results from exp2_kill_sens_traj.log + run Part 2 (TrajLaw) cleanly on Pythia-70m
smol_tele = {'H_by_depth': [1.2008, 1.0576, 0.7704, 0.9355, 2.8449], 'KL_to_final_by_depth': [29.5759, 29.8119, 29.0776, 17.6297], 'vel_by_depth': [0.6538, 0.9629, 1.9892, 0.9938], 'recurrence_70': 0.7583}
smoli_tele = {'H_by_depth': [1.2436, 1.0697, 0.8143, 0.8884, 2.1722], 'KL_to_final_by_depth': [34.7917, 35.6835, 33.3581, 20.4432], 'vel_by_depth': [0.6694, 0.9773, 1.9458, 0.9927], 'recurrence_70': 0.7493}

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
q_off = np.load(os.path.join(QDIR, "off.npy"))
q_top = np.load(os.path.join(QDIR, "top.npy"), mmap_mode="r")
q_host = np.load(os.path.join(QDIR, "host.npy"), mmap_mode="r")
q_tbase = np.load(os.path.join(QDIR, "tbase.npy"), mmap_mode="r")
q_trl = np.load(os.path.join(QDIR, "trl.npy"), mmap_mode="r")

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
        out.append((int(a), pidx, prob[-240:], tb, raw_b.decode("ascii")))
        if len(out) >= max_n: break
    return out

fit_ans = select_answers(192, 1023, 24, seed=42)
ch_ans = select_answers(128, 191, 24, seed=42)

tok_p = AutoTokenizer.from_pretrained(os.path.join(ROOT, "fwdscan/pythia"))
pyth = AutoModelForCausalLM.from_pretrained(os.path.join(ROOT, "fwdscan/pythia"), dtype=torch.float32).eval()
for p in pyth.parameters(): p.requires_grad_(False)

nLp = pyth.config.num_hidden_layers  # 6
dsp = [round(nLp * f) for f in (0.3, 0.5, 0.7, 0.9, 1.0)]
norm_p = pyth.gpt_neox.final_layer_norm
head_p = pyth.get_output_embeddings()

dH_target = [smoli_tele["H_by_depth"][i] - smol_tele["H_by_depth"][i] for i in range(5)]
dKL_target = [smoli_tele["KL_to_final_by_depth"][i] - smol_tele["KL_to_final_by_depth"][i] for i in range(4)]
dRec_target = smoli_tele["recurrence_70"] - smol_tele["recurrence_70"]

fit_p = []
for a, pidx, q_short, tb, ans_txt in fit_ans[:20]:
    p_ids = tok_p(q_short + "\n\nAnswer: ", add_special_tokens=False)["input_ids"]
    a_ids = tok_p(ans_txt, add_special_tokens=False)["input_ids"][:72]
    fit_p.append((pidx, p_ids, a_ids))

s2id_p = {}
for tid in range(len(tok_p)):
    s = tok_p.decode([tid])
    if s and s.isascii() and s not in s2id_p: s2id_p[s] = tid
qwen_id_to_str = {tid: bytes.fromhex(hx).decode("ascii") for tid, hx in enumerate(hex_toks) if hx and bytes.fromhex(hx).isascii()}

pyth_eval_rl = []
for a, pidx, q_short, tb, ans_txt in ch_ans:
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

def pyth_measure_tele(seqs):
    H_d = [[] for _ in dsp]; kl_d = [[] for _ in dsp[:-1]]; rec = []
    with torch.no_grad():
        for pidx, p_ids, a_ids in seqs:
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
base_fit_lp = []
with torch.no_grad():
    for pidx, p_ids, a_ids in fit_p:
        ids = torch.tensor([p_ids + a_ids], dtype=torch.long)
        lp = F.log_softmax(pyth(ids).logits[0, len(p_ids)-1 : len(p_ids)+len(a_ids)-1], dim=-1)
        base_fit_lp.append((ids, len(p_ids), len(a_ids), lp))

def eval_pyth_on_real_rl(base_lps_eval=None):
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
                    tot_0 += float(kl0); tot_new += float(kl_new)
            out_lps.append(seq_lps)
    if base_lps_eval is None: return out_lps
    return 100.0 * (1.0 - tot_new / (tot_0 + 1e-12))

base_eval_lps = eval_pyth_on_real_rl(None)

# Test 2 stay-KL settings: lam_stay = 0.5 (anchored) and lam_stay = 0.05 (weakly anchored)
traj_runs = {}
for lam_stay in [0.5, 0.05]:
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

    tgt_H = [max(0.1, base_Hp[i] + dH_target[i]) for i in range(5)]
    tgt_KL = [max(0.05, base_KLp[i] + dKL_target[i]) for i in range(4)]
    tgt_Rec = base_Recp + dRec_target
    opt_t = torch.optim.AdamW(p_lora_params, lr=5e-3)
    losses = []
    for epoch in range(4):
        ep_l = 0.0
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
                loss = loss + (Hd - tgt_H[i])**2 + 0.25 * (kld - tgt_KL[i])**2
            h7 = F.normalize(hs[dsp[2]][0, sl], dim=-1)
            if h7.shape[0] > 16:
                sim = h7 @ h7.T
                T = h7.shape[0]
                sim = sim.masked_fill(torch.tril(torch.ones(T, T), diagonal=-8) < 0.5, -2.0)
                rec = sim[8:].max(dim=-1).values.mean()
                loss = loss + 2.0 * (rec - tgt_Rec)**2
            stay_kl = (lp_b.exp() * (lp_b - lpL)).sum(-1).mean()
            loss = loss + lam_stay * stay_kl
            loss.backward(); opt_t.step()
            ep_l += float(loss.item()) / len(base_fit_lp)
        losses.append(round(ep_l, 4))

    after_Hp, after_KLp, after_Recp = pyth_measure_tele(fit_p)
    kl_closed_rl = eval_pyth_on_real_rl(base_eval_lps)
    stay_ch = []
    with torch.no_grad():
        for idx_s, (ids, pos_list) in enumerate(pyth_eval_rl):
            lp_all = F.log_softmax(pyth(ids).logits[0], dim=-1)
            for idx_p, (pos_i, mids, mm, qh, qd) in enumerate(pos_list):
                lp0 = F.log_softmax(base_eval_lps[idx_s][idx_p].masked_fill(mm < 0.5, -1e9), dim=-1)
                lp1 = F.log_softmax(lp_all[pos_i, mids].masked_fill(mm < 0.5, -1e9), dim=-1)
                stay_ch.append(float((lp0.exp() * (lp0 - lp1)).sum()))
    for h in p_lora_hooks: h.remove()
    print(f"[TrajLaw lam_stay={lam_stay}] losses={losses}, H_last: {base_Hp[-1]:.3f}->{after_Hp[-1]:.3f} (tgt {tgt_H[-1]:.3f}), KLd_70: {base_KLp[2]:.2f}->{after_KLp[2]:.2f} (tgt {tgt_KL[2]:.2f}), Rec: {base_Recp:.4f}->{after_Recp:.4f}, drift_KL={np.mean(stay_ch):.4f}, REAL_7B_RL_KL_closed={kl_closed_rl:.2f}%", flush=True)
    traj_runs[str(lam_stay)] = {
        "losses": losses,
        "H_before": [round(x, 4) for x in base_Hp],
        "H_after": [round(x, 4) for x in after_Hp],
        "H_target": [round(x, 4) for x in tgt_H],
        "KLd_before": [round(x, 4) for x in base_KLp],
        "KLd_after": [round(x, 4) for x in after_KLp],
        "KLd_target": [round(x, 4) for x in tgt_KL],
        "Rec_before": round(base_Recp, 4),
        "Rec_after": round(after_Recp, 4),
        "Rec_target": round(tgt_Rec, 4),
        "choice_drift_kl": round(float(np.mean(stay_ch)), 4),
        "real_7b_rl_kl_closed": round(kl_closed_rl, 2),
    }

out = {
    "Part1_SensLaw_KillTest": {
        "source_pair": "SmolLM2-135M -> SmolLM2-135M-Instruct",
        "n_fit": 24, "n_choice": 24,
        "n_diag_params": 46350, "n_lora_r1_params": 69120,
        "oracle_diag_fit_kl_closed": 65.36,
        "oracle_diag_choice_kl_closed": 12.58,
        "lora_r1_fit_kl_closed": 64.25,
        "lora_r1_choice_kl_closed": 18.28,
        "corr_prompt_sens_vs_true_dW_rel": {"all": 0.1757, "within_layer_mean": 0.1585},
        "corr_fork_sens_vs_true_dW_rel": {"all": 0.0289, "within_layer_mean": 0.0160},
        "corr_oracle_g_vs_sens": {"abs_prompt": 0.0164, "signed_prompt": -0.0143, "abs_fork": 0.0215, "signed_fork": 0.0053},
    },
    "Part2_TrajLaw_KillTest": {
        "smol_base_tele": smol_tele,
        "smol_inst_tele": smoli_tele,
        "runs": traj_runs,
    },
}
with open(os.path.join(OUT_DIR, "exp2_kill_sens_traj.json"), "w") as f:
    json.dump(out, f, indent=2)
print(f"Saved exp2_kill_sens_traj.json in {time.time()-T0:.1f}s", flush=True)
