import gc, json, os, re, time, collections
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

t0 = time.time()
torch.set_num_threads(2)

OUT_DIR = os.path.expanduser("~/.cache/rlvr_tmp/dec26_A")
MDIR = os.path.expanduser("~/.cache/rlvr_tmp/fwdscan")
L2DIR = os.path.expanduser("~/.cache/rlvr_tmp/research_lane2/m")
L3DIR = os.path.expanduser("~/.cache/rlvr_tmp/research_lane3")

SRC_BASE = os.path.join(MDIR, "smol")
SRC_INST = os.path.join(MDIR, "smoli")
TARGETS = [
    ("opt", os.path.join(MDIR, "opt")),
    ("gpt2", os.path.join(MDIR, "gpt2")),
    ("pythia", os.path.join(MDIR, "pythia")),
]

# Load FIT [192..1023] and CHOICE [128..191] prefixes ONLY (NEVER 0..127 or >=1152!)
st1_all = json.load(open(os.path.join(L3DIR, "g_student_s42_m2048_n1024.json")))
fit_texts = [o["text"] for o in st1_all if 192 <= int(o["k"]) <= 1023 and len(o["text"]) > 200]
val_texts = [o["text"] for o in st1_all if 128 <= int(o["k"]) <= 191 and len(o["text"]) > 200]

# Strictly DISJOINT background corpora for unpaired word-name alignment (ZERO shared texts!)
src_bg = [t[:600] for t in fit_texts[0:160:2]]
tgt_bg = [t[:600] for t in fit_texts[1:161:2]]

# Fork prefixes (strictly disjoint from bg!)
src_fork_texts = fit_texts[200:265]
tgt_fork_texts = val_texts[:50] + fit_texts[320:335]
print(f"Corpora: src_bg={len(src_bg)}, tgt_bg={len(tgt_bg)}, src_forks={len(src_fork_texts)}, tgt_forks={len(tgt_fork_texts)}", flush=True)

def norm_word(s):
    s = s.strip().lower()
    if len(s) == 0 or len(s) > 16: return None
    return s if re.fullmatch(r"[a-z0-9=+\-*/.,:;()]+", s) else None

def run_batched(model, seqs, pad_id, batch_size=16, need_logits=False, depths=None):
    results = [None] * len(seqs)
    with torch.no_grad():
        for i in range(0, len(seqs), batch_size):
            batch = seqs[i:i+batch_size]
            mlen = max(len(s) for s in batch)
            inp = torch.full((len(batch), mlen), pad_id, dtype=torch.long)
            mask = torch.zeros((len(batch), mlen), dtype=torch.long)
            for bi, s in enumerate(batch):
                inp[bi, :len(s)] = torch.tensor(s, dtype=torch.long)
                mask[bi, :len(s)] = 1
            out = model(inp, attention_mask=mask, output_hidden_states=bool(depths))
            for bi, s in enumerate(batch):
                L = len(s)
                hdict = {d: out.hidden_states[d][bi, :L].numpy() for d in depths} if depths else None
                lg = out.logits[bi, :L] if need_logits else None
                results[i + bi] = (hdict, lg)
    return results

def get_bg_and_bases(model, tok, bg_texts):
    pad_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    n_layers = model.config.num_hidden_layers
    depths = [max(1, int(round(q * n_layers))) for q in (0.50, 0.75, 0.95)]
    d_model = model.config.hidden_size
    bg_seqs = [tok.encode(txt, add_special_tokens=False)[:128] for txt in bg_texts]
    bg_seqs = [s for s in bg_seqs if len(s) >= 16]
    outs = run_batched(model, bg_seqs, pad_id, batch_size=8, need_logits=False, depths=depths)
    word_sum = [collections.defaultdict(lambda: np.zeros(d_model, np.float64)) for _ in range(3)]
    word_cnt = collections.Counter()
    bg_samples = [[] for _ in range(3)]
    for ids, (hdict, _) in zip(bg_seqs, outs):
        pieces = [tok.decode([tid]) for tid in ids]
        for pos, pc in enumerate(pieces):
            w = norm_word(pc)
            if w is not None:
                word_cnt[w] += 1
                for qi, d in enumerate(depths):
                    word_sum[qi][w] += hdict[d][pos]
        idx = np.linspace(0, len(ids) - 1, min(24, len(ids))).astype(int)
        for qi, d in enumerate(depths):
            bg_samples[qi].append(hdict[d][idx])
    bg_mu, bg_U_raw, bg_P_wh = [], [], []
    for qi in range(3):
        X = np.vstack(bg_samples[qi]).astype(np.float64)
        mu = X.mean(0); Xc = X - mu
        rms = np.sqrt(np.mean(Xc ** 2)) + 1e-8
        Xc_s = Xc / rms
        cov = (Xc_s.T @ Xc_s) / max(1, len(Xc_s) - 1)
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 0.0); evecs = evecs[:, order]
        k_dim = min(64, d_model)
        ebar = evals[:k_dim].mean() + 1e-8
        bg_mu.append(mu)
        bg_U_raw.append(evecs[:, :k_dim] / rms)
        bg_P_wh.append((evecs[:, :k_dim] / rms) * ((evals[:k_dim] + 0.1 * ebar) ** (-0.5))[None, :])
    wavg_raw, wavg_wh = {}, {}
    for w, c in word_cnt.items():
        if c >= 3:
            wavg_raw[w] = (c, np.concatenate([((word_sum[qi][w] / c) - bg_mu[qi]) @ bg_U_raw[qi] for qi in range(3)]))
            wavg_wh[w] = (c, np.concatenate([((word_sum[qi][w] / c) - bg_mu[qi]) @ bg_P_wh[qi] for qi in range(3)]))
    return depths, bg_mu, bg_U_raw, bg_P_wh, wavg_raw, wavg_wh

def extract_transitions_batched(model, tok, depths, bg_mu, bg_U_raw, bg_P_wh, pairs_txt):
    pad_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    seqs = []; meta = []
    for idx_p, (pref, c1, c2) in enumerate(pairs_txt):
        p_ids = tok.encode(pref, add_special_tokens=False)[-80:]
        for side, ctxt in ((0, c1), (1, c2)):
            c_ids = tok.encode(ctxt, add_special_tokens=False)[:16]
            if len(p_ids) < 4 or len(c_ids) < 2: continue
            seqs.append(p_ids + c_ids)
            meta.append((idx_p, side, len(p_ids), c_ids))
    outs = run_batched(model, seqs, pad_id, batch_size=16, need_logits=True, depths=depths)
    res = {}
    for (hdict, lg), (idx_p, side, p_len, c_ids) in zip(outs, meta):
        lps, ents = [], []
        for j, cid in enumerate(c_ids):
            pos = p_len + j - 1
            lp = torch.log_softmax(lg[pos], dim=-1); p = lp.exp()
            lps.append(float(lp[cid])); ents.append(float(-(p * lp).sum()))
        fp = p_len - 1; end = p_len + len(c_ids)
        zf_raw = np.concatenate([(hdict[d][fp] - bg_mu[qi]) @ bg_U_raw[qi] for qi, d in enumerate(depths)])
        zp_raw = np.concatenate([(hdict[d][p_len:end].mean(0) - bg_mu[qi]) @ bg_U_raw[qi] for qi, d in enumerate(depths)])
        zf_wh = np.concatenate([(hdict[d][fp] - bg_mu[qi]) @ bg_P_wh[qi] for qi, d in enumerate(depths)])
        zp_wh = np.concatenate([(hdict[d][p_len:end].mean(0) - bg_mu[qi]) @ bg_P_wh[qi] for qi, d in enumerate(depths)])
        res.setdefault(idx_p, {})[side] = (zf_raw, zp_raw - zf_raw, zf_wh, zp_wh - zf_wh, float(np.mean(lps)), float(np.mean(ents)))
    return res

def score_mean_lp_batched(model, tok, pairs_txt):
    pad_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    seqs = []; meta = []
    for idx_p, (pref, c1, c2) in enumerate(pairs_txt):
        p_ids = tok.encode(pref, add_special_tokens=False)[-80:]
        for side, ctxt in ((0, c1), (1, c2)):
            c_ids = tok.encode(ctxt, add_special_tokens=False)[:20]
            if len(p_ids) < 4 or len(c_ids) < 2: continue
            seqs.append(p_ids + c_ids)
            meta.append((idx_p, side, len(p_ids), c_ids))
    outs = run_batched(model, seqs, pad_id, batch_size=16, need_logits=True, depths=None)
    res = {}
    for (_, lg), (idx_p, side, p_len, c_ids) in zip(outs, meta):
        tot = 0.0
        for j, cid in enumerate(c_ids):
            tot += float(torch.log_softmax(lg[p_len + j - 1], dim=-1)[cid])
        res.setdefault(idx_p, {})[side] = tot / len(c_ids)
    return res

def generate_branches(model, tok, texts, seed=42):
    torch.manual_seed(seed)
    pad_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    pairs = []
    for txt in texts:
        cut = max(80, int(len(txt) * 0.45))
        pref = txt[:cut]
        p_ids = tok.encode(pref, add_special_tokens=False)[-72:]
        if len(p_ids) < 12: continue
        inp = torch.tensor([p_ids, p_ids], dtype=torch.long)
        with torch.no_grad():
            g = model.generate(inp, attention_mask=torch.ones_like(inp), max_new_tokens=10, do_sample=True, temperature=0.9, top_p=0.95, pad_token_id=pad_id)
        c1 = tok.decode(g[0, len(p_ids):], skip_special_tokens=True)
        c2 = tok.decode(g[1, len(p_ids):], skip_special_tokens=True)
        if c1.strip() != c2.strip() and len(c1.strip()) >= 4 and len(c2.strip()) >= 4:
            pairs.append((pref, c1, c2))
    return pairs

def fit_unpaired_maps(src_w, tgt_w, lam=20.0, shuffle=False):
    shared = sorted(set(src_w.keys()) & set(tgt_w.keys()))
    Xs = np.stack([src_w[w][1] for w in shared])
    Xt = np.stack([tgt_w[w][1] for w in shared])
    ws = np.array([min(5.0, np.sqrt(src_w[w][0] * tgt_w[w][0] / (src_w[w][0] + tgt_w[w][0]))) for w in shared])
    if shuffle:
        Xs = Xs[np.random.default_rng(123).permutation(len(shared))]
    Xw = Xt * ws[:, None]; Yw = Xs * ws[:, None]
    Q = np.zeros((192, 192))
    for qi in range(3):
        sl = slice(qi * 64, (qi + 1) * 64)
        U, _, Vt = np.linalg.svd(Xw[:, sl].T @ Yw[:, sl], full_matrices=False)
        Q[sl, sl] = U @ Vt
    R = np.linalg.solve(Xw.T @ Xw + lam * np.eye(192), Xw.T @ Yw)
    return Q, R, len(shared)

# Step 1: Source Base SmolLM2-135M
print("=== Step 1: Source Base SmolLM2-135M ===", flush=True)
tok_s = AutoTokenizer.from_pretrained(SRC_BASE, local_files_only=True)
mod_sb = AutoModelForCausalLM.from_pretrained(SRC_BASE, local_files_only=True, dtype=torch.float32)
mod_sb.eval()
depths_s, mu_s, U_s, P_s, wavg_raw_s, wavg_wh_s = get_bg_and_bases(mod_sb, tok_s, src_bg)
src_pairs_txt = generate_branches(mod_sb, tok_s, src_fork_texts, seed=42)
src_trans = extract_transitions_batched(mod_sb, tok_s, depths_s, mu_s, U_s, P_s, src_pairs_txt)
src_lp_b = score_mean_lp_batched(mod_sb, tok_s, src_pairs_txt)

# Unigram base log-probs on src_bg (for Rival 3)
bg_seqs_s = [tok_s.encode(txt, add_special_tokens=False)[:128] for txt in src_bg]
bg_seqs_s = [s for s in bg_seqs_s if len(s) >= 16]
bg_lg_b = run_batched(mod_sb, bg_seqs_s, tok_s.eos_token_id or 0, batch_size=8, need_logits=True, depths=None)
uni_b = collections.defaultdict(list)
for ids, (_, lg) in zip(bg_seqs_s, bg_lg_b):
    lps = torch.log_softmax(lg[:-1], dim=-1)
    for pos in range(len(ids) - 1):
        w = norm_word(tok_s.decode([ids[pos + 1]]))
        if w: uni_b[w].append(float(lps[pos, ids[pos + 1]]))
del mod_sb, bg_lg_b; gc.collect()

# Step 2: Source Instruct SmolLM2-135M-Instruct
print("=== Step 2: Source Instruct SmolLM2-135M-Instruct ===", flush=True)
mod_si = AutoModelForCausalLM.from_pretrained(SRC_INST, local_files_only=True, dtype=torch.float32)
mod_si.eval()
src_lp_i = score_mean_lp_batched(mod_si, tok_s, src_pairs_txt)
bg_lg_i = run_batched(mod_si, bg_seqs_s, tok_s.eos_token_id or 0, batch_size=8, need_logits=True, depths=None)
uni_i = collections.defaultdict(list)
for ids, (_, lg) in zip(bg_seqs_s, bg_lg_i):
    lps = torch.log_softmax(lg[:-1], dim=-1)
    for pos in range(len(ids) - 1):
        w = norm_word(tok_s.decode([ids[pos + 1]]))
        if w: uni_i[w].append(float(lps[pos, ids[pos + 1]]))
word_shift_table = {}
for w in uni_b:
    if len(uni_b[w]) >= 3 and len(uni_i[w]) == len(uni_b[w]):
        word_shift_table[w] = float(np.clip(np.array(uni_i[w]) - np.array(uni_b[w]), -3.0, 3.0).mean())
del mod_si, bg_lg_i; gc.collect()

# Fit source ForkProto (both DoM on raw PCA for Procrustes, AND Ridge on whitened!)
dz_raw_p, dz_raw_n, dz_wh_p, dz_wh_n = [], [], [], []
for idx_p in range(len(src_pairs_txt)):
    if idx_p not in src_trans or 0 not in src_trans[idx_p] or 1 not in src_trans[idx_p]: continue
    if idx_p not in src_lp_b or idx_p not in src_lp_i: continue
    if 0 not in src_lp_b[idx_p] or 1 not in src_lp_b[idx_p] or 0 not in src_lp_i[idx_p] or 1 not in src_lp_i[idx_p]: continue
    sh0 = src_lp_i[idx_p][0] - src_lp_b[idx_p][0]
    sh1 = src_lp_i[idx_p][1] - src_lp_b[idx_p][1]
    if abs(sh0 - sh1) < 0.10: continue
    t0_, t1_ = src_trans[idx_p][0], src_trans[idx_p][1]
    if sh0 > sh1:
        dz_raw_p.append(t0_[1]); dz_raw_n.append(t1_[1]); dz_wh_p.append(t0_[3]); dz_wh_n.append(t1_[3])
    else:
        dz_raw_p.append(t1_[1]); dz_raw_n.append(t0_[1]); dz_wh_p.append(t1_[3]); dz_wh_n.append(t0_[3])
dz_raw_p, dz_raw_n = np.stack(dz_raw_p), np.stack(dz_raw_n)
dz_wh_p, dz_wh_n = np.stack(dz_wh_p), np.stack(dz_wh_n)
w_dom_dz = (dz_raw_p - dz_raw_n).mean(0); w_dom_dz /= (np.linalg.norm(w_dom_dz) + 1e-12)
D_wh = dz_wh_p - dz_wh_n
w_rdg_dz = np.linalg.solve(D_wh.T @ D_wh + 50.0 * np.eye(192), D_wh.sum(0))
print(f"Source labeled fork pairs: n={len(dz_raw_p)}, Rival3 unigram words={len(word_shift_table)}", flush=True)

# Step 3: Targets generate OWN fork branches & align unpaired
tgt_data = {}
for mkey, path in TARGETS:
    tm = time.time()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    mod = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.float32)
    mod.eval()
    depths_t, mu_t, U_t, P_t, wavg_raw_t, wavg_wh_t = get_bg_and_bases(mod, tok, tgt_bg)
    Q_unp, _, n_sh = fit_unpaired_maps(wavg_raw_s, wavg_raw_t, lam=20.0, shuffle=False)
    Q_shuf, _, _ = fit_unpaired_maps(wavg_raw_s, wavg_raw_t, lam=20.0, shuffle=True)
    _, R_unp_wh, _ = fit_unpaired_maps(wavg_wh_s, wavg_wh_t, lam=20.0, shuffle=False)
    pairs_txt = generate_branches(mod, tok, tgt_fork_texts, seed=100)
    trans = extract_transitions_batched(mod, tok, depths_t, mu_t, U_t, P_t, pairs_txt)
    tgt_data[mkey] = dict(pairs_txt=pairs_txt, trans=trans, Q_unp=Q_unp, Q_shuf=Q_shuf, R_unp_wh=R_unp_wh, n_sh=n_sh)
    print(f"  [target {mkey:6s}] {len(pairs_txt)} own branch pairs, {n_sh} shared words, {time.time()-tm:.1f}s", flush=True)
    del mod, tok; gc.collect()

# Step 4: Score all target-generated branches with true source shift (Base & Instruct)
print("=== Step 4: Scoring unseen hosts' own branches with true SmolLM2 shift ===", flush=True)
mod_sb = AutoModelForCausalLM.from_pretrained(SRC_BASE, local_files_only=True, dtype=torch.float32); mod_sb.eval()
for mkey in tgt_data:
    tgt_data[mkey]["lp_b"] = score_mean_lp_batched(mod_sb, tok_s, tgt_data[mkey]["pairs_txt"])
del mod_sb; gc.collect()
mod_si = AutoModelForCausalLM.from_pretrained(SRC_INST, local_files_only=True, dtype=torch.float32); mod_si.eval()
for mkey in tgt_data:
    tgt_data[mkey]["lp_i"] = score_mean_lp_batched(mod_si, tok_s, tgt_data[mkey]["pairs_txt"])
del mod_si; gc.collect()

def score_unigram(txt):
    ws = re.findall(r"[a-z0-9=+\-*/.,:;()]+", txt.lower())
    vals = [word_shift_table[w] for w in ws if w in word_shift_table]
    return float(np.mean(vals)) if vals else 0.0

print("\n================ EXP 2 RESULTS: UNSEEN HOSTS' OWN FORK BRANCHES ================", flush=True)
summary = {}
for mkey, _ in TARGETS:
    td = tgt_data[mkey]
    Q, Qs, Rw = td["Q_unp"], td["Q_shuf"], td["R_unp_wh"]
    valid = []
    for idx_p, (pref, c1, c2) in enumerate(td["pairs_txt"]):
        if idx_p not in td["trans"] or 0 not in td["trans"][idx_p] or 1 not in td["trans"][idx_p]: continue
        if idx_p not in td["lp_b"] or idx_p not in td["lp_i"]: continue
        if 0 not in td["lp_b"][idx_p] or 1 not in td["lp_b"][idx_p] or 0 not in td["lp_i"][idx_p] or 1 not in td["lp_i"][idx_p]: continue
        sh0 = td["lp_i"][idx_p][0] - td["lp_b"][idx_p][0]
        sh1 = td["lp_i"][idx_p][1] - td["lp_b"][idx_p][1]
        if abs(sh0 - sh1) < 0.15: continue
        valid.append((idx_p, c1, c2, td["trans"][idx_p][0], td["trans"][idx_p][1], sh0 > sh1))
    if not valid: continue
    y = np.array([v[5] for v in valid], bool)
    s_conf, s_ent, s_uni, s_proc, s_shuf, s_rdg = [], [], [], [], [], []
    dz0_all, dz1_all = [], []
    for _, c1, c2, t0_, t1_, _ in valid:
        s_conf.append(t0_[4] > t1_[4])
        s_ent.append(t0_[5] < t1_[5])
        s_uni.append(score_unigram(c1) > score_unigram(c2))
        s_proc.append(((t0_[1] @ Q) @ w_dom_dz) > ((t1_[1] @ Q) @ w_dom_dz))
        s_shuf.append(((t0_[1] @ Qs) @ w_dom_dz) > ((t1_[1] @ Qs) @ w_dom_dz))
        s_rdg.append(((t0_[3] @ Rw) @ w_rdg_dz) > ((t1_[3] @ Rw) @ w_rdg_dz))
        dz0_all.append(t0_[1]); dz1_all.append(t1_[1])
    dz0_all, dz1_all = np.stack(dz0_all), np.stack(dz1_all)
    # 2-fold CV native DoM ceiling
    mid = len(valid) // 2
    D_t = np.where(y[:, None], dz0_all - dz1_all, dz1_all - dz0_all)
    wt1 = D_t[:mid].mean(0); wt2 = D_t[mid:].mean(0)
    own_ceil = 0.5 * (np.mean(((dz0_all[mid:] - dz1_all[mid:]) @ wt1 > 0) == y[mid:]) +
                      np.mean(((dz0_all[:mid] - dz1_all[:mid]) @ wt2 > 0) == y[:mid]))
    res = dict(
        n_pairs=len(valid), n_shared_words=td["n_sh"],
        free_conf=round(float(np.mean(np.array(s_conf) == y)), 4),
        free_ent=round(float(np.mean(np.array(s_ent) == y)), 4),
        rival3_unigram=round(float(np.mean(np.array(s_uni) == y)), 4),
        forkproto_proc_dom=round(float(np.mean(np.array(s_proc) == y)), 4),
        forkproto_ridge_wh=round(float(np.mean(np.array(s_rdg) == y)), 4),
        shuffled_align=round(float(np.mean(np.array(s_shuf) == y)), 4),
        own_target_ceil=round(float(own_ceil), 4),
    )
    summary[mkey] = res
    print(f"  [{mkey:6s}] n={res['n_pairs']:2d} (w={res['n_shared_words']:4d}) | free_conf={res['free_conf']*100:5.1f}% | rival3_unigram={res['rival3_unigram']*100:5.1f}% | ForkProto_Proc={res['forkproto_proc_dom']*100:5.1f}% | ForkProto_Rdg={res['forkproto_ridge_wh']*100:5.1f}% | shuf={res['shuffled_align']*100:5.1f}% | own_ceil={res['own_target_ceil']*100:5.1f}%", flush=True)

json.dump(summary, open(os.path.join(OUT_DIR, "exp2_fork_proto.json"), "w"), indent=2)
print(f"\nDone in {time.time() - t0:.1f}s", flush=True)
