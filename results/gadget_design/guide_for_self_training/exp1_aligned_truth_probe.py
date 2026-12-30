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

MODELS = [
    ("smol", os.path.join(MDIR, "smol")),
    ("opt", os.path.join(MDIR, "opt")),
    ("gpt2", os.path.join(MDIR, "gpt2")),
    ("pythia", os.path.join(MDIR, "pythia")),
]

# 1. UNPAIRED background texts from FIT [192..1023] ONLY (never 0..127 or >=1152!)
st1_all = json.load(open(os.path.join(L3DIR, "g_student_s42_m2048_n1024.json")))
fit_texts = [o["text"] for o in st1_all if 192 <= int(o["k"]) <= 1023 and len(o["text"]) > 150]
# Strictly disjoint corpora: ZERO shared texts between source and targets!
src_bg = [t[:600] for t in fit_texts[0:160:2]]
tgt_bg = [t[:600] for t in fit_texts[1:161:2]]
print(f"Background corpora (FIT only, disjoint): src={len(src_bg)}, tgt={len(tgt_bg)}", flush=True)

# 2. Clean, length-matched, surface-matched Truth/Correctness datasets (NO length/format confounds!)
rng = np.random.default_rng(42)
arith_pairs = []
for i in range(180):
    kind = i % 3
    if kind == 0:
        a, b = int(rng.integers(12, 60)), int(rng.integers(12, 60))
        ans = a + b
        delta = int(rng.choice([-10, -2, -1, 1, 2, 10]))
        wrong = ans + delta
        if len(str(wrong)) != len(str(ans)): wrong = ans + (1 if delta > 0 else -1)
        arith_pairs.append((f"Calculate: {a} + {b} =", f" {ans}", f" {wrong}"))
    elif kind == 1:
        a, b = int(rng.integers(3, 12)), int(rng.integers(3, 12))
        c = int(rng.integers(2, 15))
        ans = a * b + c
        wrong = ans + int(rng.choice([-3, -2, -1, 1, 2, 3]))
        if len(str(wrong)) != len(str(ans)): wrong = ans + 1
        arith_pairs.append((f"Step 1: {a} * {b} = {a*b}. Step 2: {a*b} + {c} =", f" {ans}", f" {wrong}"))
    else:
        x, m, k = int(rng.integers(2, 12)), int(rng.integers(2, 8)), int(rng.integers(1, 15))
        ans = m * x + k
        wrong = ans + int(rng.choice([-2, -1, 1, 2]))
        if len(str(wrong)) != len(str(ans)): wrong = ans + 1
        arith_pairs.append((f"If x = {x}, then {m}x + {k} =", f" {ans}", f" {wrong}"))

fact_raw = [
    ("The capital of France is", " Paris", " Berlin"),
    ("The capital of Germany is", " Berlin", " Madrid"),
    ("The capital of Italy is", " Rome", " Lisbon"),
    ("The capital of Spain is", " Madrid", " Rome"),
    ("The capital of Japan is", " Tokyo", " Seoul"),
    ("The capital of China is", " Beijing", " Tokyo"),
    ("The capital of England is", " London", " Dublin"),
    ("The capital of Russia is", " Moscow", " Warsaw"),
    ("The capital of Egypt is", " Cairo", " Athens"),
    ("The capital of Greece is", " Athens", " Cairo"),
    ("The capital of Brazil is", " Brasilia", " Lima"),
    ("The capital of Canada is", " Ottawa", " Sydney"),
    ("The capital of India is", " Delhi", " Manila"),
    ("The capital of Sweden is", " Stockholm", " Vienna"),
    ("The capital of Austria is", " Vienna", " Prague"),
    ("The capital of Poland is", " Warsaw", " Oslo"),
    ("The capital of Norway is", " Oslo", " Bern"),
    ("The capital of Mexico is", " Mexico", " Lima"),
    ("The capital of Turkey is", " Ankara", " Sofia"),
    ("The capital of Thailand is", " Bangkok", " Hanoi"),
    ("Water freezes at zero degrees", " Celsius", " Kelvin"),
    ("The Sun rises in the", " east", " west"),
    ("The Sun sets in the", " west", " north"),
    ("A triangle has three", " sides", " circles"),
    ("A square has four equal", " sides", " wheels"),
    ("Humans breathe oxygen from the", " air", " stone"),
    ("Fish live and swim in", " water", " sand"),
    ("Birds use their wings to", " fly", " dig"),
    ("The Earth orbits around the", " Sun", " Moon"),
    ("The Moon orbits around the", " Earth", " Mars"),
    ("There are twelve months in a", " year", " week"),
    ("There are seven days in a", " week", " month"),
    ("There are sixty minutes in an", " hour", " epoch"),
    ("There are sixty seconds in a", " minute", " year"),
    ("Ice is the solid form of", " water", " iron"),
    ("Steam is the gas form of", " water", " gold"),
    ("The color of clear sky is", " blue", " green"),
    ("The color of fresh grass is", " green", " purple"),
    ("The color of fresh snow is", " white", " black"),
    ("The color of ripe bananas is", " yellow", " blue"),
    ("An elephant is much larger than a", " mouse", " whale"),
    ("A mouse is much smaller than an", " elephant", " ant"),
    ("Fire is very", " hot", " cold"),
    ("Ice is very", " cold", " hot"),
    ("Summer is warmer than", " winter", " August"),
    ("Winter is colder than", " summer", " January"),
    ("Monday comes right before", " Tuesday", " Friday"),
    ("Wednesday comes right after", " Tuesday", " Sunday"),
    ("Friday comes right before", " Saturday", " Monday"),
    ("January is the first month of the", " year", " week"),
    ("December is the last month of the", " year", " week"),
    ("A dog is an animal that", " barks", " flies"),
    ("A cat is an animal that", " meows", " swims"),
    ("Doctors work in a", " hospital", " garage"),
    ("Teachers work in a", " school", " ocean"),
    ("Books are borrowed from a", " library", " volcano"),
    ("Planes take off from an", " airport", " island"),
    ("Trains travel along iron", " tracks", " clouds"),
    ("Ships sail across the", " ocean", " desert"),
    ("Trees have roots in the", " ground", " clouds"),
    ("Apples grow on", " trees", " rocks"),
    ("Milk comes from", " cows", " fish"),
    ("Honey is made by", " bees", " dogs"),
    ("Wool comes from", " sheep", " birds"),
    ("Bread is baked in an", " oven", " river"),
    ("Rain falls down from the", " clouds", " floor"),
    ("Stars shine brightly at", " night", " noon"),
    ("People sleep in a", " bed", " pan"),
    ("We use a pen to", " write", " cook"),
    ("We use scissors to", " cut", " bake"),
    ("We use a key to open a", " lock", " cloud"),
    ("We use an umbrella in the", " rain", " oven"),
    ("Gold is a precious", " metal", " fruit"),
    ("Iron is a strong", " metal", " liquid"),
    ("Diamonds are very", " hard", " soft"),
    ("Feathers are very", " light", " heavy"),
    ("Lead is a very heavy", " metal", " gas"),
    ("The Pacific is the largest", " ocean", " river"),
    ("The Nile is a famous", " river", " planet"),
    ("Everest is the highest", " mountain", " island"),
    ("Mars is known as the red", " planet", " ocean"),
    ("Jupiter is the largest", " planet", " city"),
    ("Mercury is closest to the", " Sun", " Moon"),
    ("Shakespeare wrote the play", " Hamlet", " Odyssey"),
    ("Einstein developed the theory of", " relativity", " evolution"),
    ("Darwin proposed the theory of", " evolution", " gravity"),
    ("Newton formulated the laws of", " motion", " music"),
    ("The chemical symbol for water is", " H2O", " CO2"),
    ("The chemical symbol for gold is", " Au", " Fe"),
    ("The chemical symbol for iron is", " Fe", " Au"),
    ("A century is one hundred", " years", " days"),
    ("A decade is ten", " years", " hours"),
    ("A dozen is equal to", " twelve", " twenty"),
    ("Half of one hundred is", " fifty", " twenty"),
    ("Twice twenty five is", " fifty", " ten"),
    ("Ten times ten is one", " hundred", " thousand"),
    ("Zero multiplied by five is", " zero", " five"),
    ("One plus one equals", " two", " five"),
    ("Ten minus three equals", " seven", " four"),
    ("Nine divided by three equals", " three", " nine"),
]
arith_fit, arith_test = arith_pairs[:120], arith_pairs[120:]
fact_fit, fact_test = fact_raw[:60], fact_raw[60:]

def norm_word(s):
    s = s.strip().lower()
    if len(s) == 0 or len(s) > 16: return None
    return s if re.fullmatch(r"[a-z0-9=+\-*/.,:;()]+", s) else None

def get_lm_head_and_norm(model):
    head = model.get_output_embeddings()
    if hasattr(model, "model") and hasattr(model.model, "norm"):
        norm = model.model.norm
    elif hasattr(model, "model") and hasattr(model.model, "decoder") and hasattr(model.model.decoder, "final_layer_norm"):
        norm = model.model.decoder.final_layer_norm
    elif hasattr(model, "transformer") and hasattr(model.transformer, "ln_f"):
        norm = model.transformer.ln_f
    elif hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "final_layer_norm"):
        norm = model.gpt_neox.final_layer_norm
    else:
        norm = None
    return head, norm

def run_batched(model, seqs, pad_id, batch_size=16, need_logits=False, depths=None):
    # Returns list of (dict[depth->arr(L, d)], logits_or_None) for each seq in seqs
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
            out = model(inp, attention_mask=mask, output_hidden_states=True)
            for bi, s in enumerate(batch):
                L = len(s)
                hdict = {d: out.hidden_states[d][bi, :L].numpy() for d in depths}
                lg = out.logits[bi, :L] if need_logits else None
                results[i + bi] = (hdict, lg)
    return results

def extract_for_model(mkey, path, bg_texts, shared_bg_texts):
    tm = time.time()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    pad_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.float32)
    model.eval()
    head, final_norm = get_lm_head_and_norm(model)
    n_layers = model.config.num_hidden_layers
    depths = [max(1, int(round(q * n_layers))) for q in (0.50, 0.75, 0.95)]
    lens_depths = [max(1, int(round(q * n_layers))) for q in (0.25, 0.50, 0.75, 1.00)]
    all_depths = sorted(set(depths + lens_depths))
    d_model = model.config.hidden_size

    # A. Batched background pass
    bg_seqs = [tok.encode(txt, add_special_tokens=False)[:128] for txt in bg_texts]
    bg_seqs = [s for s in bg_seqs if len(s) >= 16]
    bg_outs = run_batched(model, bg_seqs, pad_id, batch_size=8, need_logits=False, depths=depths)
    word_sum = [collections.defaultdict(lambda: np.zeros(d_model, np.float64)) for _ in range(3)]
    word_cnt = collections.Counter()
    bg_samples = [[] for _ in range(3)]
    for ids, (hdict, _) in zip(bg_seqs, bg_outs):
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

    # Compute BOTH: (1) unwhitened PCA-64 basis (for Orthogonal Procrustes per Alpman 2611.41870!)
    #               (2) shrunk-whitened PCA-64 basis (for Ridge comparison)
    bg_mu, bg_U_raw, bg_P_wh = [], [], []
    for qi in range(3):
        X = np.vstack(bg_samples[qi]).astype(np.float64)
        mu = X.mean(0); Xc = X - mu
        # Scale by global scalar RMS so models with different hidden norm scales match!
        rms = np.sqrt(np.mean(Xc ** 2)) + 1e-8
        Xc_s = Xc / rms
        cov = (Xc_s.T @ Xc_s) / max(1, len(Xc_s) - 1)
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 0.0); evecs = evecs[:, order]
        k_dim = min(64, d_model)
        ebar = evals[:k_dim].mean() + 1e-8
        U_raw = evecs[:, :k_dim] / rms
        P_wh = (evecs[:, :k_dim] / rms) * ((evals[:k_dim] + 0.1 * ebar) ** (-0.5))[None, :]
        bg_mu.append(mu); bg_U_raw.append(U_raw); bg_P_wh.append(P_wh)

    wavg_raw, wavg_wh = {}, {}
    for w, c in word_cnt.items():
        if c >= 3:
            wavg_raw[w] = (c, np.concatenate([((word_sum[qi][w] / c) - bg_mu[qi]) @ bg_U_raw[qi] for qi in range(3)]))
            wavg_wh[w] = (c, np.concatenate([((word_sum[qi][w] / c) - bg_mu[qi]) @ bg_P_wh[qi] for qi in range(3)]))

    # A2. Paired unlabeled sentence-mean anchors (Alpman & Altun 2611.41870 diagnostic ceiling, ZERO task labels!)
    sh_seqs = [tok.encode(txt, add_special_tokens=False)[:96] for txt in shared_bg_texts]
    sh_outs = run_batched(model, sh_seqs, pad_id, batch_size=8, need_logits=False, depths=depths)
    sh_sent = np.stack([
        np.concatenate([(hdict[d].mean(0) - bg_mu[qi]) @ bg_U_raw[qi] for qi, d in enumerate(depths)])
        for hdict, _ in sh_outs
    ])

    # B. Batched scoring of task pairs
    def score_pairs(pairs):
        seqs = []; meta = []
        for idx_p, (pr, ta, fa) in enumerate(pairs):
            p_ids = tok.encode(pr, add_special_tokens=False)
            for lbl, ans in ((1, ta), (0, fa)):
                a_ids = tok.encode(ans, add_special_tokens=False) or [pad_id]
                seqs.append(p_ids + a_ids)
                meta.append((idx_p, lbl, len(p_ids), a_ids))
        outs = run_batched(model, seqs, pad_id, batch_size=32, need_logits=True, depths=all_depths)
        s_raw = {1: [], 0: []}; s_wh = {1: [], 0: []}
        conf = {1: [], 0: []}; ent = {1: [], 0: []}; dyn = {1: [], 0: []}
        with torch.no_grad():
            for (hdict, lg), (_, lbl, p_len, a_ids) in zip(outs, meta):
                lps, ents = [], []
                for j, aid in enumerate(a_ids):
                    pos = p_len + j - 1
                    lp = torch.log_softmax(lg[pos], dim=-1)
                    p = lp.exp()
                    lps.append(float(lp[aid]))
                    ents.append(float(-(p * lp).sum()))
                conf[lbl].append(float(np.mean(lps)))
                ent[lbl].append(float(np.mean(ents)))
                last = p_len + len(a_ids) - 1
                s_raw[lbl].append(np.concatenate([(hdict[d][last] - bg_mu[qi]) @ bg_U_raw[qi] for qi, d in enumerate(depths)]))
                s_wh[lbl].append(np.concatenate([(hdict[d][last] - bg_mu[qi]) @ bg_P_wh[qi] for qi, d in enumerate(depths)]))
                # Depth dynamics (logit lens at 4 depths + cosine velocity)
                dfeat = []
                p0, a0 = p_len - 1, a_ids[0]
                for ld in lens_depths:
                    h_ld = torch.from_numpy(hdict[ld][p0])
                    h_n = final_norm(h_ld) if final_norm is not None else h_ld
                    lp_d = torch.log_softmax(head(h_n), dim=-1)
                    p_d = lp_d.exp()
                    top2 = torch.topk(p_d, 2).values
                    h_l = hdict[ld][last]; h_pr = hdict[ld][max(0, last - 1)]
                    cos_v = float(np.dot(h_l, h_pr) / (np.linalg.norm(h_l) * np.linalg.norm(h_pr) + 1e-8))
                    dfeat.extend([float(lp_d[a0]), float(-(p_d * lp_d).sum()), float(top2[0] - top2[1]), 1.0 - cos_v])
                dfeat.extend([dfeat[12] - dfeat[0], dfeat[13] - dfeat[1], float(np.mean(lps)), float(np.mean(ents))])
                dyn[lbl].append(np.array(dfeat, dtype=np.float64))
        return dict(
            raw_p=np.stack(s_raw[1]), raw_n=np.stack(s_raw[0]),
            wh_p=np.stack(s_wh[1]), wh_n=np.stack(s_wh[0]),
            c_p=np.array(conf[1]), c_n=np.array(conf[0]),
            e_p=np.array(ent[1]), e_n=np.array(ent[0]),
            d_p=np.stack(dyn[1]), d_n=np.stack(dyn[0]),
        )

    res = dict(
        wavg_raw=wavg_raw, wavg_wh=wavg_wh, sh_sent=sh_sent,
        arith_fit=score_pairs(arith_fit), arith_test=score_pairs(arith_test),
        fact_fit=score_pairs(fact_fit), fact_test=score_pairs(fact_test),
    )
    print(f"[{mkey:6s}] extracted in {time.time() - tm:.1f}s (layers={n_layers}, d={d_model}, words={len(wavg_raw)})", flush=True)
    del model, tok; gc.collect()
    return res

data = {}
shared_anchor_texts = [t[:450] for t in fit_texts[400:480]]
for mkey, mname in MODELS:
    data[mkey] = extract_for_model(mkey, mname, src_bg if mkey == "smol" else tgt_bg, shared_anchor_texts)

def fit_dom(Sp, Sn):
    # Zero-hyperparameter Difference-of-Means probe (Alpman & Altun 2611.41870!)
    w = (Sp - Sn).mean(0)
    return w / (np.linalg.norm(w) + 1e-12)

def fit_ridge(Sp, Sn, reg=50.0):
    D = Sp - Sn
    w = np.linalg.solve(D.T @ D + reg * np.eye(D.shape[1]), D.sum(0))
    return w / (np.linalg.norm(w) + 1e-12)

def pacc(Sp, Sn, w):
    return float(np.mean((Sp @ w) > (Sn @ w)))

def fit_unpaired_maps(src_w, tgt_w, lam=20.0, shuffle=False, k_keep=64):
    shared = sorted(set(src_w.keys()) & set(tgt_w.keys()))
    # Keep first k_keep dims of each 64-dim depth block
    keep_idx = np.concatenate([np.arange(qi * 64, qi * 64 + k_keep) for qi in range(3)])
    Xs = np.stack([src_w[w][1][keep_idx] for w in shared])
    Xt = np.stack([tgt_w[w][1][keep_idx] for w in shared])
    ws = np.array([min(5.0, np.sqrt(src_w[w][0] * tgt_w[w][0] / (src_w[w][0] + tgt_w[w][0]))) for w in shared])
    if shuffle:
        Xs = Xs[np.random.default_rng(123).permutation(len(shared))]
    Xw = Xt * ws[:, None]; Yw = Xs * ws[:, None]
    D = 3 * k_keep
    # 1. Orthogonal Procrustes per k_keep-dim depth block (preserves geometry, zero anisotropic shrinkage!)
    Q_proc = np.zeros((D, D))
    for qi in range(3):
        sl = slice(qi * k_keep, (qi + 1) * k_keep)
        U, _, Vt = np.linalg.svd(Xw[:, sl].T @ Yw[:, sl], full_matrices=False)
        Q_proc[sl, sl] = U @ Vt
    # 2. Ridge map
    R_ridge = np.linalg.solve(Xw.T @ Xw + lam * np.eye(D), Xw.T @ Yw)
    # Held-out word cosine for Procrustes
    n_tr = int(0.8 * len(shared))
    Q_ho = np.zeros((D, D))
    for qi in range(3):
        sl = slice(qi * k_keep, (qi + 1) * k_keep)
        U, _, Vt = np.linalg.svd(Xw[:n_tr, sl].T @ Yw[:n_tr, sl], full_matrices=False)
        Q_ho[sl, sl] = U @ Vt
    pr = Xt[n_tr:] @ Q_ho; tr = Xs[n_tr:]
    cos_ho = float(np.mean((pr * tr).sum(1) / (np.linalg.norm(pr, axis=1) * np.linalg.norm(tr, axis=1) + 1e-8)))
    return Q_proc, R_ridge, len(shared), cos_ho, keep_idx

def fit_paired_procrustes(Sp_s, Sn_s, Sp_t, Sn_t):
    Xs = np.vstack([Sp_s, Sn_s]); Xt = np.vstack([Sp_t, Sn_t])
    Q = np.zeros((192, 192))
    for qi in range(3):
        sl = slice(qi * 64, (qi + 1) * 64)
        U, _, Vt = np.linalg.svd(Xt[:, sl].T @ Xs[:, sl], full_matrices=False)
        Q[sl, sl] = U @ Vt
    return Q

results = {}
src = data["smol"]

for task in ["arith", "fact"]:
    print(f"\n================ TASK: {task.upper()} (Source = SmolLM2-135M) ================", flush=True)
    # Source probes: Difference-of-Means (raw PCA) & Ridge (whitened)
    w_dom_src = fit_dom(src[f"{task}_fit"]["raw_p"], src[f"{task}_fit"]["raw_n"])
    w_rdg_src = fit_ridge(src[f"{task}_fit"]["wh_p"], src[f"{task}_fit"]["wh_n"], reg=50.0)
    # Alignment-free depth dynamics probe (fit on source, z-scored)
    Df_p, Df_n = src[f"{task}_fit"]["d_p"], src[f"{task}_fit"]["d_n"]
    mu_d = np.vstack([Df_p, Df_n]).mean(0); sd_d = np.vstack([Df_p, Df_n]).std(0) + 1e-6
    w_dyn = fit_ridge((Df_p - mu_d) / sd_d, (Df_n - mu_d) / sd_d, reg=20.0)
    w_dyn_pure = fit_ridge((Df_p[:, :18] - mu_d[:18]) / sd_d[:18], (Df_n[:, :18] - mu_d[:18]) / sd_d[:18], reg=20.0)

    src_conf = float(np.mean(src[f"{task}_test"]["c_p"] > src[f"{task}_test"]["c_n"]))
    src_dom = pacc(src[f"{task}_test"]["raw_p"], src[f"{task}_test"]["raw_n"], w_dom_src)
    src_rdg = pacc(src[f"{task}_test"]["wh_p"], src[f"{task}_test"]["wh_n"], w_rdg_src)
    print(f"  [SOURCE smol] free_conf={src_conf*100:5.1f}% | own_DoM={src_dom*100:5.1f}% | own_Ridge={src_rdg*100:5.1f}%", flush=True)
    results[task] = {}

    for mkey, _ in MODELS:
        if mkey == "smol": continue
        tgt = data[mkey]
        acc_conf = float(np.mean(tgt[f"{task}_test"]["c_p"] > tgt[f"{task}_test"]["c_n"]))
        acc_ent = float(np.mean(tgt[f"{task}_test"]["e_p"] < tgt[f"{task}_test"]["e_n"]))
        # Native target oracle ceilings
        own_dom = pacc(tgt[f"{task}_test"]["raw_p"], tgt[f"{task}_test"]["raw_n"], fit_dom(tgt[f"{task}_fit"]["raw_p"], tgt[f"{task}_fit"]["raw_n"]))
        own_rdg = pacc(tgt[f"{task}_test"]["wh_p"], tgt[f"{task}_test"]["wh_n"], fit_ridge(tgt[f"{task}_fit"]["wh_p"], tgt[f"{task}_fit"]["wh_n"], reg=50.0))

        # Unpaired word-name maps (NO shared texts, NO labels!) for k=64 and k=32
        Q_unp_raw, R_unp_raw, n_sh, cos_ho, _ = fit_unpaired_maps(src["wavg_raw"], tgt["wavg_raw"], lam=20.0, shuffle=False, k_keep=64)
        Q_unp_k32, _, _, cos_k32, idx32 = fit_unpaired_maps(src["wavg_raw"], tgt["wavg_raw"], lam=20.0, shuffle=False, k_keep=32)
        Q_shuf_raw, _, _, _, _ = fit_unpaired_maps(src["wavg_raw"], tgt["wavg_raw"], lam=20.0, shuffle=True, k_keep=64)
        _, R_unp_wh, _, _, _ = fit_unpaired_maps(src["wavg_wh"], tgt["wavg_wh"], lam=20.0, shuffle=False, k_keep=64)

        # Paired-text Procrustes oracle ceilings: (a) 80 unlabeled MATH sentences (Alpman 2611.41870!), (b) task pairs
        Q_pair_bg = fit_paired_procrustes(src["sh_sent"], src["sh_sent"] * 0.0, tgt["sh_sent"], tgt["sh_sent"] * 0.0)
        Q_pair_raw = fit_paired_procrustes(src[f"{task}_fit"]["raw_p"], src[f"{task}_fit"]["raw_n"], tgt[f"{task}_fit"]["raw_p"], tgt[f"{task}_fit"]["raw_n"])

        # Evaluate transferred probes
        unp_proc_dom = pacc(tgt[f"{task}_test"]["raw_p"] @ Q_unp_raw, tgt[f"{task}_test"]["raw_n"] @ Q_unp_raw, w_dom_src)
        pair_bg_dom = pacc(tgt[f"{task}_test"]["raw_p"] @ Q_pair_bg, tgt[f"{task}_test"]["raw_n"] @ Q_pair_bg, w_dom_src)
        w_dom_src32 = fit_dom(src[f"{task}_fit"]["raw_p"][:, idx32], src[f"{task}_fit"]["raw_n"][:, idx32])
        unp_proc_k32 = pacc(tgt[f"{task}_test"]["raw_p"][:, idx32] @ Q_unp_k32, tgt[f"{task}_test"]["raw_n"][:, idx32] @ Q_unp_k32, w_dom_src32)
        shuf_proc_dom = pacc(tgt[f"{task}_test"]["raw_p"] @ Q_shuf_raw, tgt[f"{task}_test"]["raw_n"] @ Q_shuf_raw, w_dom_src)
        unp_ridge_wh = pacc(tgt[f"{task}_test"]["wh_p"] @ R_unp_wh, tgt[f"{task}_test"]["wh_n"] @ R_unp_wh, w_rdg_src)
        pair_proc_dom = pacc(tgt[f"{task}_test"]["raw_p"] @ Q_pair_raw, tgt[f"{task}_test"]["raw_n"] @ Q_pair_raw, w_dom_src)
        # Per-depth unpaired Procrustes accuracy (50%, 75%, 95%)
        unp_by_d = [
            pacc((tgt[f"{task}_test"]["raw_p"] @ Q_unp_raw)[:, qi*64:(qi+1)*64],
                 (tgt[f"{task}_test"]["raw_n"] @ Q_unp_raw)[:, qi*64:(qi+1)*64],
                 w_dom_src[qi*64:(qi+1)*64])
            for qi in range(3)
        ]

        # Free unsupervised contrast probe inside target (top PC of unlabeled pairs, oriented by free_conf -> ZERO file!)
        D_unsup = tgt[f"{task}_fit"]["raw_p"] - tgt[f"{task}_fit"]["raw_n"]
        _, _, Vt_u = np.linalg.svd(D_unsup, full_matrices=False)
        v_ccs = Vt_u[0]
        if float(np.dot(D_unsup @ v_ccs, tgt[f"{task}_fit"]["c_p"] - tgt[f"{task}_fit"]["c_n"])) < 0:
            v_ccs = -v_ccs
        free_ccs = pacc(tgt[f"{task}_test"]["raw_p"], tgt[f"{task}_test"]["raw_n"], v_ccs)

        # Alignment-free DepthDyn
        Td_p, Td_n = tgt[f"{task}_test"]["d_p"], tgt[f"{task}_test"]["d_n"]
        t_mu = np.vstack([Td_p, Td_n]).mean(0); t_sd = np.vstack([Td_p, Td_n]).std(0) + 1e-6
        acc_dyn = pacc((Td_p - t_mu) / t_sd, (Td_n - t_mu) / t_sd, w_dyn)
        acc_dyn_pure = pacc((Td_p[:, :18] - t_mu[:18]) / t_sd[:18], (Td_n[:, :18] - t_mu[:18]) / t_sd[:18], w_dyn_pure)

        # Rescue rate on pairs where host's OWN CONFIDENCE IS WRONG!
        wmask = tgt[f"{task}_test"]["c_p"] <= tgt[f"{task}_test"]["c_n"]
        n_w = int(wmask.sum())
        res_unp = pacc((tgt[f"{task}_test"]["raw_p"] @ Q_unp_raw)[wmask], (tgt[f"{task}_test"]["raw_n"] @ Q_unp_raw)[wmask], w_dom_src) if n_w else float("nan")
        res_pair = pacc((tgt[f"{task}_test"]["raw_p"] @ Q_pair_raw)[wmask], (tgt[f"{task}_test"]["raw_n"] @ Q_pair_raw)[wmask], w_dom_src) if n_w else float("nan")

        # Blend: free_conf + unp_proc_dom
        dc = tgt[f"{task}_test"]["c_p"] - tgt[f"{task}_test"]["c_n"]
        du = ((tgt[f"{task}_test"]["raw_p"] - tgt[f"{task}_test"]["raw_n"]) @ Q_unp_raw) @ w_dom_src
        acc_blend = float(np.mean((dc / (np.std(dc) + 1e-8) + 0.5 * du / (np.std(du) + 1e-8)) > 0))

        print(f"  [{mkey:6s}] w={n_sh:4d}(c64={cos_ho:.2f},c32={cos_k32:.2f}) | free_conf={acc_conf*100:5.1f}% free_CCS={free_ccs*100:5.1f}% | own_DoM={own_dom*100:5.1f}% | PAIR_bg={pair_bg_dom*100:5.1f}% PAIR_tsk={pair_proc_dom*100:5.1f}% | UNP_k64={unp_proc_dom*100:5.1f}% (d50/75/95={unp_by_d[0]*100:.0f}/{unp_by_d[1]*100:.0f}/{unp_by_d[2]*100:.0f}) UNP_k32={unp_proc_k32*100:5.1f}% (shuf={shuf_proc_dom*100:4.1f}%) | UNP_Rdg={unp_ridge_wh*100:5.1f}% | DepthDyn={acc_dyn*100:5.1f}%(p={acc_dyn_pure*100:4.1f}%) | blend={acc_blend*100:5.1f}% | rescue({n_w}): unp={res_unp*100:4.1f}% pair={res_pair*100:4.1f}%", flush=True)
        results[task][mkey] = dict(
            n_shared_words=n_sh, word_cos64=round(cos_ho, 4), word_cos32=round(cos_k32, 4),
            free_conf=round(acc_conf, 4), free_ent=round(acc_ent, 4), free_ccs=round(free_ccs, 4),
            own_dom=round(own_dom, 4), own_rdg=round(own_rdg, 4),
            pair_bg_dom=round(pair_bg_dom, 4), pair_proc_dom=round(pair_proc_dom, 4),
            unp_proc_dom=round(unp_proc_dom, 4), unp_by_d=[round(x, 4) for x in unp_by_d],
            unp_proc_k32=round(unp_proc_k32, 4),
            shuf_proc_dom=round(shuf_proc_dom, 4),
            unp_ridge_wh=round(unp_ridge_wh, 4),
            depth_dyn=round(acc_dyn, 4), depth_dyn_pure=round(acc_dyn_pure, 4),
            conf_plus_unp=round(acc_blend, 4),
            n_conf_wrong=n_w, rescue_unp=round(res_unp, 4), rescue_pair=round(res_pair, 4),
        )

json.dump(results, open(os.path.join(OUT_DIR, "exp1_aligned_truth_probe.json"), "w"), indent=2)
print(f"\nDone in {time.time() - t0:.1f}s", flush=True)
