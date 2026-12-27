import os, re, json, time, gc
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(2)
torch.set_grad_enabled(False)
torch.set_flush_denormal(True)

T0 = time.time()
ROOT = "/home/fluxx/.cache/rlvr_tmp"
OUT_DIR = os.path.join(ROOT, "dec26_B")
os.makedirs(OUT_DIR, exist_ok=True)

# Load fit (192..1023) and choice (128..191) problems ONLY! NEVER 0..127 or >=1152!
with open(os.path.join(ROOT, "research_lane3/g_student_s42_m2048_n1024.json")) as f:
    raw_g = json.load(f)
problems = {int(o["k"]): o["problem"] for o in raw_g if 128 <= int(o["k"]) <= 1023}
del raw_g

with open(os.path.join(ROOT, "shared/student_token_bytes_hex.json")) as f:
    hex_toks = json.load(f)

QDIR = os.path.join(ROOT, "shared/qwen_teacher")
q_prompt = np.load(os.path.join(QDIR, "prompt.npy"))
q_off = np.load(os.path.join(QDIR, "off.npy"))
q_idoff = np.load(os.path.join(QDIR, "idoff.npy"))
q_plen = np.load(os.path.join(QDIR, "plen.npy"))
q_ids = np.load(os.path.join(QDIR, "ids.npy"))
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
        out.append((int(a), pidx, prob, tb, raw_b.decode("ascii")))
        if len(out) >= max_n: break
    return out

fit_ans = select_answers(192, 1023, 48, seed=42)
ch_ans = select_answers(128, 191, 32, seed=42)
all_ans = [("fit", x) for x in fit_ans] + [("choice", x) for x in ch_ans]
print(f"Selected {len(fit_ans)} fit (192..1023) and {len(ch_ans)} choice (128..191) ASCII answers", flush=True)

def perturb_digits(text, seed):
    rng = np.random.default_rng(seed)
    return re.sub(r"[0-9]", lambda m: str((int(m.group(0)) + int(rng.integers(1, 9))) % 10), text)

def get_final_norm_and_head(model):
    head = model.get_output_embeddings()
    base = model.base_model
    for attr in ["norm", "ln_f", "final_layer_norm"]:
        if hasattr(base, attr): return getattr(base, attr), head
    if hasattr(base, "decoder") and hasattr(base.decoder, "final_layer_norm"):
        return base.decoder.final_layer_norm, head
    raise RuntimeError(f"Cannot find final norm on {type(base)}")

def build_vocab_maps(tok):
    s2id, id2s = {}, {}
    for tid in range(len(tok)):
        s = tok.decode([tid])
        id2s[tid] = s
        if s and s.isascii() and s not in s2id:
            s2id[s] = tid
    return s2id, id2s

qwen_id_to_str = {tid: bytes.fromhex(hx).decode("ascii") for tid, hx in enumerate(hex_toks) if hx and bytes.fromhex(hx).isascii()}

def extract_model_features(model_name, smol_ref_cache=None):
    t1 = time.time()
    mdir = os.path.join(ROOT, "fwdscan", model_name)
    tok = AutoTokenizer.from_pretrained(mdir)
    model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.float32).eval()
    norm, head = get_final_norm_and_head(model)
    n_layers = model.config.num_hidden_layers
    l70 = max(1, round(n_layers * 0.70))
    l50 = max(1, round(n_layers * 0.50))
    s2id, id2s = build_vocab_maps(tok)
    pad_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    print(f"\n[{model_name}] layers={n_layers} (l50={l50}, l70={l70}), ascii_toks={len(s2id)}", flush=True)

    records_A, records_B = [], []
    per_ans_smol = {}

    for idx_a, (split, (a, pidx, prob, tb, ans_txt)) in enumerate(all_ans):
        q_short = prob[-220:]
        q_pert = perturb_digits(q_short, seed=pidx + 777)
        pre_full = q_short + "\n\nAnswer: "
        pre_noq = "Answer: "
        pre_pert = q_pert + "\n\nAnswer: "
        pre_step = "Solve step by step carefully:\n" + q_short + "\n\nAnswer: "

        # Tokenize all 4 contexts
        e_f = tok(pre_full + ans_txt, add_special_tokens=False, return_offsets_mapping=True)
        e_nq = tok(pre_noq + ans_txt, add_special_tokens=False, return_offsets_mapping=True)
        e_pt = tok(pre_pert + ans_txt, add_special_tokens=False, return_offsets_mapping=True)
        e_st = tok(pre_step + ans_txt, add_special_tokens=False, return_offsets_mapping=True)
        e_ans = tok(ans_txt, add_special_tokens=False, return_offsets_mapping=True)

        def cmap(offs, pl): return {e - pl: i for i, (s, e) in enumerate(offs) if e > pl}
        mf = cmap(e_f["offset_mapping"], len(pre_full))
        mnq = cmap(e_nq["offset_mapping"], len(pre_noq))
        mpt = cmap(e_pt["offset_mapping"], len(pre_pert))
        mst = cmap(e_st["offset_mapping"], len(pre_step))

        # Run full pass (hidden states for DoLa), and 3 counterfactuals (no_q, pert, step) ONLY on answer slice!
        out_f = model(torch.tensor([e_f["input_ids"]], dtype=torch.long), output_hidden_states=True)
        out_nq = model(torch.tensor([e_nq["input_ids"]], dtype=torch.long))
        out_pt = model(torch.tensor([e_pt["input_ids"]], dtype=torch.long))
        out_st = model(torch.tensor([e_st["input_ids"]], dtype=torch.long))

        # Batched short-window pass (window <= 24 tokens, step 16, overlap 8)
        a_ids, a_offs = e_ans["input_ids"], e_ans["offset_mapping"]
        wins, win_meta = [], []
        for start in range(0, len(a_ids), 16):
            ws = max(0, start - 8)
            we = min(len(a_ids), start + 16)
            if we - ws < 2: continue
            wins.append(a_ids[ws:we])
            win_meta.append((ws, start, we))
        lp_loc_map = {}
        if wins:
            ml = max(len(w) for w in wins)
            bt = torch.full((len(wins), ml), pad_id, dtype=torch.long)
            am = torch.zeros((len(wins), ml), dtype=torch.long)
            for bi, w in enumerate(wins):
                bt[bi, :len(w)] = torch.tensor(w, dtype=torch.long)
                am[bi, :len(w)] = 1
            out_w = model(bt, attention_mask=am).logits
            for bi, (ws, start, we) in enumerate(win_meta):
                lp_w = F.log_softmax(out_w[bi, :we-ws], dim=-1)
                for il in range(start - ws, we - ws):
                    lp_loc_map[a_offs[ws + il][1]] = lp_w[il]

        # Only compute log_softmax on answer positions (skip prompt tokens!)
        ans_pos_f = sorted(set(mf.values()))
        pf_min, pf_max = min(ans_pos_f), max(ans_pos_f) + 1
        lp_f_all = F.log_softmax(out_f.logits[0, pf_min:pf_max], dim=-1)
        lp70_all = F.log_softmax(head(norm(out_f.hidden_states[l70][0, pf_min:pf_max])), dim=-1)
        lp50_all = F.log_softmax(head(norm(out_f.hidden_states[l50][0, pf_min:pf_max])), dim=-1)

        def slice_lp(logits_2d, mp):
            mn, mx = min(mp.values()), max(mp.values()) + 1
            return mn, F.log_softmax(logits_2d[mn:mx], dim=-1)

        nq_min, lp_nq_all = slice_lp(out_nq.logits[0], mnq)
        pt_min, lp_pt_all = slice_lp(out_pt.logits[0], mpt)
        st_min, lp_st_all = slice_lp(out_st.logits[0], mst)

        # Helper to compute coordinate-free telemetry at a given answer index
        def get_u(rf, rnq, rpt, vloc_full, progress):
            lf = lp_f_all[rf]
            pf = lf.exp()
            H = float(-(pf * lf).sum().clamp(min=0))
            t2 = torch.topk(lf, 2).values
            margin = float(t2[0] - t2[1])
            kl70 = float((pf * (lf - lp70_all[rf])).sum().clamp(min=0, max=20))
            kl50 = float((pf * (lf - lp50_all[rf])).sum().clamp(min=0, max=20))
            klnq = float((pf * (lf - lp_nq_all[rnq])).sum().clamp(min=0, max=20))
            klloc = float((pf * (lf - vloc_full)).sum().clamp(min=0, max=20))
            klpt = float((pf * (lf - lp_pt_all[rpt])).sum().clamp(min=0, max=20))
            return np.array([H, margin, progress, kl70, kl50, klnq, klloc, klpt], dtype=np.float32)

        # --- Part B: Align to Qwen positions (stride 1, up to 115) ---
        cum = np.concatenate([[0], np.cumsum([len(x) for x in tb])])
        for j in range(3, len(tb)):
            ce = int(cum[j])
            if ce not in mf or ce not in mnq or ce not in mpt or ce not in mst or ce not in lp_loc_map:
                continue
            rf, rnq, rpt, rst = mf[ce]-pf_min, mnq[ce]-nq_min, mpt[ce]-pt_min, mst[ce]-st_min
            qpos = int(q_off[a]) + j
            qt = np.array(q_top[qpos], dtype=np.int64)
            qh = np.array(q_host[qpos], dtype=np.float32)
            qd = np.clip(np.nan_to_num(np.array(q_trl[qpos], dtype=np.float32) - np.array(q_tbase[qpos], dtype=np.float32)), -3.0, 3.0)
            mids, mm = [], []
            for tid in qt:
                st = qwen_id_to_str.get(int(tid))
                mid = s2id.get(st) if st is not None else None
                if mid is not None: mids.append(mid); mm.append(1.0)
                else: mids.append(0); mm.append(0.0)
            if sum(mm) < 16: continue
            midx = torch.tensor(mids, dtype=torch.long)
            mmask = torch.tensor(mm, dtype=torch.float32)
            vf = lp_f_all[rf, midx]
            vnq = lp_nq_all[rnq, midx]
            vloc = lp_loc_map[ce][midx]
            v70 = lp70_all[rf, midx]
            v50 = lp50_all[rf, midx]
            vpt = lp_pt_all[rpt, midx]
            vst = lp_st_all[rst, midx]
            D = torch.stack([vf, vf-vnq, vf-vloc, vf-v70, vf-v50, vf-vpt, vst-vf], dim=0) * mmask.unsqueeze(0)
            u = get_u(rf, rnq, rpt, lp_loc_map[ce], j / 120.0)
            records_B.append((split, a, qh, qd, mmask.numpy(), D.numpy().astype(np.float32), u))

        # --- Part A: SmolLM2-Instruct target ---
        if model_name == "smol":
            pos_list = []
            for ce, if_i in sorted(mf.items()):
                if ce not in mnq or ce not in mpt or ce not in mst or ce not in lp_loc_map: continue
                if len(pos_list) >= 100: break
                rf, rnq, rpt, rst = if_i-pf_min, mnq[ce]-nq_min, mpt[ce]-pt_min, mst[ce]-st_min
                topv, topi = torch.topk(lp_f_all[rf], 32)
                top_strs = [id2s[int(t)] for t in topi.tolist()]
                vf = topv
                vnq = lp_nq_all[rnq, topi]
                vloc = lp_loc_map[ce][topi]
                v70 = lp70_all[rf, topi]
                v50 = lp50_all[rf, topi]
                vpt = lp_pt_all[rpt, topi]
                vst = lp_st_all[rst, topi]
                D = torch.stack([vf, vf-vnq, vf-vloc, vf-v70, vf-v50, vf-vpt, vst-vf], dim=0)
                u = get_u(rf, rnq, rpt, lp_loc_map[ce], len(pos_list) / 100.0)
                pos_list.append((ce, if_i, topi.numpy(), top_strs, vf.numpy().astype(np.float32), D.numpy().astype(np.float32), u))
            per_ans_smol[(split, a)] = (e_f["input_ids"], pos_list)
        elif smol_ref_cache is not None and (split, a) in smol_ref_cache:
            for (ce, smol_h, smol_d, top_strs) in smol_ref_cache[(split, a)]:
                if ce not in mf or ce not in mnq or ce not in mpt or ce not in mst or ce not in lp_loc_map: continue
                rf, rnq, rpt, rst = mf[ce]-pf_min, mnq[ce]-nq_min, mpt[ce]-pt_min, mst[ce]-st_min
                mids, mm = [], []
                for st in top_strs:
                    mid = s2id.get(st)
                    if mid is not None: mids.append(mid); mm.append(1.0)
                    else: mids.append(0); mm.append(0.0)
                if sum(mm) < 16: continue
                midx = torch.tensor(mids, dtype=torch.long)
                mmask = torch.tensor(mm, dtype=torch.float32)
                vf = lp_f_all[rf, midx]
                vnq = lp_nq_all[rnq, midx]
                vloc = lp_loc_map[ce][midx]
                v70 = lp70_all[rf, midx]
                v50 = lp50_all[rf, midx]
                vpt = lp_pt_all[rpt, midx]
                vst = lp_st_all[rst, midx]
                D = torch.stack([vf, vf-vnq, vf-vloc, vf-v70, vf-v50, vf-vpt, vst-vf], dim=0) * mmask.unsqueeze(0)
                u = get_u(rf, rnq, rpt, lp_loc_map[ce], ce / max(1.0, len(ans_txt)))
                records_A.append((split, a, vf.numpy().astype(np.float32), smol_d, mmask.numpy(), D.numpy().astype(np.float32), u))

        if (idx_a + 1) % 20 == 0:
            print(f"  [{model_name}] {idx_a+1}/{len(all_ans)} done ({time.time()-t1:.1f}s)", flush=True)

    del model
    gc.collect()

    new_smol_ref = None
    if model_name == "smol":
        print("  Loading smoli to score exact SmolLM2-Instruct - SmolLM2-Base shift...", flush=True)
        smoli = AutoModelForCausalLM.from_pretrained(os.path.join(ROOT, "fwdscan/smoli"), dtype=torch.float32).eval()
        new_smol_ref = {}
        for (split, a), (inp_ids, pos_list) in per_ans_smol.items():
            if not pos_list: continue
            out = smoli(torch.tensor([inp_ids], dtype=torch.long)).logits[0]
            mn = min(x[1] for x in pos_list); mx = max(x[1] for x in pos_list) + 1
            lp_i = F.log_softmax(out[mn:mx], dim=-1)
            ref_list = []
            for (ce, if_i, topi, top_strs, vf, D, u) in pos_list:
                vi = lp_i[if_i - mn, torch.tensor(topi, dtype=torch.long)].numpy().astype(np.float32)
                sd = np.clip(vi - vf, -3.0, 3.0)
                records_A.append((split, a, vf, sd, np.ones(32, dtype=np.float32), D, u))
                ref_list.append((ce, vf, sd, top_strs))
            new_smol_ref[(split, a)] = ref_list
        del smoli
        gc.collect()

    print(f"[{model_name}] FINISHED in {time.time()-t1:.1f}s: PartA={len(records_A)} pos, PartB={len(records_B)} pos", flush=True)
    return records_A, records_B, new_smol_ref

def pack(recs):
    splits = np.array([r[0] for r in recs])
    aids = np.array([r[1] for r in recs])
    h = torch.tensor(np.stack([r[2] for r in recs]), dtype=torch.float32)
    d = torch.tensor(np.stack([r[3] for r in recs]), dtype=torch.float32)
    m = torch.tensor(np.stack([r[4] for r in recs]), dtype=torch.float32)
    D = torch.tensor(np.stack([r[5] for r in recs]), dtype=torch.float32)
    u = torch.tensor(np.stack([r[6] for r in recs]), dtype=torch.float32)
    h_lp = F.log_softmax(h.masked_fill(m < 0.5, -1e9), dim=-1)
    q_lp = F.log_softmax((h_lp + d * m).masked_fill(m < 0.5, -1e9), dim=-1)
    q_p = q_lp.exp()
    kl0 = (q_p * (q_lp - h_lp).clamp(min=-30, max=30)).sum(dim=-1)
    return {"split": splits, "aid": aids, "h": h_lp, "d": d, "m": m, "D": D, "u": u, "q_lp": q_lp, "q_p": q_p, "kl0": kl0}

def eval_kl_closed(pack_d, mask_idx, delta_pred):
    h, m, q_lp, q_p, kl0 = pack_d["h"][mask_idx], pack_d["m"][mask_idx], pack_d["q_lp"][mask_idx], pack_d["q_p"][mask_idx], pack_d["kl0"][mask_idx]
    pred_lp = F.log_softmax((h + delta_pred * m).masked_fill(m < 0.5, -1e9), dim=-1)
    kl_new = (q_p * (q_lp - pred_lp).clamp(min=-30, max=30)).sum(dim=-1)
    return float(100.0 * (1.0 - kl_new.sum() / (kl0.sum() + 1e-12)))

def fit_linear_alpha(pack_d, cols, use_host_d0=False, shuffle_cols=False, seed=0):
    fit_i = torch.tensor(np.flatnonzero(pack_d["split"] == "fit"), dtype=torch.long)
    ch_i = torch.tensor(np.flatnonzero(pack_d["split"] == "choice"), dtype=torch.long)
    D = pack_d["D"].clone()
    if use_host_d0: D[:, 0, :] = pack_d["h"]
    if shuffle_cols:
        perm = torch.randperm(D.shape[0], generator=torch.Generator().manual_seed(seed))
        for c in cols:
            if c != 0: D[:, c, :] = D[perm, c, :]
    Df, Dc = D[fit_i][:, cols, :], D[ch_i][:, cols, :]
    alpha = torch.zeros(len(cols), requires_grad=True)
    opt = torch.optim.LBFGS([alpha], lr=0.5, max_iter=60, line_search_fn="strong_wolfe")
    hf, mf, qpf, qlpf = pack_d["h"][fit_i], pack_d["m"][fit_i], pack_d["q_p"][fit_i], pack_d["q_lp"][fit_i]
    def closure():
        opt.zero_grad()
        dp = torch.einsum("c,nck->nk", alpha, Df)
        lp = F.log_softmax((hf + dp * mf).masked_fill(mf < 0.5, -1e9), dim=-1)
        loss = (qpf * (qlpf - lp)).sum(dim=-1).mean() + 1e-4 * (alpha**2).sum()
        loss.backward()
        return loss
    with torch.enable_grad(): opt.step(closure)
    a_val = alpha.detach()
    return a_val, eval_kl_closed(pack_d, fit_i, torch.einsum("c,nck->nk", a_val, Df)), eval_kl_closed(pack_d, ch_i, torch.einsum("c,nck->nk", a_val, Dc))

def fit_gated_alpha(pack_d, cols, use_host_d0=False, seed=0):
    torch.manual_seed(seed)
    fit_i = torch.tensor(np.flatnonzero(pack_d["split"] == "fit"), dtype=torch.long)
    ch_i = torch.tensor(np.flatnonzero(pack_d["split"] == "choice"), dtype=torch.long)
    D = pack_d["D"].clone()
    if use_host_d0: D[:, 0, :] = pack_d["h"]
    u = pack_d["u"].clone()
    mu = u[fit_i].mean(dim=0, keepdim=True); sd = u[fit_i].std(dim=0, keepdim=True).clamp(min=1e-4)
    un = ((u - mu) / sd).clamp(-5, 5)
    net = torch.nn.Sequential(torch.nn.Linear(un.shape[1], 32), torch.nn.SiLU(), torch.nn.Linear(32, len(cols)))
    torch.nn.init.zeros_(net[-1].weight); torch.nn.init.zeros_(net[-1].bias)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=1e-2)
    hf, mf, qpf, qlpf = pack_d["h"][fit_i], pack_d["m"][fit_i], pack_d["q_p"][fit_i], pack_d["q_lp"][fit_i]
    Df, unf, Dc, unc = D[fit_i][:, cols, :], un[fit_i], D[ch_i][:, cols, :], un[ch_i]
    with torch.enable_grad():
        for _ in range(180):
            opt.zero_grad()
            dp = torch.einsum("nc,nck->nk", net(unf), Df)
            lp = F.log_softmax((hf + dp * mf).masked_fill(mf < 0.5, -1e9), dim=-1)
            loss = (qpf * (qlpf - lp)).sum(dim=-1).mean()
            loss.backward(); opt.step()
    return net, eval_kl_closed(pack_d, fit_i, torch.einsum("nc,nck->nk", net(unf), Df)), eval_kl_closed(pack_d, ch_i, torch.einsum("nc,nck->nk", net(unc), Dc))

def apply_zero_shot(pack_d, cols, model_obj, use_host_d0=False, is_net=False):
    ch_i = torch.tensor(np.flatnonzero(pack_d["split"] == "choice"), dtype=torch.long)
    fit_i = torch.tensor(np.flatnonzero(pack_d["split"] == "fit"), dtype=torch.long)
    D = pack_d["D"].clone()
    if use_host_d0: D[:, 0, :] = pack_d["h"]
    Dc = D[ch_i][:, cols, :]
    if not is_net:
        dp = torch.einsum("c,nck->nk", model_obj, Dc)
    else:
        u = pack_d["u"].clone()
        mu = u[fit_i].mean(dim=0, keepdim=True); sd = u[fit_i].std(dim=0, keepdim=True).clamp(min=1e-4)
        unc = ((u[ch_i] - mu) / sd).clamp(-5, 5)
        dp = torch.einsum("nc,nck->nk", model_obj(unc), Dc)
    return eval_kl_closed(pack_d, ch_i, dp)

smol_A, smol_B, smol_ref = extract_model_features("smol")
pyth_A, pyth_B, _ = extract_model_features("pythia", smol_ref_cache=smol_ref)
gpt2_A, gpt2_B, _ = extract_model_features("gpt2", smol_ref_cache=smol_ref)

packs_A = {"smol": pack(smol_A), "pythia": pack(pyth_A), "gpt2": pack(gpt2_A)}
packs_B = {"smol": pack(smol_B), "pythia": pack(pyth_B), "gpt2": pack(gpt2_B)}

results = {"PartA_SmolInstruct": {}, "PartB_Real7BRL": {}}
for part_name, packs, use_h0 in [("PartA_SmolInstruct", packs_A, False), ("PartB_Real7BRL", packs_B, True)]:
    print(f"\n==================== {part_name} ====================", flush=True)
    src = packs["smol"]
    a_temp, _, _ = fit_linear_alpha(src, [0], use_host_d0=use_h0)
    a_d15, _, _ = fit_linear_alpha(src, [1,2,3,4,5], use_host_d0=use_h0)
    a_d05, _, _ = fit_linear_alpha(src, [0,1,2,3,4,5], use_host_d0=use_h0)
    a_d06, _, _ = fit_linear_alpha(src, [0,1,2,3,4,5,6], use_host_d0=use_h0)
    net_d05, _, _ = fit_gated_alpha(src, [0,1,2,3,4,5], use_host_d0=use_h0)
    net_d06, _, _ = fit_gated_alpha(src, [0,1,2,3,4,5,6], use_host_d0=use_h0)
    print(f"  [smol learned alpha D0..D5]: {[round(float(x), 4) for x in a_d05]}", flush=True)
    print(f"  [smol learned alpha D0..D6]: {[round(float(x), 4) for x in a_d06]}", flush=True)

    for mname, pk in packs.items():
        _, _, own_temp = fit_linear_alpha(pk, [0], use_host_d0=use_h0)
        _, _, own_d15 = fit_linear_alpha(pk, [1,2,3,4,5], use_host_d0=use_h0)
        a_own05, _, own_d05 = fit_linear_alpha(pk, [0,1,2,3,4,5], use_host_d0=use_h0)
        _, _, own_d06 = fit_linear_alpha(pk, [0,1,2,3,4,5,6], use_host_d0=use_h0)
        _, _, own_gate05 = fit_gated_alpha(pk, [0,1,2,3,4,5], use_host_d0=use_h0)
        _, _, own_gate06 = fit_gated_alpha(pk, [0,1,2,3,4,5,6], use_host_d0=use_h0)
        _, _, shuf_d05 = fit_linear_alpha(pk, [0,1,2,3,4,5], use_host_d0=use_h0, shuffle_cols=True)
        indiv = {}
        for k_i, k_name in {1:"D1_noQ", 2:"D2_local", 3:"D3_L70", 4:"D4_L50", 5:"D5_numPert", 6:"D6_stepPre"}.items():
            _, _, sc = fit_linear_alpha(pk, [0, k_i], use_host_d0=use_h0)
            indiv[k_name] = round(sc - own_temp, 3)
        row = {
            "n_choice": int((pk["split"] == "choice").sum()),
            "mean_kl0": round(float(pk["kl0"][pk["split"] == "choice"].mean()), 4),
            "own_temp_D0": round(own_temp, 2),
            "own_D1_5_noTemp": round(own_d15, 2),
            "own_D0_5": round(own_d05, 2),
            "own_D0_6": round(own_d06, 2),
            "own_gated_D0_5": round(own_gate05, 2),
            "own_gated_D0_6": round(own_gate06, 2),
            "shuffled_D0_5": round(shuf_d05, 2),
            "zs_from_smol_D0": round(apply_zero_shot(pk, [0], a_temp, use_host_d0=use_h0), 2),
            "zs_from_smol_D1_5": round(apply_zero_shot(pk, [1,2,3,4,5], a_d15, use_host_d0=use_h0), 2),
            "zs_from_smol_D0_5": round(apply_zero_shot(pk, [0,1,2,3,4,5], a_d05, use_host_d0=use_h0), 2),
            "zs_from_smol_D0_6": round(apply_zero_shot(pk, [0,1,2,3,4,5,6], a_d06, use_host_d0=use_h0), 2),
            "zs_from_smol_gated_D0_5": round(apply_zero_shot(pk, [0,1,2,3,4,5], net_d05, use_host_d0=use_h0, is_net=True), 2),
            "zs_from_smol_gated_D0_6": round(apply_zero_shot(pk, [0,1,2,3,4,5,6], net_d06, use_host_d0=use_h0, is_net=True), 2),
            "own_alpha_D0_5": [round(float(x), 4) for x in a_own05],
            "delta_over_D0_by_term": indiv,
        }
        results[part_name][mname] = row
        print(f"  [{mname}] n_ch={row['n_choice']}, kl0={row['mean_kl0']}: own(D0={row['own_temp_D0']}, D1-5={row['own_D1_5_noTemp']}, D0-5={row['own_D0_5']}, D0-6={row['own_D0_6']}, gate0-5={row['own_gated_D0_5']}, gate0-6={row['own_gated_D0_6']}, shuf={row['shuffled_D0_5']})", flush=True)
        print(f"           ZERO-SHOT from smol: D0={row['zs_from_smol_D0']}, D1-5={row['zs_from_smol_D1_5']}, D0-5={row['zs_from_smol_D0_5']}, D0-6={row['zs_from_smol_D0_6']}, gate0-5={row['zs_from_smol_gated_D0_5']}, gate0-6={row['zs_from_smol_gated_D0_6']}", flush=True)
        print(f"           +over D0 by term: {indiv}", flush=True)

with open(os.path.join(OUT_DIR, "exp1_diffop.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved {os.path.join(OUT_DIR, 'exp1_diffop.json')} in {time.time()-T0:.1f}s", flush=True)
