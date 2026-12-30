import json, os, collections, re
import numpy as np

base = os.path.expanduser("~/.cache/rlvr_tmp/research_lane3")
Q = os.path.expanduser("~/.cache/rlvr_tmp/shared/qwen_teacher")

def load_fit(fn):
    d = json.load(open(os.path.join(base, fn)))
    return {int(o["k"]): o for o in d if 192 <= int(o.get("k", -1)) <= 1023}

st1 = load_fit("g_student_s42_m2048_n1024.json")
st4 = load_fit("g_student_s42_m2048_n4096.json")
aft = load_fit("g_after_p4_n1024_e3_s42_m2048_n1024.json")
tch = load_fit("g_teacher_f16_s42_m2048_n1024.json")

print("=== Accuracy & length BY DIFFICULTY LEVEL (FIT 192..1023) ===")
for lvl in sorted(set(o["level"] for o in st1.values())):
    ks = [k for k, o in st1.items() if o["level"] == lvl]
    s_acc = np.mean([st1[k]["ok"] for k in ks])
    a_acc = np.mean([aft[k]["ok"] for k in ks])
    t_acc = np.mean([tch[k]["ok"] for k in ks])
    s_ok_len = np.median([st1[k]["n"] for k in ks if st1[k]["ok"]])
    s_no_len = np.median([st1[k]["n"] for k in ks if not st1[k]["ok"]])
    a_ok_len = np.median([aft[k]["n"] for k in ks if aft[k]["ok"]])
    t_ok_len = np.median([tch[k]["n"] for k in ks if tch[k]["ok"]])
    # Transition matrix student -> after_p4
    w2r = np.mean([(not st1[k]["ok"]) and aft[k]["ok"] for k in ks])
    r2w = np.mean([st1[k]["ok"] and (not aft[k]["ok"]) for k in ks])
    print(f"  {lvl:8s} (n={len(ks):3d}): st={s_acc*100:5.1f}% -> aft={a_acc*100:5.1f}% (W->R={w2r*100:4.1f}%, R->W={r2w*100:4.1f}%), tch={t_acc*100:5.1f}% | med_len st_ok={s_ok_len:4.0f} st_no={s_no_len:4.0f} aft_ok={a_ok_len:4.0f} tch_ok={t_ok_len:4.0f}")

# Check paired student vs after_p4 on W->R cases (fit split only)
w2r_ks = [k for k in st1 if (not st1[k]["ok"]) and aft[k]["ok"]]
print(f"\n=== W->R transitions (student wrong, after_p4 right): {len(w2r_ks)} problems ===")
print("  student was unboxed:", np.mean([st1[k]["pred"] is None for k in w2r_ks]))
print("  student was truncated (>=2040):", np.mean([st1[k]["n"] >= 2040 for k in w2r_ks]))
print("  student boxed WRONG answer:", np.mean([st1[k]["pred"] is not None for k in w2r_ks]))
print("  student st4 (2nd sample) was RIGHT on these W->R:", np.mean([st4[k]["ok"] for k in w2r_ks]))
print("  student st4 was RIGHT on ALL st1-WRONG:", np.mean([st4[k]["ok"] for k in st1 if not st1[k]["ok"]]))

# Now examine token-level shift dynamics on FIT [192..1023] in qwen_teacher
L = {k: np.load(os.path.join(Q, f"{k}.npy"), mmap_mode="r") for k in ("top", "host", "tbase", "trl", "ent", "off", "ids", "idoff", "plen", "prompt", "shift")}
prompts = np.array(L["prompt"])
fit_js = [j for j, k in enumerate(prompts) if 192 <= int(k) <= 1023]
print(f"\n=== Token-level shift anatomy on FIT ({len(fit_js)} answers) ===")

# Compute for each token: position fraction t/T, host entropy H_t, host surprisal -log p_H(y_t),
# shift on chosen token d_t, KL(p_H + shift || p_H), and whether RL INCREASES or DECREASES entropy!
bins_pos = np.linspace(0, 1, 11)
pos_kl = np.zeros(10); pos_cnt = np.zeros(10); pos_dh = np.zeros(10); pos_d = np.zeros(10); pos_h = np.zeros(10)
ent_bins = [0.0, 0.05, 0.2, 0.5, 1.0, 2.0, 10.0]
eb_kl = np.zeros(len(ent_bins)-1); eb_cnt = np.zeros(len(ent_bins)-1); eb_dh = np.zeros(len(ent_bins)-1); eb_d = np.zeros(len(ent_bins)-1)

# Also: compare RL shift on RIGHT vs WRONG student traces, WITHIN SAME LEVEL and LENGTH-MATCHED!
per_ans = []
for j in fit_js:
    k = int(prompts[j])
    s = slice(L["off"][j], L["off"][j+1])
    y = np.array(L["ids"][L["idoff"][j] + L["plen"][j]:L["idoff"][j+1]])
    T = len(y)
    if T < 10:
        continue
    top = np.array(L["top"][s])
    hit = (top == y[:, None])
    idx = hit.argmax(1)
    in_top = hit.any(1)
    r = np.arange(T)
    h = np.array(L["host"][s], np.float32)
    sh = np.array(L["shift"][s], np.float32) / 256.0
    ent = np.array(L["ent"][s], np.float32)
    
    # probabilities over top-32
    pH = np.exp(h)
    pH_sum = np.clip(pH.sum(1, keepdims=True), 1e-8, None)
    pH_n = pH / pH_sum
    # shifted distribution q propto pH * exp(clip(sh, -3, 3))
    sh_c = np.clip(sh, -3.0, 3.0)
    log_q = h + sh_c
    log_q -= log_q.max(1, keepdims=True)
    q = np.exp(log_q)
    q /= np.clip(q.sum(1, keepdims=True), 1e-8, None)
    
    # KL(q || pH_n) and entropy change H(q) - H(pH_n)
    H_p = -(pH_n * np.log(np.clip(pH_n, 1e-12, None))).sum(1)
    H_q = -(q * np.log(np.clip(q, 1e-12, None))).sum(1)
    dH = H_q - H_p
    kl = (q * (np.log(np.clip(q, 1e-12, None)) - np.log(np.clip(pH_n, 1e-12, None)))).sum(1)
    d_tok = sh_c[r, idx] * in_top
    adv_tok = (d_tok - (pH_n * sh_c).sum(1)) * in_top
    
    # Position bins
    pf = np.arange(T) / max(1, T)
    b = np.clip((pf * 10).astype(int), 0, 9)
    for bi in range(10):
        m = (b == bi)
        pos_kl[bi] += kl[m].sum()
        pos_cnt[bi] += m.sum()
        pos_dh[bi] += dH[m].sum()
        pos_d[bi] += d_tok[m].sum()
        pos_h[bi] += H_p[m].sum()
    # Entropy bins
    eb = np.clip(np.digitize(H_p, ent_bins) - 1, 0, len(ent_bins) - 2)
    for bi in range(len(ent_bins) - 1):
        m = (eb == bi)
        eb_kl[bi] += kl[m].sum()
        eb_cnt[bi] += m.sum()
        eb_dh[bi] += dH[m].sum()
        eb_d[bi] += d_tok[m].sum()
    
    # Trajectory-level dynamical stats
    # Entropy trajectory: early vs mid vs late, burstiness, fraction high-entropy, shift correlation with entropy
    per_ans.append(dict(
        k=k, ok=st1[k]["ok"], box=int(st1[k]["pred"] is not None), n=T,
        lvl=int(st1[k]["level"][-1]) if st1[k]["level"][-1].isdigit() else 3,
        H_mean=H_p.mean(), H_early=H_p[:T//4].mean(), H_late=H_p[3*T//4:].mean(),
        H_std=H_p.std(), H_q90=np.percentile(H_p, 90),
        dH_mean=dH.mean(), kl_mean=kl.mean(),
        adv_sum=adv_tok.sum(), adv_mean=adv_tok.mean(),
        adv_highH=adv_tok[H_p > 0.5].mean() if (H_p > 0.5).any() else 0.0,
        adv_lowH=adv_tok[H_p <= 0.5].mean() if (H_p <= 0.5).any() else 0.0,
        d_highH=d_tok[H_p > 0.5].mean() if (H_p > 0.5).any() else 0.0,
        d_early=adv_tok[:min(30, T)].sum(),
        d_late=adv_tok[max(0, T-50):].sum(),
        # Does RL prefer the host's top-1 token or alternatives at high entropy?
        top1_agree=float((q.argmax(1) == pH_n.argmax(1))[H_p > 0.5].mean()) if (H_p > 0.5).any() else 1.0,
        # Rank of RL's preferred token in host's distribution at forks (H > 0.5)
        host_prob_of_qmax=float(pH_n[r, q.argmax(1)][H_p > 0.5].mean()) if (H_p > 0.5).any() else 1.0,
        # Entropy of q at forks
        Hq_highH=float(H_q[H_p > 0.5].mean()) if (H_p > 0.5).any() else 0.0,
        Hp_highH=float(H_p[H_p > 0.5].mean()) if (H_p > 0.5).any() else 0.0,
    ))

print("\nBy normalized position (0..1 in 10 deciles):")
for bi in range(10):
    print(f"  pos {bi/10:.1f}-{(bi+1)/10:.1f}: H_host={pos_h[bi]/pos_cnt[bi]:.3f} | dH={pos_dh[bi]/pos_cnt[bi]:+.4f} | KL={pos_kl[bi]/pos_cnt[bi]:.4f} | mean_shift={pos_d[bi]/pos_cnt[bi]:+.4f}")

print("\nBy host entropy bin:")
for bi in range(len(ent_bins)-1):
    if eb_cnt[bi] > 0:
        print(f"  H in [{ent_bins[bi]:.2f}, {ent_bins[bi+1]:.2f}): frac={eb_cnt[bi]/eb_cnt.sum()*100:5.1f}% | KL_share={eb_kl[bi]/eb_kl.sum()*100:5.1f}% | mean_dH={eb_dh[bi]/eb_cnt[bi]:+.4f} | mean_shift={eb_d[bi]/eb_cnt[bi]:+.4f}")

print("\nAt high-entropy forks (H > 0.5) on FIT:")
print("  mean top1_agree (q.argmax == host.argmax):", np.mean([x["top1_agree"] for x in per_ans]).round(4))
print("  mean H_host at forks:", np.mean([x["Hp_highH"] for x in per_ans]).round(4), "-> H_shifted:", np.mean([x["Hq_highH"] for x in per_ans]).round(4))

# Check AUC of shift features on boxed FIT answers, and WITHIN level!
box_ans = [x for x in per_ans if x["box"] == 1]
def auc(vals, ys):
    vals, ys = np.array(vals), np.array(ys)
    p, q = vals[ys == 1], vals[ys == 0]
    return float(((p[:, None] > q).mean() + 0.5 * (p[:, None] == q).mean()))

print(f"\n=== Feature AUCs for predicting OK on BOXED FIT answers (n={len(box_ans)}) ===")
for k in ["n", "H_mean", "H_early", "H_late", "H_std", "dH_mean", "kl_mean", "adv_sum", "adv_mean", "adv_highH", "adv_lowH", "d_highH", "d_early", "d_late"]:
    a = auc([x[k] for x in box_ans], [x["ok"] for x in box_ans])
    # Also compute within-level mean AUC
    lv_aucs = []
    for lv in range(1, 6):
        sub = [x for x in box_ans if x["lvl"] == lv]
        if sum(x["ok"] for x in sub) >= 5 and sum(1-x["ok"] for x in sub) >= 5:
            lv_aucs.append(auc([x[k] for x in sub], [x["ok"] for x in sub]))
    print(f"  {k:12s}: overall_AUC={a:.3f} (or 1-AUC={1-a:.3f}) | within-level_AUC={np.mean(lv_aucs):.3f}")
