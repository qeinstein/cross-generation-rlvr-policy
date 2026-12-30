import json, gzip, re, math, zlib, time
from collections import defaultdict, Counter
from fractions import Fraction
import numpy as np

BASE = "results/step1_teacher_eval"

def load_files(specs):
    out = {}
    for name, ptype, T in specs:
        gf = f"{BASE}/grades_v2/{name}__dev__{ptype}__T{T}__s42.json"
        rf = f"{BASE}/generations/{name}__dev__{ptype}__T{T}__s42.json.gz"
        g = json.load(open(gf))
        r = json.load(gzip.open(rf))["rows"]
        for row, grs in zip(r, g["grades"]):
            pid = row["id"]
            if pid not in out:
                out[pid] = {
                    "problem": row["problem"],
                    "gold": row["gold"],
                    "level": row.get("level", ""),
                    "samples": [],
                }
            for s, gr in zip(row["samples"], grs):
                out[pid]["samples"].append((s["text"], int(gr)))
    return out

def strip_boxed_tail(text):
    idx = text.rfind("\\boxed")
    if idx != -1:
        # Also strip the sentence immediately preceding \boxed to prevent pre-box final-answer echo
        pre = text[:idx]
        return pre
    return text

def extract_boxed(text):
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + 7
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        c = text[i]
        if c == "{": depth += 1
        elif c == "}": depth -= 1
        if depth > 0: out.append(c)
        i += 1
    return "".join(out).strip()

FRAC_RE = re.compile(r"\\(?:d|t)?frac\{(-?\d+)\}\{(-?\d+)\}")
SQRT_RE = re.compile(r"\\sqrt\{(\d+)\}")
NUM_RE = re.compile(r"(?<![A-Za-z0-9_.])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_])")
# RHS of "=" including numbers, fractions, simple roots, pi multiples
EQ_RHS_RE = re.compile(
    r"=\s*(\\?(?:d|t)?frac\{-?\d+\}\{-?\d+\}|-?\d*\\sqrt\{\d+\}|-?\d*\\pi(?:/\d+)?|-?\d+(?:\.\d+)?(?:/\d+)?)"
)

TRIVIAL = {"0", "1", "2", "-1", "-2", "3", "4", "5", "10", "1/2", "-1/2", "1/3", "1/4"}

def parse_numeric_val(atom):
    try:
        if "/" in atom:
            a, b = atom.split("/")
            return float(Fraction(int(a), int(b)))
        return float(atom)
    except Exception:
        return None

def canon_atom(raw):
    raw = raw.strip()
    if not raw:
        return None
    m = FRAC_RE.fullmatch(raw)
    if m:
        num, den = int(m.group(1)), int(m.group(2))
        if den == 0 or abs(num) > 10**7 or abs(den) > 10**7:
            return None
        f = Fraction(num, den)
        return f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)
    if "\\sqrt" in raw or "\\pi" in raw:
        s = re.sub(r"\s+", "", raw)
        if s in ("\\sqrt{2}", "\\sqrt{3}", "\\pi"):
            return None
        return s
    if "/" in raw:
        parts = raw.split("/")
        if len(parts) == 2:
            try:
                num, den = int(parts[0]), int(parts[1])
                if den == 0 or abs(num) > 10**7 or abs(den) > 10**7:
                    return None
                f = Fraction(num, den)
                return f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)
            except Exception:
                return None
    try:
        if "." in raw:
            val = float(raw)
            if abs(val) > 10**7: return None
            if abs(val - round(val)) < 1e-9:
                return str(int(round(val)))
            f = Fraction(val).limit_denominator(1000)
            if abs(float(f) - val) < 1e-6:
                return f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)
            return f"{val:.4g}"
        else:
            val = int(raw)
            if abs(val) > 10**7: return None
            return str(val)
    except Exception:
        return None

def build_strict_exclude(problem, gold):
    ex_str = set(TRIVIAL)
    ex_float = set()
    for txt in (problem, str(gold)):
        for m in FRAC_RE.finditer(txt):
            c = canon_atom(m.group(0))
            if c: ex_str.add(c)
        for m in NUM_RE.finditer(txt):
            c = canon_atom(m.group(1))
            if c: ex_str.add(c)
        for m in SQRT_RE.finditer(txt):
            ex_str.add(f"\\sqrt{{{m.group(1)}}}")
    cg = canon_atom(str(gold).strip())
    if cg: ex_str.add(cg)
    # Also exclude float equivalents & negations of gold
    for s in list(ex_str):
        v = parse_numeric_val(s)
        if v is not None:
            ex_float.add(round(v, 5))
    gv = parse_numeric_val(cg) if cg else None
    if gv is not None:
        ex_float.add(round(gv, 5))
        ex_float.add(round(-gv, 5))
    return ex_str, ex_float

def is_excluded(atom, ex_str, ex_float):
    if atom in ex_str:
        return True
    v = parse_numeric_val(atom)
    if v is not None and round(v, 5) in ex_float:
        return True
    return False

def extract_atoms_with_pos(text, ex_str, ex_float, max_pos_frac=0.90):
    # Strictly exclude final 10% of pre-boxed text too, to guarantee ZERO final-answer echo!
    pre = strip_boxed_tail(text)
    L = max(len(pre), 1)
    cutoff = int(L * max_pos_frac)
    found = {}
    for m in EQ_RHS_RE.finditer(pre):
        if m.start() > cutoff:
            continue
        c = canon_atom(m.group(1))
        if c and not is_excluded(c, ex_str, ex_float):
            if c not in found:
                found[c] = m.start() / L
    for m in FRAC_RE.finditer(pre):
        if m.start() > cutoff:
            continue
        c = canon_atom(m.group(0))
        if c and not is_excluded(c, ex_str, ex_float):
            if c not in found:
                found[c] = m.start() / L
    return found

def run_direction(src, tgt, label, max_pos_frac=0.90):
    pids = sorted(tgt.keys())
    vmap = {}
    vmap_compact = {}

    for pid in pids:
        prob = tgt[pid]["problem"]
        gold = tgt[pid]["gold"]
        ex_str, ex_float = build_strict_exclude(prob, gold)

        s_samples = src[pid]["samples"]
        n_s = len(s_samples)
        p_s = sum(gr for _, gr in s_samples) / n_s

        counts = Counter()
        wins = Counter()
        pos_sum = defaultdict(float)

        for txt, gr in s_samples:
            atoms = extract_atoms_with_pos(txt, ex_str, ex_float, max_pos_frac=max_pos_frac)
            for a, pos in atoms.items():
                counts[a] += 1
                wins[a] += gr
                pos_sum[a] += pos

        stones, traps = [], []
        for a, cnt in counts.items():
            if cnt < 2:
                continue
            v = (wins[a] + 0.5) / (cnt + 1.0)
            lift = v - p_s
            mp = pos_sum[a] / cnt
            if v >= 0.78 and wins[a] >= 3:
                stones.append((a, round(v, 3), round(lift, 3), cnt, round(mp, 3)))
            elif v <= 0.25 and (cnt - wins[a]) >= 2 and lift <= -0.08:
                traps.append((a, round(v, 3), round(lift, 3), cnt, round(mp, 3)))

        stones.sort(key=lambda x: (-x[1], -x[3]))
        traps.sort(key=lambda x: (x[1], -x[3]))
        stones = stones[:4]
        traps = traps[:4]
        vmap[pid] = {"p_s": p_s, "stones": stones, "traps": traps, "ex": (ex_str, ex_float)}
        vmap_compact[pid] = {
            "s": [[a, int(round(v*100))] for a, v, *_ in stones],
            "t": [[a, int(round(v*100))] for a, v, *_ in traps],
        }

    gz = zlib.compress(json.dumps(vmap_compact, separators=(",", ":")).encode(), level=9)

    # Evaluate on target
    stone_win, stone_tot, stone_base, stone_pos = 0, 0, [], []
    trap_win, trap_tot, trap_base, trap_pos, trap_saved = 0, 0, [], [], []
    aucs = []
    frontier_tot, frontier_fire = 0, 0

    # Vote tests on target (16 rollouts): plain Maj@16 vs vmap-weighted Maj@16
    maj_right_cnt = 0
    vmaj_right_cnt = 0
    blind_tot, blind_solvable, blind_flipped_right, blind_flipped_wrong = 0, 0, 0, 0
    blind_has_stone, blind_missed_stone = 0, 0

    # Localization stats on failed rollouts
    fail_tot, fail_localized = 0, 0
    fail_cut_pos = []

    for pid in pids:
        t_samples = tgt[pid]["samples"]
        n_t = len(t_samples)
        wins_t = sum(gr for _, gr in t_samples)
        p_t = wins_t / n_t
        is_frontier = (0 < wins_t < n_t)
        if is_frontier: frontier_tot += 1

        stone_map = {a: v for a, v, *_ in vmap[pid]["stones"]}
        trap_map = {a: -(1.0 - v) for a, v, *_ in vmap[pid]["traps"]}
        ex_str, ex_float = vmap[pid]["ex"]

        scores, labels = [], []
        plain_votes = Counter()
        vmap_votes = defaultdict(float)
        ans_grade = {}
        fired = False
        had_blind_miss = False

        for txt, gr in t_samples:
            atoms = extract_atoms_with_pos(txt, ex_str, ex_float, max_pos_frac=max_pos_frac)
            s_hits = [atoms[a] for a in atoms if a in stone_map]
            t_hits = [atoms[a] for a in atoms if a in trap_map]
            if s_hits:
                stone_tot += 1; stone_win += gr
                stone_base.append(p_t); stone_pos.append(min(s_hits))
                fired = True
            if t_hits:
                trap_tot += 1; trap_win += gr
                trap_base.append(p_t); trap_pos.append(min(t_hits))
                trap_saved.append(1.0 - min(t_hits))
                fired = True

            if gr == 0:
                fail_tot += 1
                if t_hits:
                    fail_localized += 1
                    fail_cut_pos.append(min(t_hits))
                elif s_hits:
                    fail_localized += 1
                    fail_cut_pos.append(max(s_hits))
                if vmap[pid]["stones"] and not s_hits:
                    had_blind_miss = True

            sc = sum(stone_map[a] for a in atoms if a in stone_map) + sum(trap_map[a] for a in atoms if a in trap_map)
            scores.append(sc); labels.append(gr)

            b = extract_boxed(txt)
            if b is not None:
                plain_votes[b] += 1
                # Weight each rollout by exp(1.5 * sc) clipped
                w = math.exp(max(-3.0, min(3.0, 1.5 * sc)))
                vmap_votes[b] += w
                ans_grade[b] = max(ans_grade.get(b, 0), gr)

        p_right = bool(ans_grade.get(plain_votes.most_common(1)[0][0], 0)) if plain_votes else False
        v_right = bool(ans_grade.get(max(vmap_votes.items(), key=lambda kv: kv[1])[0], 0)) if vmap_votes else False
        if p_right: maj_right_cnt += 1
        if v_right: vmaj_right_cnt += 1
        if not p_right:
            blind_tot += 1
            if wins_t > 0: blind_solvable += 1
            if v_right: blind_flipped_right += 1
            if vmap[pid]["stones"]: blind_has_stone += 1
            if had_blind_miss: blind_missed_stone += 1
        elif not v_right:
            blind_flipped_wrong += 1

        if is_frontier:
            if fired: frontier_fire += 1
            if len(set(scores)) > 1:
                pos = [sc for sc, y in zip(scores, labels) if y == 1]
                neg = [sc for sc, y in zip(scores, labels) if y == 0]
                wins_auc = sum((1.0 if p > n else 0.5 if p == n else 0.0) for p in pos for n in neg)
                aucs.append(wins_auc / (len(pos) * len(neg)))

    return {
        "direction": label,
        "max_pos_frac": max_pos_frac,
        "vmap_kb_scaled_1983": round(len(gz)/300*1983/1024, 2),
        "atlas_has_stones": sum(1 for p in pids if vmap[p]["stones"]),
        "atlas_has_traps": sum(1 for p in pids if vmap[p]["traps"]),
        "stone_hits": stone_tot,
        "stone_win_rate": round(stone_win/max(stone_tot,1), 4),
        "stone_lift": round(stone_win/max(stone_tot,1) - float(np.mean(stone_base)), 4) if stone_base else None,
        "stone_median_pos": round(float(np.median(stone_pos)), 3) if stone_pos else None,
        "trap_hits": trap_tot,
        "trap_early_abort_precision_wrong": round((trap_tot - trap_win)/max(trap_tot,1), 4),
        "trap_lift": round(trap_win/max(trap_tot,1) - float(np.mean(trap_base)), 4) if trap_base else None,
        "trap_mean_tail_saved": round(float(np.mean(trap_saved)), 3) if trap_saved else None,
        "frontier_fire_frac": f"{frontier_fire}/{frontier_tot} ({100*frontier_fire/max(frontier_tot,1):.1f}%)",
        "within_prob_auc": round(float(np.mean(aucs)), 4) if aucs else None,
        "within_prob_auc_n": len(aucs),
        "maj16_plain_acc": round(maj_right_cnt / len(pids), 4),
        "maj16_vmap_acc": round(vmaj_right_cnt / len(pids), 4),
        "vote_flips_right_vs_wrong": f"+{blind_flipped_right} / -{blind_flipped_wrong}",
        "blindspots": {
            "total": blind_tot,
            "solvable_pass16_gt0": blind_solvable,
            "has_vmap_stones": blind_has_stone,
            "failed_missing_stones": blind_missed_stone,
        },
        "failed_rollout_localization": {
            "localized_frac": round(fail_localized / max(fail_tot, 1), 4),
            "median_cut_pos": round(float(np.median(fail_cut_pos)), 3) if fail_cut_pos else None,
        }
    }

teacher = load_files([
    ("teacher_7b", "simplerl", "0.7"),
    ("teacher_7b", "simplerl", "1.0"),
    ("teacher_7b", "harness", "0.7"),
    ("teacher_7b", "harness", "1.0"),
])
stud = load_files([
    ("student_1.7b", "simplerl", "0.3"),
    ("student_1.7b", "simplerl", "0.5"),
    ("student_1.7b", "simplerl", "0.7"),
    ("student_1.7b", "simplerl", "1.0"),
])


def stones(src,pid,prob,gold,cut=0.9):
    ex=build_strict_exclude(prob,gold); c,w,p=Counter(),Counter(),defaultdict(float)
    for t,g in src[pid]["samples"]:
        for a,q in extract_atoms_with_pos(t,*ex,max_pos_frac=cut).items(): c[a]+=1; w[a]+=g; p[a]+=q
    r=[(a,(w[a]+.5)/(c[a]+1),c[a]) for a in c if c[a]>=2 and (w[a]+.5)/(c[a]+1)>=.78 and w[a]>=3]
    return ex,{a for a,_,_ in sorted(r,key=lambda x:(-x[1],-x[2]))[:4]}
def look(src,tgt,name):
    never=nstone=0; f=fh=0; bf=bh=0; allf=allh=0; solv=0
    for pid,x in tgt.items():
        ex,S=stones(src,pid,x["problem"],x["gold"]); W=sum(g for _,g in x["samples"]); v=Counter(extract_boxed(t) for t,_ in x["samples"] if extract_boxed(t)); top=v.most_common(1)[0][0] if v else None
        blind=not any(g for t,g in x["samples"] if extract_boxed(t)==top)
        if W==0: never+=1; nstone+=bool(S); solv+=any(g for _,g in src[pid]["samples"])
        for t,g in x["samples"]:
            if g: continue
            h=bool(S & set(extract_atoms_with_pos(t,*ex,max_pos_frac=.9))); allf+=1; allh+=h
            if S: f+=1; fh+=h
            if S and blind: bf+=1; bh+=h
    print(name,"| never solved",never,"of them with a milestone",nstone,"solved by the source",solv,"| failed answers",allf,"touch a milestone",round(100*allh/allf,1),"% | where milestones exist",round(100*fh/max(f,1),1),"% of",f,"| blind spots with milestones: failed",bf,"touch",round(100*bh/max(bf,1),1),"%")
look(teacher,stud,"7B->1.7B"); look(stud,teacher,"1.7B->7B")
