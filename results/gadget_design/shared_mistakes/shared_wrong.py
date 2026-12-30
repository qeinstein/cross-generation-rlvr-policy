"""When two families are both wrong on the same problem, do they give the same wrong final answer? Answers read as in the study; cut-off answers without a number are left out."""
import gzip, json, re, sys, random
from pathlib import Path
R = Path("results/families"); C = Path.home() / ".cache/rlvr_tmp/colab/votes_out"
def load(p): return {x["id"]: x["samples"][0] for x in json.load(gzip.open(p))}
def num(t):
    t = t.split("\n\nQuestion")[0]; b = re.findall(r"\\boxed\{([^{}]*)\}", t); s = b[-1] if b else t
    m = re.findall(r"-?\d[\d,]*\.?\d*", s); return m[-1].replace(",", "").rstrip(".") if m else None
def look(name, sets):
    print("\n" + name); ks = list(sets)
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            A, B = sets[a], sets[b]; both = [k for k in A if k in B and not A[k]["right"] and not B[k]["right"]]; p = [(num(A[k]["text"]), num(B[k]["text"])) for k in both]; p = [(x, y) for x, y in p if x and y]
            same = sum(x == y for x, y in p) / max(1, len(p)); r = random.Random(0); ys = [y for _, y in p]; ch = []
            for _ in range(200): r.shuffle(ys); ch.append(sum(x == y for (x, _), y in zip(p, ys)) / max(1, len(p)))
            print(f"  {a:14s} {b:14s} both wrong {len(p):4d}   same wrong answer {100*same:5.1f}%   by chance {100*sum(ch)/len(ch):4.1f}%")
g = lambda f, k: load(next(p for p in (C / f"{f}_gsm/judged_{k}.json.gz", R / f"{f}_gsm/judged_{k}.json.gz") if p.exists()))
look("GSM8K, greedy", {"Llama plain": g("llama", "A"), "Llama RL": g("llama", "R"), "Mistral plain": g("mistral", "A"), "Mistral RL": g("mistral", "R")})
m = lambda f, k: load(C / f / f"judged_{k}.json.gz")
look("MATH, greedy", {"Llama plain": m("llama", "A"), "Llama RL": m("llama", "R"), "Mistral plain": m("mistral", "A"), "Mistral RL": m("mistral", "R")})
