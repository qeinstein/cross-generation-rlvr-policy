"""GSM8K marked by hand (PREREGISTERED_FAMILIES.md, PREREGISTERED_MIX.md).

sheet: blind sheets. Two arms (R and S, or R and M) on 150 random problems (seed 0), plus every cut-off answer of them and of A in which the right number stands. key.json says which arm is which; the marker does not get it.
count: the marks (marks.json: {code: {"mark": 0 or 1, "said", "note"}}) against `number_right`, and the corrected difference to R with its 97.5% interval."""
import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import other_family as of  # noqa: E402


def has(text: str, gold: str) -> bool:
    return re.search(r"(?<![\d.])" + re.escape(gold.replace(",", "")) + r"(?!\.?\d)", text.replace(",", "")) is not None


def arms(a: argparse.Namespace, ids: list[str]) -> dict[str, dict]:
    out = {}
    for k in ("R", a.arm, "A"):
        f = next(p for d in a.judged for p in [Path(d) / f"judged_{k}.json.gz"] if p.exists()); out[k] = {x["id"]: x["samples"][0] for x in of.load(f)}; assert set(out[k]) == set(ids), f
    return out


def sheet(a: argparse.Namespace) -> None:
    P = {p["id"]: p for p in of.load(Path(a.problems))["problems"]}; ids = list(P); pick = set(random.Random(0).sample(ids, 150)); items, key, blocks, O = [], {}, [], Path(a.out); (O / "long").mkdir(parents=True, exist_ok=True)
    for k, rows in arms(a, ids).items():
        for i in ids:
            cut = rows[i]["finish"] == "length"; rnd = k != "A" and i in pick
            if rnd or cut and has(rows[i]["text"], P[i]["gold"]):
                items.append((k, i, rows[i]["text"], cut, rnd))
    random.Random(1).shuffle(items)
    for n, (k, i, text, cut, rnd) in enumerate(items):
        c = f"x{n:03d}"; key[c] = {"arm": k, "id": i, "cut": cut, "random150": rnd}; t = text.strip()
        if len(t) > 3000:
            (O / f"long/{c}.txt").write_text(text); t = f"{t[:2000]}\n[... {len(t) - 2800} characters left out; whole text in long/{c}.txt ...]\n{t[-800:]}"
        q = P[i]["prompt"].split("Question:\n", 1)[-1].split("\nAnswer:")[0].strip(); blocks.append(f"=== {c} | right result: {P[i]['gold']} | {'CUT OFF at the length limit' if cut else 'ended by itself'}\nPROBLEM: {q}\nANSWER:\n{t}\n")
    (O / "key.json").write_text(json.dumps(key))
    for j in range(0, len(blocks), 75):
        (O / f"sheet_{j // 75}.txt").write_text("\n".join(blocks[j:j + 75]))
    print(len(blocks), "answers", {k: sum(v["arm"] == k for v in key.values()) for k in ("R", a.arm, "A")})


def count(a: argparse.Namespace) -> dict:
    O = Path(a.out); key, m = (json.loads((O / f).read_text()) for f in ("key.json", "marks.json")); assert set(key) == set(m), (len(key), len(m)); gold = {p["id"]: p["gold"] for p in of.load(Path(a.problems))["problems"]}; ids = list(gold); X = a.arm
    auto = {k: {i: float(of.number_right(x["text"], gold[i], x["finish"])) for i, x in r.items()} for k, r in arms(a, ids).items()}; pick = lambda k, what: {v["id"]: float(m[c]["mark"]) for c, v in key.items() if v["arm"] == k and v[what]}  # noqa: E731
    hand, cut = {k: pick(k, "random150") for k in ("R", X)}, {k: pick(k, "cut") for k in auto}; p = list(hand["R"]); assert set(p) == set(hand[X]) and len(p) == 150
    for c, v in key.items():
        if m[c]["mark"] != auto[v["arm"]][v["id"]]:
            print("DIFFERS", c, v["arm"], v["id"], "gold", gold[v["id"]], "hand", m[c]["mark"], "said", m[c]["said"], "cut off" if v["cut"] else "", m[c]["note"][:100])
    fix = {k: {i: cut[k].get(i, r[i]) for i in ids} for k, r in auto.items()}; z = 100 * np.array([fix[X][i] - fix["R"][i] for i in ids]); err = 100 * np.array([(hand[X][i] - fix[X][i]) - (hand["R"][i] - fix["R"][i]) for i in p])
    r = np.random.default_rng(0); d = r.integers(150, size=(10000, 150)); D = r.integers(len(ids), size=(10000, len(ids))); lo, hi = np.quantile(z[D].mean(1) + err[d].mean(1), (0.0125, 0.9875)); mean = lambda v: round(100 * float(np.mean(list(v.values()))), 1)  # noqa: E731
    res = {"150 by hand": {k: mean(v) for k, v in hand.items()}, "150 automatic": {k: mean({i: auto[k][i] for i in p}) for k in hand}, "all automatic": {k: mean(v) for k, v in auto.items()}, "all, cut-off ones by hand": {k: mean(v) for k, v in fix.items()}, f"{X} - R corrected": [round(float(z.mean() + err.mean()), 2), round(float(lo), 2), round(float(hi), 2)]}
    print(json.dumps(res, indent=1)); return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=("sheet", "count")); ap.add_argument("problems"); ap.add_argument("out"); ap.add_argument("judged", nargs="+", help="folders with judged_*.json.gz; the first that has an arm gives it"); ap.add_argument("--arm", default="S"); a = ap.parse_args(); {"sheet": sheet, "count": count}[a.what](a)
