"""Blind marks by hand for PREREGISTERED_PRACTICE.md, statement 2: K (the practised model) against R (its own normal RL).

sheet: 150 random problems (seed 0) for K and R in each of the four exams, plus every cut-off answer of the two (the rule asks only for those that hold the right result; all of them is stricter and needs no search).
       Mixed, cut into parts for the markers. Every part also holds some answers of its neighbour, to see how far two markers agree. key.json says what is what; no marker gets it.
count: part_*/marks.json ({code: {"mark": 0 or 1, "said", "note"}}) into the file for `practice.py verdict --hand`, and every place where the hand and the automatic marking differ."""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import other_family as of  # noqa: E402

EXAMS = [(s, w) for s in ("gsm", "math") for w in ("greedy", "makers")]


def sheet(a: argparse.Namespace) -> None:
    P = {s: {p["id"]: p for p in of.load(Path(f))["problems"]} for s, f in (("gsm", a.gsm), ("math", a.math))}; items = []
    for s, w in EXAMS:
        pick = set(random.Random(0).sample(list(P[s]), 150))
        for k in "KR":
            rows = of.load(Path(a.exam) / f"{s}_{w}_{k}.json.gz"); assert [x["id"] for x in rows] == list(P[s])
            items += [{"set": s, "way": w, "arm": k, "id": x["id"], "random150": x["id"] in pick, "cut": x["samples"][0]["finish"] == "length", "text": x["samples"][0]["text"]} for x in rows if x["id"] in pick or x["samples"][0]["finish"] == "length"]
    random.Random(1).shuffle(items); key, blocks = {}, []
    for n, x in enumerate(items):
        c = f"x{n:04d}"; key[c] = {k: v for k, v in x.items() if k != "text"}; p = P[x["set"]][x["id"]]; q = p["prompt"].split("Question:\n", 1)[-1].split("\nAnswer:")[0].strip()
        blocks.append((c, p["gold"], "CUT OFF at the length limit" if x["cut"] else "ended by itself", q, x["text"]))
    O = Path(a.out); size = -(-len(blocks) // a.parts); own = [blocks[i:i + size] for i in range(0, len(blocks), size)]; O.mkdir(parents=True); (O / "key.json").write_text(json.dumps(key))
    for j, part in enumerate(own):
        d = O / f"part_{j}"; (d / "long").mkdir(parents=True); part = part + random.Random(j).sample(own[(j + 1) % len(own)], a.twice); random.Random(100 + j).shuffle(part); shown = []
        for c, gold, end, q, t in part:
            t = t.strip()
            if len(t) > 4000:
                (d / f"long/{c}.txt").write_text(t); t = f"{t[:2400]}\n[... {len(t) - 3400} characters left out; whole text in long/{c}.txt ...]\n{t[-1000:]}"
            shown.append(f"=== {c} | right result: {gold} | {end}\nPROBLEM: {q}\nANSWER:\n{t}\n")
        for i in range(0, len(shown), 40):
            (d / f"sheet_{i // 40}.txt").write_text("\n".join(shown[i:i + 40]))
        print(d.name, len(part), "answers,", sum(len(x) for x in shown) // 1000, "thousand characters")
    print(len(blocks), "answers", {f"{s} {w} {k}": sum((v["set"], v["way"], v["arm"]) == (s, w, k) for v in key.values()) for s, w in EXAMS for k in "KR"})


def count(a: argparse.Namespace) -> dict:
    O = Path(a.out); key = json.loads((O / "key.json").read_text()); parts = [json.loads(p.read_text()) for p in sorted(O.glob("part_*/marks.json"))]; seen: dict = {}; gold = {p["id"]: p["gold"] for f in (a.gsm, a.math) for p in of.load(Path(f))["problems"]}
    for m in parts:
        for c, x in m.items():
            assert x["mark"] in (0, 1), (c, x); seen.setdefault(c, []).append(x)
    assert set(seen) == set(key), (len(seen), len(key), sorted(set(key) - set(seen))[:5])
    twice = [v for v in seen.values() if len(v) > 1]; print(f"{len(twice)} answers were marked twice, {sum(v[0]['mark'] == v[1]['mark'] for v in twice)} alike"); fixed = json.loads((O / "settled.json").read_text()) if (O / "settled.json").exists() else {}
    for c, v in seen.items():
        if len({x["mark"] for x in v}) > 1 and c not in fixed:
            print("SETTLE", c, key[c], v)
    mark = {c: fixed.get(c, v[0]["mark"]) for c, v in seen.items()}; hand: dict = {}
    for s, w in EXAMS:
        for k in "KR":
            rows = {x["id"]: x["samples"][0] for x in of.load(Path(a.exam) / f"{s}_{w}_{k}.json.gz")}
            for c, v in key.items():
                if (v["set"], v["way"], v["arm"]) != (s, w, k):
                    continue
                for what, name in (("random150", f"{s} {w} {k}"), ("cut", f"{s} {w} {k} cut")):
                    hand.setdefault(name, {})
                    if v[what]:
                        hand[name][v["id"]] = mark[c]
                x = rows[v["id"]]; auto = of.number_right(x["text"], gold[v["id"]], x["finish"]) if s == "gsm" else of.kinder(x["text"], gold[v["id"]], x["finish"])
                if int(auto) != mark[c]:
                    print("DIFFERS", c, s, w, k, v["id"], "gold", gold[v["id"]], "| hand", mark[c], "| said", seen[c][0]["said"], "| cut off" if v["cut"] else "|", str(seen[c][0]["note"])[:110])
    (O / "hand.json").write_text(json.dumps(hand)); print({k: (len(v), sum(v.values())) for k, v in hand.items()}); return hand


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=("sheet", "count")); ap.add_argument("exam", help="folder with the exam files"); ap.add_argument("gsm"); ap.add_argument("math"); ap.add_argument("out")
    ap.add_argument("--parts", type=int, default=6); ap.add_argument("--twice", type=int, default=15); a = ap.parse_args(); {"sheet": sheet, "count": count}[a.what](a)
