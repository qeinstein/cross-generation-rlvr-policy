#!/usr/bin/env python3
"""Apply the locked Gate 1 rule (PREREGISTERED_V2.json) to saved generations. CPU only.

  python scripts/analyze_v2.py dev  --student student_1.7b --rast rast_7b_1.7b     # held-out scores, used for choices
  python scripts/analyze_v2.py gate --student student_1.7b --rast rast_7b_1.7b \\
      --port port --sft sft --dpo dpo --suite confirm

`gate` takes each arm's temperature from the held-out scores by itself, so no setting can be picked on the test set.
Adapter arms are named NAME_s42, NAME_s123, NAME_s456. Grades use grader v2 and are cached next to the generations.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "scripts")]

import step1_teacher_eval_audit as audit  # noqa: E402
from eval_v2 import DEV, n_samples  # noqa: E402
from src.eval_harness import code_suites  # noqa: E402

SEEDS = (42, 123, 456)
TEMPS = (0.0, 0.3, 0.5, 0.7, 1.0)
N_VARIANTS = {"port": 4, "sft": 2, "dpo": 3}
GRID = {"base": [(p, t) for p in ("simplerl", "harness") for t in TEMPS]}


def grade_file(path: Path) -> dict:
    """Per-problem list of 0/1 grades, plus the share of answers cut off at the limit."""
    cache = path.parent.parent / "grades_v2" / path.name.replace(".json.gz", ".json")
    sha = audit.file_hash(path)
    if cache.exists():
        have = json.loads(cache.read_text())
        if have["file_sha"] == sha if "file_sha" in have else cache.stat().st_mtime >= path.stat().st_mtime:
            return have
    with gzip.open(path, "rt", encoding="utf-8") as f:
        d = json.load(f)
    prompt = d.get("prompt", "simplerl")
    if d.get("stage") in code_suites.SUITES:
        grades = code_suites.grade(d["stage"], prompt, d["rows"])
    else:
        grades = [[grade(s["text"], r["gold"], prompt) for s in r["samples"]] for r in d["rows"]]
    out = {"ids": [r["id"] for r in d["rows"]], "grades": grades,
           "cut_off": float(np.mean([s["finish"] == "length" for r in d["rows"] for s in r["samples"]])),
           "max_tokens": d["max_tokens"], "adapter_sha": d.get("adapter_sha"), "file_sha": sha}
    cache.parent.mkdir(exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


def grade_many(paths: list[Path]) -> dict[Path, float]:
    """Mean accuracy per file, graded in parallel."""
    # One code file at a time: its answers already run side by side, and extra load would cause false timeouts.
    code = [p for p in paths if p.name.split("__")[1] in code_suites.SUITES]
    if code:
        rest = [p for p in paths if p not in code]
        return {p: float(np.mean([np.mean(x) for x in grade_file(p)["grades"]])) for p in code} | (
            grade_many(rest) if rest else {})
    with ProcessPoolExecutor(mp_context=get_context("spawn")) as ex:
        return {p: float(np.mean([np.mean(x) for x in g["grades"]])) for p, g in zip(paths, ex.map(grade_file, paths))}


def grade(text: str, gold, prompt: str) -> int:
    """Grader v2 on the last \\boxed{} answer. The simple prompt does not ask for a box, so there the answer may also
    follow "answer is", or be the last number, as in SimpleRL's own evaluation."""
    from src.eval_harness.math_grader_v2 import grade_v2, math_answers_match_v2

    if prompt == "olmo":  # "Answer: ..." on its own line, with or without bold and $ signs
        lines = re.findall(r"^[\s*#]*answer\s*:\s*(.+)$", text, re.I | re.M)
        if lines:
            answer = lines[-1].strip().strip("*").strip()
            if "\\boxed" in answer:
                return int(grade_v2(answer, gold))
            bare = re.fullmatch(r"\$+([^$]+)\$+\.?|\\\((.+?)\\\)\.?|\\\[(.+?)\\\]\.?", answer)
            direct = next(g for g in bare.groups() if g) if bare else answer.rstrip(".")
            # else read it like any sentence: "5 cm", "The answer is 5", "$5$ (five)"
            return int(math_answers_match_v2(direct, gold)
                       or math_answers_match_v2(stated_answer(f"The answer is {answer}"), gold))
    if prompt not in ("abel", "olmo") or "\\boxed" in text:
        return int(grade_v2(text, gold))
    return int(math_answers_match_v2(stated_answer(text), gold))


def stated_answer(text: str) -> str | None:
    """What follows the last "answer is" or "answer:": the first formula between $ signs, else the words up to the end of the
    sentence, cut where prose begins ("5 apples" -> "5"). Without any, the last number in the text."""
    math = r"\$\$(.+?)\$\$|\$(.+?)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]"
    for m in reversed(list(re.finditer(r"answer is|answer\s*:", text, re.I))):
        rest = re.split(r"\n\s*\n", text[m.end():].lstrip(" :*\n"), maxsplit=1)[0]
        first = re.search(math, rest, re.S)
        sentence = re.split(r"\.(?=\s|$)|\n", rest, maxsplit=1)[0]
        # LaTeX commands are not prose; blank them out, keeping every position
        plain = re.sub(r"\\[A-Za-z]+(?:\{[A-Za-z ]*\})?", lambda c: " " * len(c.group(0)), sentence)
        prose = re.search(r"[A-Za-z]{2,}", plain)
        lead = (sentence[:prose.start()] if prose else sentence).strip(" ,;:*=$")
        if first and not re.search(r"[\d\\]", rest[:first.start()]):
            return next(g for g in first.groups() if g).strip()
        if lead and (re.search(r"[\d\\]", lead) or not prose):
            return lead
        number = re.search(r"-?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:/\d+)?", sentence)
        if number:
            return number.group(0).rstrip(",")
    return audit.last_number(text)


def gen_path(model: str, suite: str, prompt: str, temp: float, tag: str = "") -> Path:
    n = n_samples(suite, "+" in model)
    return audit.OUT_DIR / "generations" / f"{model}__{suite}__{prompt}__T{temp}__s42{tag}{audit.n_tag(n, temp)}.json.gz"


def arm_paths(arm: str, name: str, args, suite: str, prompt: str, temp: float) -> list[Path]:
    """One file per adapter seed; a single file for base and RAST."""
    if arm == "base":
        return [gen_path(args.student, suite, prompt, temp)]
    if arm == "rast":
        return [gen_path(args.rast, suite, prompt, temp, tag="__lam1")]
    return [gen_path(f"{args.student}+{name}_s{s}", suite, prompt, temp) for s in SEEDS]


def matrix(paths: list[Path], ids: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    """(seeds, problems) mean accuracy, with every row in the same problem order."""
    rows = []
    for p in paths:
        g = grade_file(p)
        ids = ids or g["ids"]
        by = {i: float(np.mean(v)) for i, v in zip(g["ids"], g["grades"])}
        if len(by) != len(ids) or set(by) != set(ids):
            sys.exit(f"{p.name} covers different problems")
        rows.append([by[i] for i in ids])
    return np.array(rows), ids


def draws(m: np.ndarray, prob_idx: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap means: shared problem draws (paired), independent seed draws."""
    s = rng.integers(0, len(m), (len(prob_idx), len(m)))
    return np.array([m[si].mean(0)[pi].mean() for si, pi in zip(s, prob_idx)])


def preference(acc: float, prompt: str, temp: float) -> tuple:
    """Sort key for held-out choices, the same everywhere: accuracy, then the chat prompt, then the lower temperature."""
    return round(acc, 9), prompt in ("simplerl", "code_chat"), -temp


def pick(arm: str, name: str, args) -> tuple[str, float, float]:
    best = None
    grid = GRID.get(arm, [("simplerl", t) for t in TEMPS])
    for prompt, temp in grid:
        paths = arm_paths(arm, name, args, "dev", prompt, temp)
        missing = [p.name for p in paths if not p.exists()]
        if missing:
            sys.exit(f"{arm}: held-out runs missing, cannot choose a temperature: {missing}")
        acc = float(matrix(paths)[0].mean())
        if best is None or preference(acc, prompt, temp) > preference(best[2], *best[:2]):
            best = (prompt, temp, acc)
    return best


def cmd_variant(args) -> None:
    """Print the best build settings for one arm: held-out accuracy with seed 42, averaged over T=0.7 and T=1.0."""
    names = sorted({p.name.split("__")[0].split("+")[1] for p in (audit.OUT_DIR / "generations").glob(
        f"{args.student}+{args.arm}_*_s42__dev__*.json.gz") if not re.search(r"_r\d+_s42__", p.name)})  # not the rank sweep
    if len(names) != N_VARIANTS[args.arm]:
        sys.exit(f"{args.arm}: expected {N_VARIANTS[args.arm]} variants, found {names}")
    acc = {}
    for name in names:
        ps = [audit.OUT_DIR / "generations" / f"{args.student}+{name}__dev__simplerl__T{t}__s42.json.gz" for t in (0.7, 1.0)]
        acc[name.removesuffix("_s42")] = float(np.mean([matrix([p])[0].mean() for p in ps]))
    print({k: round(100 * v, 1) for k, v in acc.items()}, file=sys.stderr)
    print(max(acc, key=acc.get))


def cmd_tune(args) -> None:
    """Print the best of several builds (seed 42), each at its own best held-out temperature. A tie goes to the first.

    4 samples per problem at every temperature, for every build of every method.
    """
    acc = {}
    for name in args.names:
        ps = {t: audit.OUT_DIR / "generations" / f"{args.student}+{name}_s42__dev__{args.prompt}__T{t}__s42.json.gz" for t in TEMPS}
        missing = [p.name for p in ps.values() if not p.exists()]
        if missing:
            sys.exit(f"{name}: held-out runs missing: {missing}")
        got = {t: matrix([p])[0] for t, p in ps.items()}
        best = max(TEMPS, key=lambda t: preference(float(got[t].mean()), args.prompt, t))
        acc[name] = round(float(got[best].mean()), 9)
        print(f"{name}: best T={best}, " + " ".join(f"{t}:{100 * float(m.mean()):.1f}" for t, m in got.items()), file=sys.stderr)
    print(max(acc, key=acc.get))


def cmd_setting(args) -> None:
    """Print PROMPT:TEMP chosen on held-out problems for one arm."""
    prompt, temp, acc = pick(args.arm, args.arm, args)
    print(f"{args.arm}: {prompt} T={temp}, held-out {100 * acc:.1f}", file=sys.stderr)
    print(f"{prompt}:{temp}")


def found(spec: str, suite: str) -> dict[tuple[str, float], list[Path]]:
    """All complete runs of an arm: {(prompt, temperature): one file per adapter seed}. '*' in spec = the three seeds."""
    names = [spec.replace("*", str(s)) for s in SEEDS] if "*" in spec else [spec]
    runs: dict[tuple[str, float], dict[str, Path]] = {}
    other = set()
    for name in names:
        for p in (audit.OUT_DIR / "generations").glob(f"{name}__{suite}__*.json.gz"):
            m = re.fullmatch(r"(\w+?)__T([\d.]+)__s42(?:__lam1)?(__n\d+)?", p.name[len(f"{name}__{suite}__"):-8])
            if m and (m.group(3) or "") == audit.n_tag(n_samples(suite, "+" in name), float(m.group(2))):
                runs.setdefault((m.group(1), float(m.group(2))), {})[name] = p
            elif m:
                other.add(p.name)
    done = {k: [v[n] for n in names] for k, v in runs.items() if len(v) == len(names)}
    # T=0 files carry no sample count, so on their own they would look like the only temperature that was tried
    if done and other and all(t == 0 for _, t in done):
        sys.exit(f"{spec}: only T=0 has the expected number of samples; the others were run with another --n: {sorted(other)[:3]}")
    return done


def cmd_best(args) -> None:
    """Print PROMPT:TEMP with the best held-out score among all finished runs of one arm."""
    dev = {k: round(float(matrix(ps)[0].mean()), 9) for k, ps in found(args.spec, args.suite).items()}
    if not dev:
        sys.exit(f"no {args.suite} runs for {args.spec}")
    prompt, temp = max(dev, key=lambda k: preference(dev[k], *k))
    print(f"{args.spec}: {len(dev)} settings, best {100 * dev[prompt, temp]:.1f}", file=sys.stderr)
    print(f"{prompt}:{temp}")


def cmd_compare(args) -> None:
    """Any set of arms on a test suite, each at its best held-out setting, with paired differences from the first."""
    arms = dict(a.split("=", 1) for a in args.arms)
    held_out = "code_dev" if args.suite in code_suites.SUITES else "dev"
    grade_many(sorted({p for spec in arms.values() for s in (held_out, args.suite) for ps in found(spec, s).values() for p in ps}))
    ids, mats, rows = None, {}, {}
    for label, spec in arms.items():
        dev = {k: round(float(matrix(ps)[0].mean()), 9) for k, ps in found(spec, held_out).items()}
        if not dev:
            sys.exit(f"{label}: no held-out runs for {spec}")
        best = max(dev, key=lambda k: preference(dev[k], *k))
        test = found(spec, args.suite).get(best)
        if not test:
            sys.exit(f"{label}: no {args.suite} run at its best held-out setting {best}")
        if [grade_file(p)["adapter_sha"] for p in test] != [grade_file(p)["adapter_sha"] for p in found(spec, held_out)[best]]:
            sys.exit(f"{label}: held-out and test scores come from different adapters")
        mats[label], ids = matrix(test, ids)
        rows[label] = {"prompt": best[0], "temperature": best[1], "held_out": round(100 * dev[best], 1),
                       "held_out_settings_tried": len(dev), "cut_off": round(
                           100 * float(np.mean([grade_file(p)["cut_off"] for p in test])), 1),
                       "per_seed": [round(100 * float(x), 1) for x in mats[label].mean(1)]}
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(ids), (args.draws, len(ids)))
    boot = {a: draws(m, idx, rng) for a, m in mats.items()}
    first, ref = next(iter(arms)), args.reference

    def ci(x) -> list[float]:
        return [round(float(v), 3) for v in np.percentile(x, [2.5, 97.5], method="nearest")]

    for a, m in mats.items():
        rows[a].update(accuracy=round(100 * float(m.mean()), 1), ci95=ci(100 * boot[a]),
                       minus_first=round(100 * float(m.mean() - mats[first].mean()), 1),
                       minus_first_ci95=ci(100 * (boot[a] - boot[first])))
        if ref and a not in (first, ref):
            gain = float(mats[ref].mean() - mats[first].mean())
            gb = boot[ref] - boot[first]
            rows[a].update(share_of_reference_gain=round(float(m.mean() - mats[first].mean()) / gain, 3) if gain > 0 else None,
                           share_ci95=ci(np.where(gb > 0, (boot[a] - boot[first]) / np.where(gb > 0, gb, 1), -np.inf)))
    out = {"suite": args.suite, "problems": len(ids), "first": first, "reference": ref, "arms": rows}
    (audit.OUT_DIR / f"compare_{args.name}_{args.suite}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for a, r in rows.items():
        share = f"  share of {ref} gain {r['share_of_reference_gain']} {r['share_ci95']}" if "share_ci95" in r else ""
        print(f"{a:12s} {r['accuracy']:5.1f} {r['ci95']}  vs {first} {r['minus_first']:+.1f} {r['minus_first_ci95']}{share}"
              f"  [{r['prompt']} T={r['temperature']}, seeds {r['per_seed']}, cut off {r['cut_off']}%]")


def cmd_knowledge(args) -> None:
    """Forgetting: each adapter arm (mean of its three seeds) minus the model without an adapter, same questions."""
    def load(name: str) -> dict:
        return json.loads((audit.OUT_DIR / "knowledge" / f"{name}.json").read_text())["right"]

    base, rng, out = load(args.student), np.random.default_rng(0), {}
    for bench, b in base.items():
        out[bench] = {"base": round(100 * float(np.mean(list(b.values()))), 1), "questions": len(b)}
        idx = rng.integers(0, len(b), (10000, len(b)))
        for arm in args.arms:
            d = np.mean([[load(f"{args.student}+{arm}_s{s}")[bench][q] - b[q] for q in b] for s in SEEDS], axis=0)
            out[bench][arm] = {"change": round(100 * float(d.mean()), 1),
                               "ci95": [round(100 * float(v), 1) for v in np.percentile(d[idx].mean(1), [2.5, 97.5])]}
    (audit.OUT_DIR / f"knowledge_{args.name}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


def cmd_dev(args) -> None:
    files = sorted(p for p in (audit.OUT_DIR / "generations").glob("*__dev__*.json.gz")
                   if p.name.startswith((args.student + "__", args.student + "+", args.rast + "__")))
    with ProcessPoolExecutor(mp_context=get_context("spawn")) as ex:
        for p, g in zip(files, ex.map(grade_file, files)):
            m = [np.mean(x) for x in g["grades"]]
            print(f"{100 * np.mean(m):5.1f} +-{196 * np.std(m) / len(m) ** 0.5:.1f}  cut off {100 * g['cut_off']:4.1f}%"
                  f"  {p.name.removesuffix('.json.gz')}")


def cmd_gate(args) -> None:
    arms = {"base": "", "rast": args.rast, "port": args.port, "sft": args.sft, "dpo": args.dpo}
    chosen = {a: pick(a, n, args) for a, n in arms.items()}
    paths = {a: arm_paths(a, n, args, args.suite, *chosen[a][:2]) for a, n in arms.items()}
    missing = [p.name for ps in paths.values() for p in ps if not p.exists()]
    if missing:
        sys.exit(f"missing runs at the chosen settings: {missing}")
    with ProcessPoolExecutor(mp_context=get_context("spawn")) as ex:
        list(ex.map(grade_file, [p for ps in paths.values() for p in ps]))
    for a, ps in paths.items():
        dev = arm_paths(a, arms[a], args, "dev", *chosen[a][:2])
        if [grade_file(p)["adapter_sha"] for p in ps] != [grade_file(p)["adapter_sha"] for p in dev]:
            sys.exit(f"{a}: held-out and test scores come from different adapters")
    ids, mats = None, {}
    for a, ps in paths.items():
        mats[a], ids = matrix(ps, ids)
    rng = np.random.default_rng(0)
    prob_idx = rng.integers(0, len(ids), (args.draws, len(ids)))
    boot = {a: draws(m, prob_idx, rng) for a, m in mats.items()}
    mean = {a: float(m.mean()) for a, m in mats.items()}

    def ci(x) -> list[float]:
        return [round(100 * float(v), 1) for v in np.percentile(x, [2.5, 97.5])]

    def above_zero(a: str, b: str) -> bool:  # tested unrounded
        return bool(np.percentile(boot[a] - boot[b], 2.5) > 0)

    diffs = {f"{a} - {b}": {"points": round(100 * (mean[a] - mean[b]), 1), "ci95": ci(boot[a] - boot[b])}
             for a, b in (("rast", "base"), ("port", "base"), ("port", "dpo"), ("port", "sft"), ("port", "rast"))}
    gain, gain_b = mean["rast"] - mean["base"], boot["rast"] - boot["base"]
    # A draw with no RAST gain has no meaningful retention; it counts against the claim.
    ret_b = np.where(gain_b > 0, (boot["port"] - boot["base"]) / np.where(gain_b > 0, gain_b, 1), -np.inf)
    ret = (mean["port"] - mean["base"]) / gain if gain > 0 else float("nan")
    ret_ci = np.percentile(ret_b, [2.5, 97.5], method="nearest")
    tests = {"rast beats base": above_zero("rast", "base"),
             "retention >= 0.80 and CI low > 0.50": bool(ret >= 0.80 and ret_ci[0] > 0.50),
             "port beats base": above_zero("port", "base"),
             "port beats dpo": above_zero("port", "dpo")}
    report = {"student": args.student, "suite": args.suite, "problems": len(ids),
              "chosen_on_held_out": {a: {"prompt": c[0], "temperature": c[1], "held_out": round(100 * c[2], 1)}
                                     for a, c in chosen.items()},
              "accuracy": {a: {"mean": round(100 * mean[a], 1), "ci95": ci(boot[a]),
                               "per_seed": [round(100 * float(x), 1) for x in mats[a].mean(1)],
                               "cut_off": round(100 * float(np.mean([grade_file(p)["cut_off"] for p in paths[a]])), 1)}
                           for a in arms},
              "differences": diffs, "retention": {"value": round(float(ret), 3), "ci95": [round(float(v), 3) for v in ret_ci]},
              "tests": tests, "gate_1_passes": all(tests.values())}
    print(json.dumps(report, indent=2))
    (audit.OUT_DIR / f"gate1_{args.student}_{args.suite}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d, g = sub.add_parser("dev"), sub.add_parser("gate")
    v, s = sub.add_parser("variant"), sub.add_parser("setting")
    v.add_argument("--arm", choices=N_VARIANTS, required=True)
    v.set_defaults(fn=cmd_variant)
    s.add_argument("--arm", choices=("base", "rast", "port", "sft", "dpo"), required=True)
    s.set_defaults(fn=cmd_setting)
    c = sub.add_parser("compare")
    c.add_argument("--name", required=True, help="label for the output file")
    c.add_argument("--arms", nargs="+", required=True, metavar="LABEL=MODEL",
                   help="e.g. base=student_1.7b port=student_1.7b+port_s* rast=rast_7b_1.7b; the first is the baseline")
    c.add_argument("--reference", help="label whose gain over the baseline counts as 100%%")
    c.add_argument("--suite", default="confirm")
    c.add_argument("--draws", type=int, default=10000)
    c.set_defaults(fn=cmd_compare)
    b = sub.add_parser("best")
    b.add_argument("--spec", required=True, help="model name as in the file names")
    b.add_argument("--suite", choices=DEV, required=True)
    b.set_defaults(fn=cmd_best)
    u = sub.add_parser("tune")
    u.add_argument("--student", required=True)
    u.add_argument("--names", nargs="+", required=True, help="adapter names without _s42")
    u.add_argument("--prompt", default="simplerl")
    u.set_defaults(fn=cmd_tune)
    k = sub.add_parser("knowledge")
    k.add_argument("--name", required=True, help="label for the output file")
    k.add_argument("--student", required=True)
    k.add_argument("--arms", nargs="+", required=True, help="adapter names without the seed suffix")
    k.set_defaults(fn=cmd_knowledge)
    for p in (d, g, v, s):
        p.add_argument("--student", required=True)
        p.add_argument("--rast", required=True)
    d.set_defaults(fn=cmd_dev)
    for a in ("port", "sft", "dpo"):
        g.add_argument(f"--{a}", default=a, help="adapter name without the seed suffix")
    g.add_argument("--suite", default="confirm")
    g.add_argument("--draws", type=int, default=10000)
    g.set_defaults(fn=cmd_gate)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
