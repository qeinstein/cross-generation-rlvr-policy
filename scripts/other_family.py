"""Qwen's RL as a small file in another family, against that family's own normal RL (PREREGISTERED_LLAMA.md, PREREGISTERED_FAMILIES.md)

  python scripts/other_family.py problems ROUNDS.json OUT.json      # laptop: the judged problems with Llama's prompt, and stored answers for a check
  python scripts/other_family.py judge P.json OUT files --dir DIR   # GPU, vLLM: S, P and A (DIR holds q4_sft_s42.pt and q4_port_s42.pt)
  python scripts/other_family.py judge P.json OUT twin              # GPU, vLLM: R
  python scripts/other_family.py judge P.json OUT without --dir DIR # GPU, vLLM: B, the file made from Qwen before its RL
  python scripts/other_family.py shots P.json SHOTS.json            # laptop: P.json with the two sets of four examples
  python scripts/other_family.py judge SHOTS.json OUT shots         # GPU, vLLM: F and G, plain Llama that sees four examples first
  python scripts/other_family.py reads SHOTS.json FILE.json.gz READS.json  # laptop: four more pages, up to 56 examples
  python scripts/other_family.py judge READS.json OUT reads         # GPU, vLLM: H, J, N and K, plain Llama that sees them first, and F again (--only JKNH without it)
  python scripts/other_family.py reading READS.json OLD NEW         # anywhere: these against the finished arms, and the rule (--host mistral)
  python scripts/other_family.py verdict P.json OUT                 # anywhere

Another family than Llama (--host mistral with judge and check):
  python scripts/other_family.py texts OUT.json.gz                  # laptop: THE FILE. Questions and answers as plain text, after RL (S) and before (B)
  python scripts/other_family.py install FILE.json.gz mistral       # anywhere: the same texts in the new model's own tokens, for compile_v2.py fit
  python scripts/other_family.py gsm P.json OUT.json                # laptop: GSM8K's test problems instead (verdict then uses a marking made for whole numbers)
  python scripts/other_family.py mixlist OUT.json P.json GSM.json   # laptop: the questions of the file with easy and hard problems (PREREGISTERED_MIX.md)
  python scripts/other_family.py mixwrite LIST.json ANSWERS.json.gz # GPU, vLLM: the RL model answers them
  python scripts/other_family.py mixfile LIST ANSWERS FILE MIX      # anywhere: the file M; then `install`, `compile_v2.py fit --n-prompts 2048`, `judge ... mix`
  python scripts/other_family.py problems_for P.json mistral OUT    # anywhere: the judged problems, with the check answers in its tokens
"""
import argparse
import hashlib
import json
import re
import signal
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from votes import CAP, load, save, there  # noqa: E402

HOSTS = {"llama": ("llama_8b", "rl_llama_8b"), "mistral": ("mistral_7b", "rl_mistral_7b")}
HOST, TWIN, FILES, WITHOUT = "NousResearch/Meta-Llama-3.1-8B", "hkust-nlp/Llama-3.1-8B-SimpleRL-Zoo", {"S": "q4_sft_s42.pt", "P": "q4_port_s42.pt"}, {"B": "q4_sftbase_s42.pt"}
CACHE = "cache_rollouts_teacher_f16_s42_m2048_n1024.pt"
SHOT_ROOM = 4096  # tokens for four examples and the problem


def problems(a: argparse.Namespace) -> None:
    import torch
    from step1_teacher_eval_audit import SIMPLERL_PROMPT, build_prompt

    head, tail = SIMPLERL_PROMPT.split("{input}"); out = []; tail = tail.replace("{{}}", "{}")
    for p in load(Path(a.rounds)):
        if p["n"] >= 4224:
            assert p["prompt"].startswith(head) and p["prompt"].endswith(tail); out.append({**p, "prompt": build_prompt(p["prompt"][len(head):-len(tail)], "abel")})
    c = torch.load(ROOT / "results/adapters_v2/7b_llama8b/cache_rollouts_teacher_f16_s42_m2048_n1024.pt", map_location="cpu", weights_only=False)["seqs"]; q = [s for s in c if 200 <= s["g_len"] <= 600][:12]
    save(Path(a.out), {"problems": out, "check": [{"ids": s["ids"].tolist(), "p_len": int(s["p_len"])} for s in q]}); print(len(out), "problems,", len(q), "answers for the check")


def shots(a: argparse.Namespace) -> None:
    """Two pages of examples, chosen by a rule: G, the four published examples everybody uses for MATH; F, the first four answers of
    our own file (the Qwen RL model's, in the file's order) that are right, finished and at most 400 tokens long."""
    import torch
    from analyze_v2 import grade
    from datasets import load_dataset
    from step1_teacher_eval_audit import build_prompt
    from transformers import AutoTokenizer
    from src.eval_harness.math_grader_v2 import extract_boxed

    D = load(Path(a.problems)); tok = AutoTokenizer.from_pretrained(HOST); mine = []; gold = load_dataset("SevenAIGmbH/MATH-lighteval", "default", split="train")["solution"]
    c = torch.load(ROOT / "results/adapters_v2/7b_llama8b/cache_rollouts_teacher_f16_s42_m2048_n1024.pt", map_location="cpu", weights_only=False)
    for i, s in zip(c["problem_ids"], c["seqs"], strict=True):
        text = tok.decode(s["ids"][s["p_len"]:], skip_special_tokens=True).strip()
        if len(mine) < 4 and s["g_len"] <= 400 and "\\boxed" in text and grade(text, extract_boxed(gold[int(i.rsplit("_", 1)[1])]), "abel"):
            mine.append(tok.decode(s["ids"][:s["p_len"]], skip_special_tokens=True) + text)
    G = [build_prompt(x["problem"], "abel") + x["solution"] for x in json.loads((ROOT / "scripts/minerva_four.json").read_text())]
    out = {k: "\n\n".join([*v, ""]) for k, v in (("F", mine), ("G", G))}; assert all(len(v) == 4 for v in (mine, G))
    norm = lambda t: re.sub(r"\W+", "", t.split("Question:")[-1].split("Answer:")[0]).lower()  # noqa: E731
    judged = {norm(p["prompt"]): p["id"] for p in D["problems"]}; same = [judged[norm(x)] for x in (*mine, *G) if norm(x) in judged]
    long = max(len(tok(out[k] + p["prompt"]).input_ids) for k in out for p in D["problems"]); assert long <= SHOT_ROOM, long
    save(Path(a.out), D | {"shots": out}); print({k: len(tok(v).input_ids) for k, v in out.items()}, "tokens of examples; longest prompt", long, "; examples that are judged problems:", same)


def reads(a: argparse.Namespace) -> None:
    """How far does a model get that only reads? (PREREGISTERED_READING.md) Four more pages for the same problems, made from the gadget file by a rule.
    J: 14 right answers of the RL model, two for each of the seven kinds of problem. N: the same 14 problems, answered by the model before its RL.
    H: 4 of J. K: 42 answers of the RL model, six of each kind."""
    from analyze_v2 import grade
    from datasets import load_dataset
    from src.eval_harness.math_grader_v2 import extract_boxed
    from transformers import AutoTokenizer

    D, file = load(Path(a.problems)), load(Path(a.file)); math = load_dataset("SevenAIGmbH/MATH-lighteval", "default", split="train"); toks = [AutoTokenizer.from_pretrained(x) for x in (HOST, "mistralai/Mistral-7B-v0.1")]
    row = lambda x: math[int(x["id"].rsplit("_", 1)[1])]; good = {k: {x["id"]: grade(x["answer"], extract_boxed(row(x)["solution"]), "abel") for x in file[k]} for k in "SB"}; kinds = sorted({x["type"] for x in map(row, file["S"])}); assert len(kinds) == 7  # noqa: E731
    norm = lambda t: re.sub(r"\W+", "", t.split("Question:")[-1].split("Answer:")[0]).lower(); judged = {norm(p["prompt"]) for p in D["problems"]}  # noqa: E731

    B = {x["id"]: x for x in file["B"]}; short = lambda k, x: good[k][x["id"]] and x["ends"] and "\\boxed" in x["answer"] and "[asy]" not in x["prompt"] and len(toks[0](x["answer"]).input_ids) <= 400 and norm(x["prompt"]) not in judged  # noqa: E731
    mine = [x for x in file["S"] if short("S", x)]; both = [x for x in mine if short("B", B[x["id"]])]

    def pick(xs: list[dict], each: int) -> list[dict]:
        """In the file's order, `each` for every kind, the kinds in turn."""
        by = {t: [x for x in xs if row(x)["type"] == t][:each] for t in kinds}; assert all(len(v) == each for v in by.values()), {t: len(v) for t, v in by.items()}
        return [by[t][i] for i in range(each) for t in kinds]
    J = pick(both, 2); H = [J[kinds.index(t)] for t in ("Algebra", "Counting & Probability", "Geometry", "Number Theory")]
    new = {k: "\n\n".join([*(x["prompt"] + x["answer"].strip() for x in v), ""]) for k, v in {"H": H, "J": J, "K": pick(mine, 6), "N": [B[x["id"]] for x in J]}.items()}; most = [max(len(t(p["prompt"]).input_ids) for p in D["problems"]) for t in toks]
    room = {h: {k: len(t(v).input_ids) + m + 16 for k, v in new.items()} for h, t, m in zip(("llama", "mistral"), toks, most)}
    save(Path(a.out), D | {"shots": D["shots"] | new, "room": room}); print("tokens of the pages (Llama, Mistral):", {k: [len(t(v).input_ids) for t in toks] for k, v in new.items()}, "room:", room)


def reading(a: argparse.Namespace) -> dict:
    """The verdict of PREREGISTERED_READING.md: the new pages (folder NEW) beside the finished arms (folder OLD), both markings. The rules use the exact numbers; what is printed is rounded.
    Where NEW has its own F (another card, another number format), OLD is left out altogether: the two are never compared."""
    own = (Path(a.new) / "judged_F.json.gz").exists()
    gold = {p["id"]: p["gold"] for p in load(Path(a.problems))["problems"]}; ids = list(gold); arms = {k: Path(d) / f"judged_{k}.json.gz" for d, ks in ((a.old, "" if own else "AFRSB"), (a.new, "HJNKFR" if own else "HJNK")) for k in ks if (Path(d) / f"judged_{k}.json.gz").exists()}; res, exact, share = {}, {}, {}; draw = np.random.default_rng(0).integers(len(ids), size=(10000, len(ids)))
    raw = {}
    for k, f in arms.items():
        r = load(f); raw[k] = {x["id"]: x["samples"][0] for x in r}; assert len(r) == len(ids) and set(raw[k]) == set(ids), f"{f} is not about these problems, each once"
    for name, mark in (("original", lambda x, i: x["right"]), ("kinder", lambda x, i: kinder(x["text"], gold[i], x["finish"]))):
        v = {k: 100 * np.array([float(mark(x[i], i)) for i in ids]) for k, x in raw.items()}; d = {}
        for x, y in ("HF", "JF", "KF", "JN", "JH", "KJ", "JR", "KR", "JS", "KS", "JA"):
            if x in v and y in v:
                z = v[x] - v[y]; d[x + y] = [float(z.mean()), *map(float, np.quantile(z[draw].mean(1), (0.0125, 0.9875)))]
        exact[name] = d; share[name] = {k: float(x.mean()) for k, x in v.items()}
        res[name] = {"right": {k: round(x, 1) for k, x in share[name].items()}, "cut off": {k: round(100 * float(np.mean([x["finish"] == "length" for x in raw[k].values()])), 1) for k in v}, "minus": {f"{x[0]} - {x[1]}": [round(y, 2) for y in z] for x, z in d.items()}}

    pages = [k for k in ("JK" if a.host == "llama" else "J") if k in raw]; every = len(pages) == (2 if a.host == "llama" else 1) and "F" in raw; mark = getattr(a, "mark", 23.5); say = lambda yes, known: "yes" if yes else "no" if known else "open"  # noqa: E731
    clear = lambda pair: all(pair in d and d[pair][0] >= 3 - 1e-9 and d[pair][1] > 0 for d in exact.values())  # by 3 or more, interval above zero, the same page under both markings  # noqa: E731
    one = [k for k in pages if clear(k + "F")]
    near = any(share["kinder"][k] >= mark for k in pages) if a.host == "llama" else bool(pages) and (all("JF" in d and d["JF"][0] >= 3 - 1e-9 for d in exact.values()) or all(s["J"] >= 13.4 for s in share.values()))
    r1, r2, r3 = say(one, every), say(near, every), say(clear("JN"), "J" in raw and "N" in raw)
    res["rule"] = {"1. reading gets further than four examples": r1, "pages that do": one, "2. reading comes near normal RL": r2, "3. what is carried comes from the RL": r3, "compared with": "the F of the new folder" if own else "the finished arms"}
    if a.host == "llama":
        res["rule"]["so"] = "wait for the other page" if "open" in (r1, r2) and not (r1 == r2 == "yes") else "this route stops" if r1 == "no" else "build the adapter that only reads" if r2 == "yes" else "one better page may be made, on other problems, and tested once"
    print(json.dumps(res, indent=1)); return res


def texts(a: argparse.Namespace) -> None:
    """The gadget file itself: what Llama was trained on, as text that any family can read."""
    import torch
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(HOST); out = {}
    for k, pair in (("S", "7b_llama8b"), ("B", "7b_llama8b_base")):
        c = torch.load(ROOT / "results/adapters_v2" / pair / CACHE, map_location="cpu", weights_only=False); out[k] = []
        for s in c["seqs"]:
            ids = s["ids"].tolist(); q, g = ids[1:s["p_len"]], ids[s["p_len"]:]; end = g[-1] == tok.eos_token_id; assert ids[0] == tok.bos_token_id and c["prompt"] == "simplerl"
            x = {"id": c["problem_ids"][s["prompt_idx"]], "n": s["prompt_idx"], "prompt": tok.decode(q), "answer": tok.decode(g[:-1] if end else g), "ends": end}
            assert tok(x["prompt"], add_special_tokens=False).input_ids == q and tok(x["answer"], add_special_tokens=False, split_special_tokens=True).input_ids == (g[:-1] if end else g); out[k].append(x)
    save(Path(a.out), out); print({k: (len(v), sum(x["ends"] for x in v)) for k, v in out.items()}, "answers and how many end by themselves;", round(Path(a.out).stat().st_size / 1e6, 2), "MB")


_SPECIAL: dict[int, set[int]] = {}


def special_ids(tok) -> set[int]:
    """Once for each tokenizer: Llama has 256 of them, and asking takes 70 ms."""
    if id(tok) not in _SPECIAL:
        _SPECIAL[id(tok)] = set(tok.all_special_ids)
    return _SPECIAL[id(tok)]


def in_tokens(tok, prompt: str, answer: str) -> tuple[list[int], list[int]]:
    """Prompt and answer cut into the new model's tokens as one text, so that the answer starts as the model itself would start it."""
    p, both = tok(prompt).input_ids, tok(prompt + answer).input_ids; assert both[:len(p)] == p and p[0] == tok.bos_token_id and not set(both[1:]) & special_ids(tok), prompt[:80]
    return p, both[len(p):]


def install(a: argparse.Namespace) -> None:
    import torch
    from src.compiler.cross_shift import own_stop
    from step1_teacher_eval_audit import MODELS
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODELS[HOSTS[a.host][0]]); D = load(Path(a.file)); stop = own_stop(tok)  # once: 0.1 s with Llama's tokenizer
    for k, end in (("S", ""), ("B", "_base"), ("M", "")):
        if k not in D:
            continue
        seqs = []
        for x in D[k]:
            p, g = in_tokens(tok, x["prompt"], x["answer"]); g += [stop] if x["ends"] else []; seqs.append({"ids": torch.tensor(p + g), "p_len": len(p), "g_len": len(g), "prompt_idx": x["n"]})
        ids = [None] * len(D[k]) if k == "M" else [None] * 1024
        for x in D[k]:
            ids[x["n"]] = x["id"]
        out = ROOT / "results/adapters_v2" / f"7b_{HOSTS[a.host][0].replace('_', '')}{end}" / (CACHE if k != "M" else CACHE.replace("n1024", f"n{len(D[k])}")); out.parent.mkdir(parents=True, exist_ok=True); torch.save({"seqs": seqs, "problem_ids": ids, "wall_sec": 0.0, "prompt": "simplerl", "adapter_sha": None}, out)
        print(out.parent.name, len(seqs), "answers,", sum(q["g_len"] for q in seqs), "tokens, longest", max(len(q["ids"]) for q in seqs))


def mixlist(a: argparse.Namespace) -> None:
    """The questions for the file with easy and hard problems (PREREGISTERED_MIX.md): 1,500 of GSM8K's training problems, MATH problems 1024 to 1373 of our list (849 of the first 1,024 are right already, 175 more are needed), and the known results of the first 1,024.
    With --more only the next 1,900 easy ones, for the one further file that the rule allows."""
    from compile_v2 import calibration_problems
    from datasets import load_dataset
    from src.eval_harness.math_grader_v2 import extract_boxed

    norm = lambda s: re.sub(r"\W+", "", s).lower(); g = {s: load_dataset("openai/gsm8k", "main", split=s) for s in ("train", "test")}; test = {norm(x["question"]) for x in g["test"]}; seen = set()  # noqa: E731
    easy = [{"id": f"gsm8k_train_{i}", "kind": "easy", "problem": x["question"], "gold": x["answer"].split("####")[1].strip().replace(",", "")} for i, x in enumerate(g["train"]) if norm(x["question"]) not in test and not (norm(x["question"]) in seen or seen.add(norm(x["question"])))]
    np.random.default_rng(42).shuffle(easy); math = load_dataset("SevenAIGmbH/MATH-lighteval", "default", split="train"); hard = calibration_problems(42, 1374); gold = lambda p: extract_boxed(math[int(p["id"].rsplit("_", 1)[1])]["solution"])  # noqa: E731
    judged = {norm(p["prompt"].split("Question:")[-1].split("Answer:")[0]) for f in a.judged for p in load(Path(f))["problems"]}
    ask = easy[1500:3400] if getattr(a, "more", False) else easy[:1500] + [{"id": p["id"], "kind": "hard", "problem": p["problem"], "gold": gold(p)} for p in hard[1024:]]; ask = [p for p in ask if norm(p["problem"]) not in judged]; assert len({p["id"] for p in ask}) == len(ask)
    save(Path(a.out), {"ask": ask, "known": {p["id"]: gold(p) for p in hard[:1024]}, "first": 1850 if getattr(a, "more", False) else 0}); print(len(ask), "questions:", {k: sum(p["kind"] == k for p in ask) for k in ("easy", "hard")}, "| GSM8K training problems left out:", len(g["train"]) - len(easy))


def mixwrite(a: argparse.Namespace) -> None:
    """One answer by the RL model to each question, written as the answers of the file S were (`compile_v2.py rollouts --source teacher_f16`)."""
    from src.eval_harness.native_adapter import OneAdapterAtATime
    from step1_teacher_eval_audit import MODELS, build_prompt, stop_rules
    from vllm import LLM, SamplingParams

    D, out = load(Path(a.list)), Path(a.out); ps = D["ask"]
    if there(out, ps):
        return print("WRITTEN BEFORE")
    e = OneAdapterAtATime(LLM(model=MODELS["teacher_7b"], dtype="float16", max_model_len=CAP + 2048, gpu_memory_utilization=a.memory, max_num_seqs=128, enable_prefix_caching=True, seed=0), {}, 1); tok = e.get_tokenizer(); special = special_ids(tok)
    outs = e.generate([build_prompt(p["problem"], "simplerl") for p in ps], [SamplingParams(temperature=1.0, top_p=0.95, max_tokens=CAP, seed=D.get("first", 0) + i, **stop_rules("simplerl", "teacher_7b")) for i in range(len(ps))])
    save(out, [{"id": p["id"], "answer": tok.decode([t for t in o.outputs[0].token_ids if t not in special]), "ends": o.outputs[0].finish_reason == "stop", "tokens": len(o.outputs[0].token_ids)} for p, o in zip(ps, outs, strict=True)]); print("WRITTEN", len(ps))


def mixfile(a: argparse.Namespace) -> None:
    """The file M: right answers only, 1,024 easy and 1,024 hard, in one random order. The further file: --more LIST ANSWERS --easy 3072, the same hard ones."""
    from analyze_v2 import grade
    from step1_teacher_eval_audit import build_prompt

    D = load(Path(a.list)); ans = {x["id"]: x for x in load(Path(a.answers))}; ask = D["ask"]; more = getattr(a, "more", None)
    if more:
        ask = ask + load(Path(more[0]))["ask"]; ans |= {x["id"]: x for x in load(Path(more[1]))}
    assert set(ans) == {p["id"] for p in ask} and len(ans) == len(ask)
    odd = lambda t: t.startswith("\n") or any(w in t for w in ("<|", "<s>", "</s>", "<unk>"))  # would not cut into tokens cleanly behind the prompt in every family  # noqa: E731
    good = lambda x, gold, kind: x["ends"] and "\\boxed" in x["answer"] and not odd(x["answer"]) and (number_right(x["answer"], gold, "stop") if kind == "easy" else grade(x["answer"], gold, "abel"))  # noqa: E731
    old = [{"id": x["id"], "prompt": x["prompt"], "answer": x["answer"], "ends": True} for x in load(Path(a.file))["S"] if good(x, D["known"][x["id"]], "hard")]; new = {k: [{"id": p["id"], "prompt": build_prompt(p["problem"], "abel"), "answer": ans[p["id"]]["answer"], "ends": True} for p in ask if p["kind"] == k and good(ans[p["id"]], p["gold"], k)] for k in ("easy", "hard")}
    print("right and finished:", {"easy": len(new["easy"]), "hard, of S": len(old), "hard, further": len(new["hard"])}, "of", {k: sum(p["kind"] == k for p in ask) for k in new}); n = getattr(a, "easy", None) or a.each; hard = (old + new["hard"])[:a.each]; easy = new["easy"][:n]; assert len(hard) == a.each and len(easy) == n, "too few right answers"
    both = easy + hard; order = np.random.default_rng(42).permutation(len(both)); save(Path(a.out), {"M": [both[j] | {"n": n} for n, j in enumerate(order)]}); print(len(both), "answers,", round(Path(a.out).stat().st_size / 1e6, 2), "MB")


def problems_for(a: argparse.Namespace) -> None:
    from step1_teacher_eval_audit import MODELS
    from transformers import AutoTokenizer

    D = load(Path(a.problems)); old, tok = AutoTokenizer.from_pretrained(HOST), AutoTokenizer.from_pretrained(MODELS[HOSTS[a.host][0]]); check = []
    for q in D["check"]:
        ids = q["ids"]; p, g = in_tokens(tok, old.decode(ids[1:q["p_len"]]), old.decode(ids[q["p_len"]:], skip_special_tokens=True)); check.append({"ids": p + g, "p_len": len(p)})
    long = [max(len(tok(few + p["prompt"]).input_ids) for p in D["problems"]) for few in ("", D["shots"]["F"], D["shots"]["G"])]; assert long[0] <= 2048 and max(long) <= SHOT_ROOM, long
    save(Path(a.out), D | {"check": check}); print("longest prompt plain, F, G:", long, "tokens;", len(check), "answers for the check")


def gsm(a: argparse.Namespace) -> None:
    """All 1,319 test problems of GSM8K, the easy kind the RL versions of Llama and Mistral were trained on; same prompt."""
    from datasets import load_dataset
    from step1_teacher_eval_audit import build_prompt

    out = [{"n": i, "id": f"gsm8k_test_{i}", "gold": r["answer"].rsplit("####", 1)[1].strip().replace(",", ""), "prompt": build_prompt(r["question"].strip(), "abel")} for i, r in enumerate(load_dataset("openai/gsm8k", "main", split="test"))]
    float_ok = [float(p["gold"]) for p in out]; assert len(out) == 1319 == len(float_ok); save(Path(a.out), {"problems": out, "check": load(Path(a.problems))["check"]}); print(len(out), "problems")


def rows(ps: list[dict], outs: list[dict]) -> list[dict]:
    from analyze_v2 import grade

    return [{"id": p["id"], "n": p["n"], "samples": [{"text": o["text"], "n_tokens": o["n_tokens"], "finish": o["finish"], "right": grade(o["text"], p["gold"], "abel")}]} for p, o in zip(ps, outs, strict=True)]


def kinder(text: str, gold: str, finish: str) -> int:
    """A second marking for answers without a box, which three of the four arms mostly write: any of the readings below may be right. Two things
    get stricter: the last number of a cut-off answer counts for nothing, and an invented "Answer: C" no longer hides the real one."""
    from analyze_v2 import grade, stated_answer
    from src.eval_harness.math_grader_v2 import math_answers_match_v2 as same

    if "\\boxed" in text:
        return grade(text, gold, "abel")
    if not re.fullmatch(r"[A-E]", gold.strip()):
        text = re.sub(r"(?im)^\W*(?:the )?(?:correct |final )*(?:answer|option)\s*(?:is|:)*\s*\(?[A-E]\)?\W*$", "", text)
    found = [stated_answer(text)] if finish != "length" or re.search(r"answer is|answer\s*:", text, re.I) else []
    if finish != "length":
        for line in [x.strip() for x in text.splitlines() if x.strip()][-2:]:
            math = [next(g for g in m if g) for m in re.findall(r"\$\$(.+?)\$\$|\$(.+?)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]", line)]; whole = line.strip(" .$*"); found += [*math, whole, *(x.rsplit("=", 1)[-1].strip(" .$*") for x in (*math, whole) if "=" in x)]
            found += re.findall(r"-?\s?\d[\d,]*(?:\.\d+)?(?:\s?/\s?\d+)?|\([^()]*,[^()]*\)", line)[-1:]
    def late(*_):
        raise TimeoutError
    old = signal.signal(signal.SIGALRM, late)  # a line such as "9^{9^{9}}" can keep the algebra busy for ever
    try:
        for x in dict.fromkeys(re.sub(r"(?<=-)\s+(?=\d)", "", x) for x in found if x and len(x) <= max(60, 2 * len(gold))):
            signal.setitimer(signal.ITIMER_REAL, 3)
            try:
                if same(x, gold):
                    return 1
            except TimeoutError:
                pass
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
    finally:
        signal.signal(signal.SIGALRM, old)
    return 0


NEXT = r"(?:\n\s*\n\W*(?:Another\s+)?(?:Problem|Question|Exercise|Example(?=\s*\d)|Q)|\n\W*(?:Another\s+)?(?:Problem|Question|Exercise|Example(?=\s*\d)))\s*\d*\s*[:.]"  # the model invents another problem after its answer
LETTER = r"(?im)(?:^|(?<=[.!?]\s))\W*(?:(?:hence|therefore|so|thus)\W+)?(?:the )?(?:correct |final )*(?:answer|option|choice)\s*(?:is|:)*\s*(?:option )?\(?[A-E]\)?\W*$"  # an invented multiple choice
PLAIN = r"(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?|\.\d+"
NUMBER = rf"(?:(?<![\w)\]}}%.$])-)?(?:\$\s?-?)?(?:{PLAIN})(?:\s?/\s?(?:{PLAIN})(?![\d,]*\.?\d*\s?/))?"
VERB = r"\b(?<!which )(?<!to )(?:is|are|was|were|be|has|have|had|equals?|gets?|got|pays?|paid|costs?|earns?|earned|makes?|made|needs?|takes?|took|spends?|spent|saves?|saved|sells?|sold|buys?|bought|reads?|eats?|ate|uses?|used|receives?|received|gives?|gave|owes?|weighs?|walks?|runs?|drives?|needed|baked|collected|travels?|travell?ed|won|wins?|worked|works?|holds?|walked|ran|drove|weighed|owed|finish(?:es|ed))\b"
LINK = r"(?:\brounds?(?: up| down| off)? to\b|\b(?<!which )(?:is|are|was|were|equals?)\b(?=\W+(?:[a-z]+\W+){0,2}\d)|,[^\d,]*" + VERB + ")"  # after "= 12" only these start a new statement: "when q = 15 is 10", "1 dozen = 12, so he has 24"
SAID = r"answer is|answer\s*:"


def number_said(text: str, finish: str) -> float | None:
    """The one number an answer to a GSM8K problem ends on: in the last box that is filled and closed, else after the last "#### 18", else after the last
    "answer is" or "answer:", else in the last line that has a number. In a calculation it is what stands after the last "="; in a sentence, what
    follows the last verb that a number follows. A cut-off answer without a box, "####" or "answer is" says nothing. The same steps for every arm;
    money signs, units, brackets with side remarks and invented further problems do not matter."""
    from src.eval_harness.math_grader_v2 import extract_boxed

    t = text.replace("\u2212", "-").replace("\\!", "").replace("{,}", ",").replace("\\$", "$").replace("**", "").replace("\\%", "%"); t = re.sub(r"\\boxed\s+\{", r"\\boxed{", t)
    t = re.sub(r"(?<=\d)\\[, ](?=\d{3}(?!\d))", ",", t); t = re.sub(r"(?<=\d):00\b", "", t); t = re.sub(r"([=:{(#]|\bis)[ \t]*-[ \t]+(?=[$\d.])", r"\1 -", t)
    t = re.sub(r"\b(cm|mm|km|m|ft|in|yd|mi|inches|feet|meters|miles|yards|units)\s*\}?\s*\^\s*\{?[23]\}?", r"\1", t)
    t = re.sub(r"(\d*)\s*\\[dt]?frac\s*(?:\{\s*(-?)\s*\$?([\d,.]+)\s*\}\s*\{\s*([\d,.]+)\s*\}|()(\d)(\d))", lambda m: (lambda sign, x, y: f"{float(m[1]) + float(x) / float(y):.9g}" if m[1] and re.fullmatch(r"\d+", x + y) and float(y) else f"{m[1]} {sign}{x}/{y}" if m[1] else f"{sign}{x}/{y}")(m[2] or "", m[3] or m[6], m[4] or m[7]), t)
    t = re.sub(r"(?<![\d/.])(\d+) (\d)/(\d)(?![\d/])", lambda m: f"{int(m[1]) + int(m[2]) / int(m[3]):.9g}" if 0 < int(m[2]) < int(m[3]) else m[0], t); t = re.sub(r"(?:\$|= ?)\d{1,3}(?: \d{3})+(?!\d)", lambda m: m[0].replace(" ", ""), t)
    parts = re.search(NEXT, t, re.I); first = t[: parts.start()] if parts else t; t = re.sub(LETTER, "", first if re.search(r"\d", first) else t)

    def value(x: str) -> float | None:
        a, _, b = re.sub(r"[$,\s]", "", x).partition("/")
        try:
            return float(a) / float(b) if b else float(a)
        except (ValueError, ZeroDivisionError):
            return None

    def last(part: str) -> float | None:
        part = re.sub(r"\\[()\[\]]", " ", part); bare = re.sub(r"\([^()]*\)", " ", part); part = bare if re.search(NUMBER, bare) else part
        after = part.rsplit("=", 1)[-1] if "=" in part else ""; after = after if re.search(NUMBER, after) else ""; use = after or part; found = re.findall(NUMBER, use)
        told = [m for v in re.finditer(LINK if after else VERB, use, re.I) if (m := re.search(NUMBER, use[v.end():]))]
        return value(told[-1][0]) if told else value(found[0 if after else -1]) if found else None

    def stated(rest: str) -> float | None:
        """After "answer is": a number that stands right there, unless a calculation follows; else as in any sentence."""
        head, *more = rest.lstrip(" :*").split("\n"); numbered = [x for x in more if re.search(r"\d", x)]
        if not re.search(r"\d", head) and len(numbered) > 1 and not re.match(rf"[\s*$\\(\[]*{NUMBER}(?:\W*[a-zA-Z]+)?\W*$", numbered[0]):
            return last(numbered[-1]) if finish != "length" else None  # "Answer:" as a heading over the whole solution
        for sentence in re.split(r"(?<=[.!?])\s+|\n", re.split(r"\n\s*\n", rest.lstrip(" :*\n"), maxsplit=1)[0]):
            if re.search(r"\d", sentence):
                bare = re.sub(r"\([^()]*\)", " ", re.sub(r"\\[()\[\]]", " ", sentence)); m = re.match(rf"[\s:*$]*?({NUMBER})", bare)
                return value(m[1]) if m and not re.match(r"[^,;.=]*(?:=|\\times|[+*/\u00d7\u00f7-]\s*\$?\d)", bare[m.end():]) else last(sentence)
        return None
    boxes = [m.start() for m in re.finditer(r"\\boxed", t)]
    for i, j in reversed(list(zip(boxes, [*boxes[1:], len(t)]))):
        inside = extract_boxed(t[i:j]) or next(iter(re.findall(rf"^\\boxed\s+({NUMBER})", t[i:j])), "")
        if inside.strip():
            m = re.findall(NUMBER, inside.rsplit("=", 1)[-1]) or re.findall(NUMBER, inside); return value(m[0]) if m else None
    if m := re.findall(rf"(?m)(?<!#)####(?!#)[ \t]*({NUMBER})(?![\d,.]*\d)(?![.):][ \t]+\w)", t):
        return value(m[-1])
    for m in reversed(list(re.finditer(SAID, t, re.I))):
        if not re.match(r"\s*(?:100\s*%\s*)?(?:correct|right|verified)", t[m.end():], re.I) and (x := stated(t[m.end():])) is not None:
            return x
    lines = [x for x in t.splitlines() if re.search(r"\d", x)]
    return None if finish == "length" or not lines else last(lines[-1])


def number_right(text: str, gold: str, finish: str) -> int:
    x = number_said(text, finish); return int(x is not None and abs(x - float(gold.replace(",", ""))) < 1e-6)


MIXED = {"mix": {"M": "q4_mix_s42.pt"}, "mix4k": {"L": "q4_mix4k_s42.pt"}}  # the file with easy and hard problems, and the one further file


def files_of(host: str) -> dict[str, str]:
    return FILES if host == "llama" else {"S": FILES["S"], **WITHOUT}  # P needs a byte-level tokenizer and did not work in Llama


def answers(e, arm: str | None, prompts: list[str], params: list, ps: list[dict], part: Path, start: int, how: str, every: float = 120, block: int = 32) -> list[dict]:
    """generate(), but finished answers are written to `part` every two minutes and are not asked again: a lost card costs minutes, not the arm.
    Only whole blocks of neighbouring problems are kept. Kept one by one, the short answers would stay and the long ones would be drawn again."""
    old = load(part) if part.exists() else {"how": how, "rows": []}; assert old["how"] == how, f"{part} was made with other settings: {old['how']}, now {how}"
    have = {x["id"]: x for x in old["rows"]}; assert set(have) <= {p["id"] for p in ps}, f"{part} is about other problems"
    left = [i for i, p in enumerate(ps) if p["id"] not in have]; engine = getattr(e, "llm_engine", None); order: dict[str, int] = {}; t = [time.time()]; print(f"{part.name}: {len(have)} answers are there, {len(left)} to go", flush=True)

    def raw(p: dict, o) -> dict:
        assert o.prompt_token_ids[0] == start != o.prompt_token_ids[1]; c, = o.outputs  # one start token, as in training
        return {"id": p["id"], "n": p["n"], "text": c.text, "n_tokens": len(c.token_ids), "finish": c.finish_reason}
    if engine is not None:
        add, step = engine.add_request, engine.step

        def adding(request_id, *x, **kw):
            order[str(request_id)] = left[len(order)]; return add(request_id, *x, **kw)

        def stepping():
            done = step()
            for o in done:
                if o.finished:
                    p = ps[order[str(o.request_id)]]; have[p["id"]] = raw(p, o)
            if time.time() - t[0] > every:
                whole = [b for b in (ps[i:i + block] for i in range(0, len(ps), block)) if all(p["id"] in have for p in b)]; save(part, {"how": how, "rows": [have[p["id"]] for b in whole for p in b]}); t[0] = time.time()
            return done
        engine.add_request, engine.step = adding, stepping
    try:
        outs = e.generate([prompts[i] for i in left], [params[i] for i in left], lora_request=arm) if left else []
    finally:
        if engine is not None:
            engine.add_request, engine.step = add, step
    new = {ps[i]["id"]: raw(ps[i], o) for i, o in zip(left, outs, strict=True)}; assert all(have.get(k, x) == x for k, x in new.items()), "answers were filed under the wrong problem"
    have.update(new); return [have[p["id"]] for p in ps]


def judge(a: argparse.Namespace) -> None:
    from src.eval_harness.native_adapter import build_llm
    from step1_teacher_eval_audit import MODELS, stop_rules
    from vllm import SamplingParams

    D, out = load(Path(a.problems)), Path(a.out); ps, twin = D["problems"], a.what == "twin"; host, rl = HOSTS[a.host]; FILES = files_of(a.host); arms = {"twin": ["R"], "files": [*FILES, "A"], "without": ["B"], "shots": ["F", "G"], "reads": ["F", "J", "K", "N", "H"], "mix": ["M"], "mix4k": ["L"]}[a.what]; arms = [k for k in arms if k in (a.only or arms)]; few = D["shots"] if a.what in ("shots", "reads") else {}
    if all([there(out / f"judged_{k}.json.gz", ps) for k in arms]):
        return print("JUDGED BEFORE")
    files = {} if twin or few else {k: str(Path(a.dir) / f) for k, f in (WITHOUT if a.what == "without" else MIXED[a.what] if a.what in MIXED else FILES).items() if k in arms}
    e = build_llm(MODELS[rl if twin else host], files, 1, llama=True, dtype=a.dtype, gpu_memory_utilization=a.memory, max_num_seqs=a.max_seqs or (128 if ps[0]["id"].startswith("gsm8k") else 32 if a.what == "reads" and a.host == "llama" else 64), max_model_len=CAP + (max([SHOT_ROOM, *(D["room"][a.host][k] + 8 for k in arms if a.what == "reads" and k != "F")]) if few else 2048), enable_prefix_caching=True, seed=0, **({"tensor_parallel_size": a.cards} if getattr(a, "cards", 1) > 1 else {}))

    def nll(arm: str | None) -> float:
        o = e.generate([{"prompt_token_ids": q["ids"]} for q in D["check"]], SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0), lora_request=arm)
        return -float(np.mean([np.mean([x[t].logprob for x, t in zip(r.prompt_logprobs[q["p_len"]:], q["ids"][q["p_len"]:])]) for q, r in zip(D["check"], o)]))
    base = nll(None)
    for k in arms:
        arm = k if k in files else None; now = nll(arm); print(f"CHECK {k}: the Qwen model's answers cost {now:.3f} a token, {base:.3f} without a file", flush=True)
        if k in "SBML" and now > 0.8 * base or k == "P" and abs(now - base) < 1e-3:
            raise SystemExit(f"{k}: the engine does not run this adapter")
        if not there(out / f"judged_{k}.json.gz", ps):
            rules = stop_rules("abel", rl if twin else host); made_from = hashlib.sha256((few.get(k, "") + repr(sorted(rules.items()))).encode() + (Path(files[k]).read_bytes() if k in files and Path(files[k]).exists() else b"")).hexdigest()[:16]
            part = out / f"judged_{k}.part.json.gz"; how = [SamplingParams(**({"temperature": 1.0, "top_p": 0.95, "seed": p["n"]} if a.sampled else {"temperature": 0}), max_tokens=CAP, **rules) for p in ps]  # an answer that is asked again after a lost card gets the same random numbers
            save(out / f"judged_{k}.json.gz", rows(ps, answers(e, arm, [few.get(k, "") + p["prompt"] for p in ps], how, ps, part, D["check"][0]["ids"][0], f"{MODELS[rl if twin else host]} {files.get(k, 'plain')} {'sampled' if a.sampled else 'greedy'} {a.dtype} {CAP} {made_from}"))); part.unlink(missing_ok=True)
        s = [x["samples"][0] for x in load(out / f"judged_{k}.json.gz")]; print(f"JUDGED {k}: {100 * np.mean([x['right'] for x in s]):.1f}% right, {np.mean([x['n_tokens'] for x in s]):.0f} tokens, cut off {100 * np.mean([x['finish'] == 'length' for x in s]):.1f}%", flush=True)
    print("JUDGEEND", flush=True)


def check(a: argparse.Namespace) -> None:
    """The training code's cost of the same answers, plain and with each file, beside what the engine printed."""
    import torch
    from src.compiler.offline_compiler import load_text_causal_lm
    from src.compiler.rank_adapter import attach_rank_adapters, load_rank_adapters

    from step1_teacher_eval_audit import MODELS

    FILES = files_of(a.host); seen = dict(re.findall(r"CHECK ([ASPB]): the Qwen model's answers cost ([\d.]+)", Path(a.log).read_text())); m = load_text_causal_lm(MODELS[HOSTS[a.host][0]], device="cuda", dtype=getattr(torch, a.dtype), attn_implementation="sdpa").eval(); ads = attach_rank_adapters(m, rank=1); bad = []
    for k in ["A", *FILES]:
        if k in FILES:
            load_rank_adapters(ads, str(Path(a.dir) / FILES[k]))
        cost = []
        for q in load(Path(a.problems))["check"]:
            with torch.no_grad():
                x = torch.tensor([q["ids"]], device="cuda"); lp = m(x).logits[0, q["p_len"] - 1:-1].float().log_softmax(-1); cost.append(-float(lp.gather(1, x[0, q["p_len"]:, None]).mean()))
        now = float(np.mean(cost)); print(f"TRAINER {k}: {now:.3f}, the engine said {seen[k]}", flush=True); bad += [k] if abs(now - float(seen[k])) > 0.02 else []
    save(Path(a.out) / "check.json", {"bad": bad})
    if bad:
        raise SystemExit(f"{bad}: the engine does not run the trained file")


def verdict(a: argparse.Namespace) -> dict:
    """Both markings. A statement counts only if it holds under both."""
    gold = {p["id"]: p["gold"] for p in load(Path(a.problems))["problems"]}
    if all(i.startswith("gsm8k_test_") for i in gold):
        return home_ground(a, gold)
    both = {"as written in the rule": decide(a, lambda x, i: x["right"]), "kinder to answers without a box": decide(a, lambda x, i: kinder(x["text"], gold[i], x["finish"]))}; one, two = both.values()
    res = both | {"holds under both": {k: one[k] if one[k] == two[k] else [x for x in one[k] if x in two[k]] or "not shown" if isinstance(one[k], list) and isinstance(two[k], list) else "not shown" for k in one if k[0] in "123456"}}
    print(json.dumps(res, indent=1)); return res


def home_ground(a: argparse.Namespace, gold: dict[str, str]) -> dict:
    """GSM8K: one marking decides, made for answers that are whole numbers; the two older ones are printed for information only."""
    exact: dict = {}

    def table(mark, keep=None) -> dict:
        return {k: v for k, v in decide(a, mark, keep).items() if not k[0].isdigit()}
    new = table(lambda x, i: number_right(x["text"], gold[i], x["finish"]), exact); ok = lambda k, need: exact[k][0] >= need and exact[k][1] > 0  # noqa: E731
    new["statements, before the marks by hand"] = {"normal RL helps here": ok("R - A", 5), "the file helps with easy maths": ok("S - A", 5), "as good as normal RL here too": ok("S - A", 5) and exact["S - R"][1] > -3 if ok("R - A", 5) else "no yardstick", "part of it comes from the RL": ok("S - B", 3) if "S - B" in exact else "arm B is missing"}
    res = {"the number it ends on": new, "for information": {"original": table(lambda x, i: x["right"]), "kinder": table(lambda x, i: kinder(x["text"], gold[i], x["finish"]))}}; print(json.dumps(res, indent=1)); return res


def decide(a: argparse.Namespace, mark, keep: dict | None = None) -> dict:
    """`keep` gets every difference and the lower end of its interval, not rounded."""
    v, cut, box, ids = {}, {}, {}, None; arms = "".join(k for k in "ASPRBFG" if k in "ASR" or (Path(a.out) / f"judged_{k}.json.gz").exists()); page = {"F", "G"} <= set(arms)
    for k in arms:
        r = load(Path(a.out) / f"judged_{k}.json.gz"); now = [x["id"] for x in r]; ids = ids or now; assert now == ids and len(set(ids)) == len(ids); s = [x["samples"][0] for x in r]
        v[k], cut[k], box[k] = 100 * np.array([float(mark(x, i)) for x, i in zip(s, ids)]), round(100 * float(np.mean([x["finish"] == "length" for x in s])), 1), round(100 * float(np.mean([bool(re.search(r"\\boxed", x["text"])) for x in s])), 1)
    draw = np.random.default_rng(0).integers(len(ids), size=(10000, len(ids))); exact = lambda x: np.quantile(x[draw].mean(1), (0.0125, 0.9875)); q = lambda x: exact(x).round(1).tolist(); low = lambda k: exact(v[k[0]] - v[k[-1]])[0]  # noqa: E731
    d = {f"{x} - {y}": {"points": round(float((v[x] - v[y]).mean()), 2), "ci": q(v[x] - v[y])} for x, y in ("RA", "SA", "PA", "SR", "PR", "PS", "BA", "SB", "BR", *(("FA", "GA", "SF", "SG", "PF", "PG", "RF", "RG") if page else ())) if x in arms and y in arms}; ok = lambda k, need: float((v[k[0]] - v[k[-1]]).mean()) >= need and low(k) > 0  # noqa: E731
    if keep is not None:
        keep.update({k: (float((v[k[0]] - v[k[-1]]).mean()), float(low(k))) for k in d})
    rl = ok("R - A", 5); new = getattr(a, "host", "llama") != "llama" or "P" not in arms; works = {k: (rl or new) and ok(f"{k} - A", 5) for k in "SP" if k in arms}  # in the later families 2, 5 and 6 are read even without a yardstick
    res = {"problems": len(ids), "right": {k: {"judged": round(float(x.mean()), 1), "ci": q(x), "cut off": cut[k], "with a box": box[k]} for k, x in v.items()}, "minus": d, "1. normal RL helps here": "yes" if rl else "no yardstick",
           "2. a file carries across families": [k for k in works if works[k]] or "not shown", "3. as good as normal RL": [k for k in works if rl and works[k] and low(f"{k} - R") > -3] or "not shown", "4. our method is what does it": "yes" if works.get("P") and ok("P - S", 3) else "not shown"}
    if page:
        res["5. more than a page of examples"] = [k for k in works if works[k] and all(ok(f"{k} - {x}", 5) for x in "FG")] or "not shown"
    if "B" in arms:
        res["6. part of it comes from the RL"] = "yes" if works["S"] and ok("S - B", 3) else "not shown"
    if new:
        del res["4. our method is what does it"]; res["3. as good as normal RL"] = "decided after marking 150 answers by hand" if rl else "no yardstick"
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(required=True)
    p = sub.add_parser("problems"); p.set_defaults(run=problems); p.add_argument("rounds"); p.add_argument("out")
    p = sub.add_parser("shots"); p.set_defaults(run=shots); p.add_argument("problems"); p.add_argument("out")
    p = sub.add_parser("reads"); p.set_defaults(run=reads); p.add_argument("problems", help="with the two pages F and G"); p.add_argument("file"); p.add_argument("out")
    p = sub.add_parser("reading"); p.set_defaults(run=reading); p.add_argument("--host", choices=HOSTS, default="llama"); p.add_argument("problems"); p.add_argument("old"); p.add_argument("new"); p.add_argument("--mark", type=float, default=23.5, help="what counts as near normal RL in Llama; another number only if normal RL was run again in float16")
    p = sub.add_parser("texts"); p.set_defaults(run=texts); p.add_argument("out")
    p = sub.add_parser("mixlist"); p.set_defaults(run=mixlist); p.add_argument("out"); p.add_argument("judged", nargs="+", help="problem files whose questions must stay out"); p.add_argument("--more", action="store_true")
    p = sub.add_parser("mixwrite"); p.set_defaults(run=mixwrite); p.add_argument("list"); p.add_argument("out"); p.add_argument("--memory", type=float, default=0.93)
    p = sub.add_parser("mixfile"); p.set_defaults(run=mixfile); p.add_argument("list"); p.add_argument("answers"); p.add_argument("file", help="the file S"); p.add_argument("out"); p.add_argument("--each", type=int, default=1024); p.add_argument("--easy", type=int); p.add_argument("--more", nargs=2, metavar=("LIST", "ANSWERS"))
    p = sub.add_parser("install"); p.set_defaults(run=install); p.add_argument("file"); p.add_argument("host", choices=HOSTS)
    p = sub.add_parser("problems_for"); p.set_defaults(run=problems_for); p.add_argument("problems"); p.add_argument("host", choices=HOSTS); p.add_argument("out")
    p = sub.add_parser("gsm"); p.set_defaults(run=gsm); p.add_argument("problems", help="a file whose check answers are in this family's tokens"); p.add_argument("out")
    p = sub.add_parser("judge"); p.set_defaults(run=judge); p.add_argument("--host", choices=HOSTS, default="llama"); p.add_argument("problems"); p.add_argument("out"); p.add_argument("what", choices=("files", "twin", "without", "shots", "reads", "mix", "mix4k")); p.add_argument("--only", help="these arms of the group, such as SA"); p.add_argument("--sampled", action="store_true", help="temperature 1.0, top-p 0.95, as the makers of the RL versions test them"); p.add_argument("--dir"); p.add_argument("--dtype", default="bfloat16"); p.add_argument("--memory", type=float, default=0.93); p.add_argument("--cards", type=int, default=1, help="split the model over so many cards (plain models only)"); p.add_argument("--max-seqs", type=int, help="usually 64, 128 for the short answers of GSM8K, 32 for the long pages in Llama")
    p = sub.add_parser("check"); p.set_defaults(run=check); p.add_argument("--host", choices=HOSTS, default="llama"); p.add_argument("problems"); p.add_argument("out"); p.add_argument("--dir"); p.add_argument("--dtype", default="bfloat16"); p.add_argument("--log", default="/content/vt/out/log/llama")
    p = sub.add_parser("verdict"); p.set_defaults(run=verdict); p.add_argument("--host", choices=HOSTS, default="llama"); p.add_argument("problems"); p.add_argument("out")
    x = ap.parse_args(); x.run(x)
