"""Qwen's RL as a small file in Llama-3.1-8B, against Llama's own normal RL (PREREGISTERED_LLAMA.md)

  python scripts/other_family.py problems ROUNDS.json OUT.json      # laptop: the judged problems with Llama's prompt, and stored answers for a check
  python scripts/other_family.py judge P.json OUT files --dir DIR   # GPU, vLLM: S, P and A (DIR holds q4_sft_s42.pt and q4_port_s42.pt)
  python scripts/other_family.py judge P.json OUT twin              # GPU, vLLM: R
  python scripts/other_family.py verdict OUT                        # anywhere
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from votes import CAP, load, save, there  # noqa: E402

HOST, TWIN, FILES = "NousResearch/Meta-Llama-3.1-8B", "hkust-nlp/Llama-3.1-8B-SimpleRL-Zoo", {"S": "q4_sft_s42.pt", "P": "q4_port_s42.pt"}


def problems(a: argparse.Namespace) -> None:
    import torch
    from step1_teacher_eval_audit import SIMPLERL_PROMPT, build_prompt

    head, tail = SIMPLERL_PROMPT.split("{input}"); out = []; tail = tail.replace("{{}}", "{}")
    for p in load(Path(a.rounds)):
        if p["n"] >= 4224:
            assert p["prompt"].startswith(head) and p["prompt"].endswith(tail); out.append({**p, "prompt": build_prompt(p["prompt"][len(head):-len(tail)], "abel")})
    c = torch.load(ROOT / "results/adapters_v2/7b_llama8b/cache_rollouts_teacher_f16_s42_m2048_n1024.pt", map_location="cpu", weights_only=False)["seqs"]; q = [s for s in c if 200 <= s["g_len"] <= 600][:12]
    save(Path(a.out), {"problems": out, "check": [{"ids": s["ids"].tolist(), "p_len": int(s["p_len"])} for s in q]}); print(len(out), "problems,", len(q), "answers for the check")


def rows(ps: list[dict], outs: list) -> list[dict]:
    from analyze_v2 import grade

    return [{"id": p["id"], "n": p["n"], "samples": [{"text": c.text, "n_tokens": len(c.token_ids), "finish": c.finish_reason, "right": grade(c.text, p["gold"], "abel")} for c in o.outputs]} for p, o in zip(ps, outs, strict=True)]


def judge(a: argparse.Namespace) -> None:
    from src.eval_harness.native_adapter import build_llm
    from step1_teacher_eval_audit import stop_rules
    from vllm import SamplingParams

    D, out = load(Path(a.problems)), Path(a.out); ps, twin = D["problems"], a.what == "twin"; arms = ["R"] if twin else ["S", "P", "A"]
    if all([there(out / f"judged_{k}.json.gz", ps) for k in arms]):
        return print("JUDGED BEFORE")
    files = {} if twin else {k: str(Path(a.dir) / f) for k, f in FILES.items()}
    e = build_llm(TWIN if twin else HOST, files, 1, llama=True, dtype=a.dtype, gpu_memory_utilization=a.memory, max_num_seqs=a.max_seqs, max_model_len=CAP + 2048, enable_prefix_caching=True, seed=0)

    def nll(arm: str | None) -> float:
        o = e.generate([{"prompt_token_ids": q["ids"]} for q in D["check"]], SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0), lora_request=arm)
        return -float(np.mean([np.mean([x[t].logprob for x, t in zip(r.prompt_logprobs[q["p_len"]:], q["ids"][q["p_len"]:])]) for q, r in zip(D["check"], o)]))
    base = nll(None)
    for k in arms:
        arm = k if k in files else None; now = nll(arm); print(f"CHECK {k}: the Qwen model's answers cost {now:.3f} a token, {base:.3f} without a file", flush=True)
        if k == "S" and now > 0.8 * base or k == "P" and abs(now - base) < 1e-3:
            raise SystemExit(f"{k}: the engine does not run this adapter")
        if not there(out / f"judged_{k}.json.gz", ps):
            r = e.generate([p["prompt"] for p in ps], SamplingParams(temperature=0, max_tokens=CAP, **stop_rules("abel", "rl_llama_8b" if twin else "llama_8b")), lora_request=arm); assert all(o.prompt_token_ids[0] == 128000 != o.prompt_token_ids[1] for o in r); save(out / f"judged_{k}.json.gz", rows(ps, r))  # one start token, as in training
        s = [x["samples"][0] for x in load(out / f"judged_{k}.json.gz")]; print(f"JUDGED {k}: {100 * np.mean([x['right'] for x in s]):.1f}% right, {np.mean([x['n_tokens'] for x in s]):.0f} tokens, cut off {100 * np.mean([x['finish'] == 'length' for x in s]):.1f}%", flush=True)
    print("JUDGEEND", flush=True)


def verdict(a: argparse.Namespace) -> dict:
    v, cut, box, ids = {}, {}, {}, None
    for k in "ASPR":
        r = load(Path(a.out) / f"judged_{k}.json.gz"); now = [x["id"] for x in r]; ids = ids or now; assert now == ids and len(set(ids)) == len(ids); s = [x["samples"][0] for x in r]
        v[k], cut[k], box[k] = 100 * np.array([float(x["right"]) for x in s]), round(100 * float(np.mean([x["finish"] == "length" for x in s])), 1), round(100 * float(np.mean([bool(re.search(r"\\boxed", x["text"])) for x in s])), 1)
    draw = np.random.default_rng(0).integers(len(ids), size=(10000, len(ids))); q = lambda x: np.quantile(x[draw].mean(1), (0.0125, 0.9875)).round(1).tolist()  # noqa: E731
    d = {f"{x} - {y}": {"points": round(float((v[x] - v[y]).mean()), 2), "ci": q(v[x] - v[y])} for x, y in ("RA", "SA", "PA", "SR", "PR", "PS")}; ok = lambda k, need: d[k]["points"] >= need and d[k]["ci"][0] > 0  # noqa: E731
    rl = ok("R - A", 5); works = {k: ok(f"{k} - A", 5) for k in "SP"}
    res = {"problems": len(ids), "right": {k: {"judged": round(float(x.mean()), 1), "ci": q(x), "cut off": cut[k], "with a box": box[k]} for k, x in v.items()}, "minus": d, "1. normal RL helps here": "yes" if rl else "no yardstick",
           "2. a file carries across families": [k for k in works if works[k]] or "not shown", "3. as good as normal RL": [k for k in works if rl and works[k] and d[f"{k} - R"]["ci"][0] > -3] or "not shown", "4. our method is what does it": "yes" if works["P"] and ok("P - S", 3) else "not shown"}
    print(json.dumps(res, indent=1)); return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(required=True)
    p = sub.add_parser("problems"); p.set_defaults(run=problems); p.add_argument("rounds"); p.add_argument("out")
    p = sub.add_parser("judge"); p.set_defaults(run=judge); p.add_argument("problems"); p.add_argument("out"); p.add_argument("what", choices=("files", "twin")); p.add_argument("--dir"); p.add_argument("--dtype", default="bfloat16"); p.add_argument("--memory", type=float, default=0.93); p.add_argument("--max-seqs", type=int, default=64)
    p = sub.add_parser("verdict"); p.set_defaults(run=verdict); p.add_argument("out")
    x = ap.parse_args(); x.run(x)
