"""Answers and RL shift of one host for scripts/gadget.py, whatever its tokenizer.

  python scripts/gadget_data.py problems OUT.json --n 1024                      # laptop: the same problems, in the same order, for every host
  python scripts/gadget_data.py sample REPO FOLDER --problems P.json            # vLLM: the plain host answers every problem once
  python scripts/gadget_data.py top REPO FOLDER                                 # the host's 32 likeliest tokens at every place of its answers
  python scripts/gadget_data.py teach rl|base FOLDER:REPO ... --problems P.json # one teacher model reads all hosts' answers
  python scripts/gadget_data.py join FOLDER:REPO ...                            # shift = RL teacher - its base, written for gadget.py

The host reads PROMPT; the teacher reads the prompt it was trained with. Both ask for a box. Tokens are matched by their bytes (cross_shift.py).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.compiler.cross_shift import fill_unmapped, own_stop, prepare, score_teacher, token_bytes  # noqa: E402, F401

PROMPT = ("A conversation between User and Assistant. The User asks a maths question, and the Assistant solves it step by step and puts the "
          "final answer within \\boxed{{}}.\n\nUser: {input}\n\nAssistant:")
STOPS = ["\nUser:", "\n\nUser"]
TEACHER = {"rl": "hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo", "base": "Qwen/Qwen2.5-7B"}
TEACHER_PROMPT = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{input}\nPlease reason step by step, and put your final answer "
                  "within \\boxed{{}}.<|im_end|>\n<|im_start|>assistant\n")
CAP, TOP, CLIP = 2048, 32, 3.0
GATE = {"answers": 700, "no_shift_percent": 25.0, "plain_kl": 0.02}


def problems(a: argparse.Namespace) -> None:
    import compile_v2 as cv

    x = [p["problem"] for p in cv.calibration_problems(a.seed, a.n)]
    Path(a.out).write_text(json.dumps(x)); print(len(x), "problems")


def finish(gen: list[int], text: str, reason, tok) -> list[int]:
    """The answer in tokens. A stop string is replaced by the host's own stop token: it chose to finish there.

    The token that starts the stop string often holds the end of the answer too ("}\\n\\n"): that end is written again."""
    if isinstance(reason, str):
        n = len(gen); dec = lambda n: tok.decode(gen[:n], skip_special_tokens=True)  # noqa: E731
        while n and not text.startswith(dec(n)):
            n -= 1
        return gen[:n] + tok(text[len(dec(n)):], add_special_tokens=False)["input_ids"] + [own_stop(tok)]
    return gen


def sample(a: argparse.Namespace) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok, P = AutoTokenizer.from_pretrained(a.repo), json.loads(Path(a.problems).read_text())
    llm = LLM(model=a.repo, dtype="bfloat16", max_model_len=CAP + 1024, max_num_seqs=512, seed=a.seed, enable_prefix_caching=True)
    ask = [{"prompt_token_ids": tok(PROMPT.format(input=p))["input_ids"]} for p in P]
    t = time.time(); outs = llm.generate(ask, SamplingParams(temperature=1.0, top_p=0.95, max_tokens=CAP, stop=STOPS, stop_token_ids=[own_stop(tok)]))
    rows = []
    for i, (q, o) in enumerate(zip(ask, outs)):
        c = o.outputs[0]; rows.append({"prompt": i, "p": q["prompt_token_ids"], "g": finish(list(c.token_ids), c.text, c.stop_reason, tok), "end": c.finish_reason})
    out = Path(a.folder); out.mkdir(parents=True, exist_ok=True); (out / "answers.json").write_text(json.dumps(rows))
    print(f"SAMPLED {a.repo}: {len(rows)} answers, {np.mean([len(r['g']) for r in rows]):.0f} tokens on average, {sum(r['end'] == 'length' for r in rows)} hit the limit, "
          f"{sum('boxed' in o.outputs[0].text for o in outs)} with a box, {time.time() - t:.0f}s", flush=True)


def load_answers(folder: Path, tok) -> list[dict]:
    """The answers as compile_v2 cleans them: no stubs, no endless loops, 32 tokens after the first box at most."""
    import compile_v2 as cv

    seqs = [{"ids": torch.tensor(r["p"] + r["g"]), "p_len": len(r["p"]), "g_len": len(r["g"]), "prompt_idx": r["prompt"]}
            for r in json.loads((folder / "answers.json").read_text()) if r["g"]]
    seqs, x = cv.clean(seqs, CAP); seqs, y = cv.cut_after_box(seqs, tok)
    print(f"{folder.name}: {len(seqs)} answers kept, {x | y}", flush=True)
    return seqs


@torch.no_grad()
def top(a: argparse.Namespace) -> None:
    from gadget import Host

    h, out = Host(a.repo, a.folder, "cuda" if torch.cuda.is_available() else "cpu"), Path(a.folder)
    seqs = load_answers(out, h.tok)
    n = [q["g_len"] for q in seqs]; off = np.concatenate([[0], np.cumsum(n)])
    ids = [q["ids"].numpy().astype(np.int32) for q in seqs]
    T, lp = np.zeros((off[-1], TOP), np.int32), np.zeros((off[-1], TOP), np.float16)
    np.save(out / "ids.npy", np.concatenate(ids)); np.save(out / "idoff.npy", np.concatenate([[0], np.cumsum([len(x) for x in ids])])); np.save(out / "off.npy", off)
    np.save(out / "plen.npy", np.array([q["p_len"] for q in seqs])); np.save(out / "prompt.npy", np.array([q["prompt_idx"] for q in seqs]))
    h.ids, h.idoff = np.concatenate(ids), np.load(out / "idoff.npy")
    for p in h.passes(list(range(len(seqs))), a.pass_tokens):
        L = max(len(ids[i]) for i in p); x = torch.zeros(len(p), L, dtype=torch.long)
        for r, i in enumerate(p):
            x[r, :len(ids[i])] = seqs[i]["ids"]
        H = h.hidden(x)
        for r, i in enumerate(p):
            for s in range(0, n[i], 1024):  # the place that predicts answer token j is p_len - 1 + j
                e = min(n[i], s + 1024); lg = h.logits(H[r, seqs[i]["p_len"] - 1 + s:seqs[i]["p_len"] - 1 + e])
                v, k = lg.log_softmax(-1).topk(TOP); T[off[i] + s:off[i] + e] = k.cpu().numpy(); lp[off[i] + s:off[i] + e] = v.cpu().numpy()
    np.save(out / "top.npy", T); np.save(out / "host.npy", lp)
    print(f"TOP {a.repo}: {off[-1]} places, answer token among the 32 in {100 * np.mean([(T[off[i] + j] == ids[i][seqs[i]['p_len'] + j]).any() for i in range(0, len(seqs), 9) for j in range(n[i])]):.1f}%", flush=True)


def matched(folder: Path, repo: str, P: list[str], tea_tok) -> tuple[list[dict], dict]:
    """The host's places and candidates in the teacher's tokens."""
    from transformers import AutoTokenizer

    f = {k: np.load(folder / f"{k}.npy") for k in ("ids", "idoff", "off", "plen", "prompt", "top", "host")}
    seqs = [{"ids": torch.from_numpy(f["ids"][f["idoff"][i]:f["idoff"][i + 1]].astype(np.int64)), "p_len": int(f["plen"][i]), "prompt_idx": int(f["prompt"][i]),
             "top_idx": torch.from_numpy(f["top"][f["off"][i]:f["off"][i + 1]]), "lp_m2": torch.from_numpy(f["host"][f["off"][i]:f["off"][i + 1]])} for i in range(len(f["plen"]))]
    return seqs, prepare(seqs, AutoTokenizer.from_pretrained(repo), tea_tok, [TEACHER_PROMPT.format(input=P[q["prompt_idx"]]) for q in seqs])


def teach(a: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo = a.teacher or TEACHER[a.role]; tok, P, dev = AutoTokenizer.from_pretrained(repo), json.loads(Path(a.problems).read_text()), "cuda" if torch.cuda.is_available() else "cpu"
    lm = AutoModelForCausalLM.from_pretrained(repo, dtype=getattr(torch, a.dtype), attn_implementation="sdpa").to(dev).eval().requires_grad_(False)
    for spec in a.hosts:
        folder, host = spec.split(":", 1); t = time.time(); seqs, info = matched(Path(folder), host, P, tok)
        with torch.inference_mode():
            score_teacher(lm, seqs, "lp", tok, batch_size=a.batch, device=dev)
        lp = torch.cat([q["lp"] for q in seqs]); assert torch.isfinite(lp).all(), "not finite: use --dtype float32"
        np.save(Path(folder) / f"teacher_{a.role}.npy", lp.numpy().astype(np.float32)); np.save(Path(folder) / "mapped.npy", torch.cat([q["mapped"] for q in seqs]).numpy())
        print(f"TAUGHT {a.role} {host}: {len(lp)} places, {info}, {time.time() - t:.0f}s", flush=True)


def join(a: argparse.Namespace) -> None:
    """Writes the shift. Stops the job when a host's data is too thin to train on or to compare with (GATE, fixed in PREREGISTERED_GADGET.md)."""
    res = {}
    for spec in a.hosts:
        f = Path(spec.split(":", 1)[0]); off = np.load(f / "off.npy"); x = {k: np.load(f / f"{n}.npy") for k, n in (("lp_m1_rl", "teacher_rl"), ("lp_m1_base", "teacher_base"), ("lp_m2", "host"), ("mapped", "mapped"))}
        q = fill_unmapped([{k: torch.from_numpy(v[off[i]:off[i + 1]]) for k, v in x.items()} for i in range(len(off) - 1)], CLIP)
        s = torch.cat([r["lp_m1_rl"] - r["lp_m1_base"] for r in q]).clamp(-CLIP, CLIP).numpy()
        np.save(f / "shift.npy", np.round(s * 256).astype(np.int16)); p = np.exp(x["lp_m2"].astype(np.float32))
        rest = np.clip(1 - p.sum(-1, keepdims=True), 1e-6, None); lp = np.log(np.concatenate([p.clip(1e-12), rest], -1)); g = lp.copy(); g[:, :-1] += s; g -= np.logaddexp.reduce(g, -1, keepdims=True)
        r = {"answers": len(off) - 1, "places": int(off[-1]), "no_shift_percent": round(100 * float(torch.cat([r["no_target"] for r in q]).float().mean()), 2),
             "shift_size": round(float(np.sqrt((p * s ** 2).sum(-1).mean())), 4), "plain_kl": round(float((np.exp(g) * (g - lp)).sum(-1).mean()), 5)}
        r["good"] = r["answers"] >= GATE["answers"] and r["no_shift_percent"] <= GATE["no_shift_percent"] and r["plain_kl"] >= GATE["plain_kl"]
        res[spec.split(":", 1)[1]] = r; print("JOINED", spec, json.dumps(r), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    if not all(r["good"] for r in res.values()):
        sys.exit("GATE: " + ", ".join(k for k, r in res.items() if not r["good"]))


def main() -> None:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(required=True)
    p = sub.add_parser("problems"); p.set_defaults(run=problems); p.add_argument("out"); p.add_argument("--n", type=int, default=1024); p.add_argument("--seed", type=int, default=42)
    p = sub.add_parser("sample"); p.set_defaults(run=sample); p.add_argument("repo"); p.add_argument("folder"); p.add_argument("--problems", required=True); p.add_argument("--seed", type=int, default=42)
    p = sub.add_parser("top"); p.set_defaults(run=top); p.add_argument("repo"); p.add_argument("folder"); p.add_argument("--pass-tokens", type=int, default=16000)
    p = sub.add_parser("teach"); p.set_defaults(run=teach); p.add_argument("role", choices=("rl", "base")); p.add_argument("hosts", nargs="+"); p.add_argument("--problems", required=True)
    p.add_argument("--teacher"); p.add_argument("--dtype", default="float16"); p.add_argument("--batch", type=int, default=8)
    p = sub.add_parser("join"); p.set_defaults(run=join); p.add_argument("hosts", nargs="+"); p.add_argument("--out")
    a = ap.parse_args(); a.run(a)


if __name__ == "__main__":
    main()
