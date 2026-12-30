"""Home check (PREREGISTERED_NAMES.md): does the rule of step 1 give Qwen3-1.7B more right answers when it is installed there?

  python scripts/names_home.py problems OUT.json                                      # laptop: problems 1024-2175 of the usual order, with answers
  python scripts/names_home.py run P.json OUT --rule self_0.pt --proj proj_r17.pt --lora NAME=FILE ... --data DATA --states R17    # GPU, vLLM
      --seen SCORES.json: practice scores of a run that was cut off; those settings are not run again
  python scripts/names_home.py verdict OUT                                            # anywhere

Arms: base; rule (the host reads itself, the push is added before its output); one arm per --lora file (rank-1 adapters written by `gadget.py fit`).
Every arm chooses its temperature, and every arm but base also its size (1 or 2), on problems 1024-1151. The chosen setting is scored once on problems 1152-1663.
"""
import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
REPO, FIRST, PICK, JUDGE, CAP = "Qwen/Qwen3-1.7B-Base", 1024, 128, 512, 2048
TEMPS, SIZES, N_PICK, N_JUDGE = (0.0, 0.3, 0.5, 0.7, 1.0), (1.0, 2.0), 4, 4


def problems(a: argparse.Namespace) -> None:
    import compile_v2 as cv
    from datasets import load_dataset
    from src.eval_harness.verifiers import extract_boxed

    train = load_dataset("SevenAIGmbH/MATH-lighteval", "default", split="train"); out = []
    for p in cv.calibration_problems(42, FIRST + PICK + 2 * JUDGE)[FIRST:]:
        r = train[int(p["id"].split("_")[-1])]; assert r["problem"] == p["problem"]
        out.append({"id": p["id"], "problem": p["problem"], "gold": extract_boxed(r["solution"]), "prompt": cv.audit.build_prompt(p["problem"], "simplerl")})
    assert len({p["id"] for p in out}) == PICK + 2 * JUDGE and all(p["gold"] for p in out[:PICK + JUDGE]); out = [p for p in out if p["gold"]]  # number 1906 has no printed answer
    Path(a.out).write_text(json.dumps(out)); print(len(out), "problems")


# ---------------------------------------------------------------- the rule inside the model
class Installed(torch.nn.Module):
    """push(w) = t log p(w) + b_w + c_w . U x on the 32 likeliest words, as in scripts/names_step1.py; x = whitened states at three depths."""

    def __init__(self, rule: str, proj: str):
        super().__init__(); s, z = torch.load(rule, map_location="cpu", weights_only=False), torch.load(proj, map_location="cpu", weights_only=False)
        i, k = s["info"], s["info"]["k"]; assert not i["deep"]; self.depths = z["depths"]
        self.register_buffer("mu", torch.stack(z["mu"])); self.register_buffer("P", torch.stack([p[:, :k] for p in z["P"]]))  # depths x d x k
        self.register_buffer("U", s["state"]["U"]); self.register_buffer("C", s["state"]["C"]); self.register_buffer("b", s["state"]["b"]); self.register_buffer("t", s["state"]["t"])
        small = torch.full((200000,), len(s["words"])); small[s["words"]] = torch.arange(len(s["words"])); self.register_buffer("small", small)

    def push(self, states: torch.Tensor, lp: torch.Tensor, top: torch.Tensor) -> torch.Tensor:
        """states [n, depths, d]; lp: log-probs of the 32 likeliest words. The push leaves the 32 words the probability they have together."""
        x = torch.einsum("nqd,qdk->nqk", states.float() - self.mu, self.P).flatten(1); h = lp.log_softmax(-1); c = self.small[top]
        d = self.t * h + (self.b[c] + torch.einsum("nkr,nr->nk", self.C[c], x @ self.U)) * (c < len(self.b) - 1)
        return (d - (d + h).logsumexp(-1, keepdim=True)).clamp(-3, 3)

    def change(self, logits: torch.Tensor, states: torch.Tensor, size: float) -> torch.Tensor:
        lp = logits.float().log_softmax(-1); v, top = lp.topk(32, -1); return lp.scatter(-1, top, v + size * self.push(states, v, top))


def engine(rule: str, proj: str, **kw):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # the class below exists in this process only
    from vllm import LLM, ModelRegistry
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

    from src.eval_harness import native_adapter as na

    class Qwen3WithRule(Qwen3ForCausalLM):
        """forward() hands the states of three depths on beside the last one, because only compute_logits() knows which places are asked for."""

        def load_weights(self, weights):
            loaded = super().load_weights(weights); na.attach(self, 1); w = self.lm_head.weight if hasattr(self.lm_head, "weight") else self.model.embed_tokens.weight
            object.__setattr__(self, "rule", Installed(rule, proj).to(w.device)); self.size = 0.0; self.seen = {}
            for q, k in enumerate(self.rule.depths):
                self.model.layers[k - 1].register_forward_hook(lambda m, i, o, q=q: self.seen.__setitem__(q, o[0] + o[1] if isinstance(o, tuple) else o))  # vLLM keeps "MLP out" and "residual" apart; added at once, the residual may be changed in place later
            return loaded

        def forward(self, *a, **k):
            last = super().forward(*a, **k); return torch.cat([last, *(self.seen[q] for q in range(len(self.rule.depths)))], -1)

        def compute_logits(self, h):
            d = h.shape[-1] // (1 + len(self.rule.depths)); lg = super().compute_logits(h[:, :d])
            return lg if not self.size or lg is None else self.rule.change(lg, h[:, d:].view(len(h), -1, d), self.size).to(lg.dtype if lg.dtype == torch.float32 else torch.float32)

    ModelRegistry.register_model("Qwen3WithRule", Qwen3WithRule)
    return LLM(model=REPO, dtype="bfloat16", hf_overrides={"architectures": ["Qwen3WithRule"]}, enforce_eager=True, enable_prefix_caching=True, max_model_len=4096, **kw)


def use(llm, rule_size: float, lora: dict | None, lora_size: float) -> None:
    """Switch the rule and the inner adapter. B is scaled, so size 2 is twice the change of every layer."""
    from src.eval_harness import native_adapter as na

    def f(m):
        m.size = rule_size
        if lora is None:
            return na.load(m, None, 1)
        torch.save({f"model.{k}": {"lora_A": a, "lora_B": b * lora_size} for k, (a, b) in lora.items()}, "/tmp/now.pt"); return na.load(m, "/tmp/now.pt", 1)
    llm.apply_model(f)
    if llm.reset_prefix_cache() is not True:
        raise RuntimeError("the prompt cache could not be cleared")


def check(llm, a: argparse.Namespace, loras: dict) -> None:
    """The engine's change of the log-prob of every real word of 12 cached answers, against the training code's push at the same places. Then every adapter: on, twice, off."""
    import names_step1 as n1
    from names_compile import keep_mass
    from vllm import SamplingParams

    f = Path(a.data); L = {k: np.load(f / f"{k}.npy", mmap_mode="r") for k in ("ids", "idoff", "off", "plen", "prompt", "top", "base_lp")}; X = np.load(Path(a.states) / "x.npy", mmap_mode="r")
    s = torch.load(a.rule, map_location="cpu", weights_only=False); m = n1.Rule(len(s["words"]), *(s["info"][k] for k in ("k", "r", "drop")), torch.Generator()); m.load_state_dict(s["state"]); m.eval()
    small = torch.full((200000,), len(s["words"])); small[s["words"]] = torch.arange(len(s["words"]))
    pick = [i for i in np.flatnonzero((L["prompt"] >= 128) & (L["prompt"] < 192)) if L["idoff"][i + 1] - L["idoff"][i] < 1500][:12]; place, plain, push = [], [], []
    for i in pick:  # what the training code says about the real words that lie among the 32 likeliest
        q = slice(L["off"][i], L["off"][i + 1]); base, top = torch.from_numpy(np.array(L["base_lp"][q])), torch.from_numpy(np.array(L["top"][q], dtype=np.int64)); h = base[:, :-1].log_softmax(-1)
        with torch.no_grad():
            d = keep_mass(m(torch.from_numpy(np.array(X[q])), h, small[top]), base[:, :-1]).clamp(-3, 3)
        ids = torch.from_numpy(np.array(L["ids"][L["idoff"][i] + L["plen"][i]:L["idoff"][i + 1]], dtype=np.int64)); hit = top == ids[:, None]; place.append((ids, hit.any(-1))); plain.append(base[:, :-1][hit]); push.append(d[hit])
    plain, push = torch.cat(plain), torch.cat(push)

    def engine_says() -> torch.Tensor:
        outs = llm.generate([{"prompt_token_ids": L["ids"][L["idoff"][i]:L["idoff"][i + 1]].tolist()} for i in pick], SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0))
        return torch.cat([torch.tensor([x[int(t)].logprob for x, t in zip(o.prompt_logprobs[L["plen"][i]:], ids)])[ok] for i, o, (ids, ok) in zip(pick, outs, place)])

    use(llm, 0.0, None, 1.0); off = engine_says(); use(llm, 1.0, None, 1.0); on = engine_says() - off; noise, gap, r = (off - plain).abs().mean().item(), ((on - push).abs().mean() / push.abs().mean()).item(), np.corrcoef(on, push)[0, 1]
    print(f"CHECK rule: plain log-probs differ by {noise:.4f}; the engine's push against the training code's: gap {gap:.3f} of its size {push.abs().mean():.4f}, correlation {r:.4f} (one block off gives about 0.15-0.20 and 0.99)", flush=True)
    if not (noise < 0.06 and gap < 0.12 and r > 0.95):
        raise SystemExit("the engine and the training code disagree about the rule")
    for name, lora in loras.items():
        use(llm, 0.0, lora, 1.0); a1 = engine_says() - off; use(llm, 0.0, lora, 2.0); a2 = engine_says() - off; use(llm, 0.0, None, 1.0); back = (engine_says() - off).abs().mean().item()
        print(f"CHECK adapter {name}: moves log-probs by {a1.abs().mean():.4f}, at size 2 by {a2.abs().mean():.4f}, afterwards off by {back:.5f}; correlation with the rule's push {np.corrcoef(a1, push)[0, 1]:.3f}", flush=True)
        if not (a1.abs().mean() > 0.01 and a2.abs().mean() > 1.2 * a1.abs().mean() and back < 0.01):
            raise SystemExit(f"adapter {name} is not switched on or off properly")


# ---------------------------------------------------------------- the run
def run(a: argparse.Namespace) -> None:
    from vllm import SamplingParams

    from analyze_v2 import grade
    from step1_teacher_eval_audit import CHATML_STOP_IDS

    out, t0 = Path(a.out), time.time(); out.mkdir(parents=True, exist_ok=True); P = json.loads(Path(a.problems).read_text()); pick, halves = P[:PICK], {"judge": P[PICK:PICK + JUDGE], "more": P[PICK + JUDGE:]}; assert len(halves["judge"]) == JUDGE and len(halves["more"]) == JUDGE - 1
    llm = engine(a.rule, a.proj, gpu_memory_utilization=a.memory, max_num_seqs=256, seed=0)
    loras = {n: torch.load(f, map_location="cpu", weights_only=False)["lora"] for n, f in (x.split("=", 1) for x in a.lora)}; arms = ["base", "rule", *loras]; check(llm, a, loras)

    seen = {tuple(k.split()): v for k, v in json.loads(Path(a.seen).read_text()).items()} if a.seen else {}  # practice scores of a run that was cut off: "arm size temperature" -> % right

    def ask(arm: str, size: float, jobs: list[tuple[str, float, list[dict], int, int]]) -> list[float]:
        """jobs: (tag, temperature, problems, samples, seed). They are written together, so that the longest answers are waited for once; every job gets its own file. Returns % right of each."""
        name = lambda tag, temp: out / f"{tag}__{arm}__x{size:g}__T{temp:g}.json.gz"; old = lambda tag, temp: seen.get((arm, f"{size:g}", f"{temp:g}")) if tag == "pick" else None  # noqa: E731
        todo = [j for j in jobs if old(*j[:2]) is None and not name(*j[:2]).exists()]
        if todo:
            use(llm, size if arm == "rule" else 0.0, loras.get(arm), size)
            sp = [SamplingParams(n=n if temp else 1, temperature=temp, top_p=0.95, max_tokens=CAP, stop_token_ids=CHATML_STOP_IDS, seed=seed) for _, temp, ps, n, seed in todo for _ in ps]
            every = iter(llm.generate([p["prompt"] for j in todo for p in j[2]], sp))
        for tag, temp, ps, n, _ in todo:
            f, got = name(tag, temp), [next(every) for _ in ps]; assert all(g.prompt in (None, p["prompt"]) and len(g.outputs) == (n if temp else 1) for p, g in zip(ps, got))
            rows = [{"id": p["id"], "gold": p["gold"], "samples": [{"text": o.text, "n_tokens": len(o.token_ids), "finish": o.finish_reason} for o in g.outputs]} for p, g in zip(ps, got)]
            for r in rows:
                for s in r["samples"]:
                    s["right"] = grade(s["text"], r["gold"], "simplerl")
            tmp = f.with_suffix(".tmp"); tmp.write_bytes(gzip.compress(json.dumps(rows).encode())); os.replace(tmp, f)
        res = []
        for tag, temp, *_ in jobs:
            if old(tag, temp) is not None:
                res.append(old(tag, temp)); print("SEEN BEFORE", tag, arm, f"size {size:g} T {temp:g}: {res[-1]:.1f}% right", flush=True); continue
            rows = json.loads(gzip.decompress(name(tag, temp).read_bytes())); s = [x for r in rows for x in r["samples"]]; res.append(100 * float(np.mean([np.mean([x["right"] for x in r["samples"]]) for r in rows])))
            print(f"{time.time() - t0:.0f}s", tag, arm, f"size {size:g} T {temp:g}: {res[-1]:.1f}% right, {np.mean([x['n_tokens'] for x in s]):.0f} tokens, cut off {100 * np.mean([x['finish'] == 'length' for x in s]):.1f}%", flush=True)
        return res

    chosen = {}
    for arm in arms:
        chosen[arm] = max((x, -s, -t) for s in (SIZES if arm != "base" else (1.0,)) for t, x in zip(TEMPS, ask(arm, s, [("pick", t, pick, N_PICK, 1) for t in TEMPS])))
        (out / "chosen.json").write_text(json.dumps({k: {"pick": v[0], "size": -v[1], "temp": -v[2]} for k, v in chosen.items()}))
    carrier = max((k for k in ("rule", "self") if k in chosen), key=lambda k: chosen[k][0]); order = ["base", carrier, *(k for k in arms if k not in ("base", carrier))]; turns = [["judge"], ["more"]]
    if 0 in (chosen["base"][2], chosen[carrier][2]):  # then both halves are needed whatever the first one says
        turns = [["judge", "more"]]
    for turn in turns:
        for arm in order:
            ask(arm, -chosen[arm][1], [(half, -chosen[arm][2], halves[half], N_JUDGE, 2) for half in turn])
            if arm != "base":
                v = verdict(argparse.Namespace(out=a.out))
        if v["decision"] != "512 more":
            break
    print("HOMEEND", flush=True)


def verdict(a: argparse.Namespace) -> dict:
    """Right answers on the judged problems, differences to base with 95% intervals by drawing problems, and the decision of PREREGISTERED_NAMES.md."""
    out = Path(a.out); ch = json.loads((out / "chosen.json").read_text()); acc, ids = {}, None; name = lambda half, arm: out / f"{half}__{arm}__x{ch[arm]['size']:g}__T{ch[arm]['temp']:g}.json.gz"  # noqa: E731
    carrier = max((k for k in ("rule", "self") if k in ch), key=lambda k: ch[k]["pick"]); both = all(name("more", k).exists() for k in ("base", carrier)); halves = ("judge", "more") if both else ("judge",)  # base and the carrier decide
    ch = {k: v for k, v in ch.items() if k in ("base", carrier) or all(name(half, k).exists() for half in halves)}  # the other arms as far as they are there
    for arm in ch:
        rows = [r for half in halves for r in json.loads(gzip.decompress(name(half, arm).read_bytes()))]; now = [r["id"] for r in rows]; ids = ids or now; assert now == ids and len(set(ids)) == len(ids)
        acc[arm] = np.array([np.mean([s["right"] for s in r["samples"]]) for r in rows]) * 100
    draw = np.random.default_rng(0).integers(len(ids), size=(5000, len(ids))); q = lambda x: np.quantile(x[draw].mean(1), (0.025, 0.975)).round(2).tolist()  # noqa: E731
    res = {"problems": len(ids), "arms": {k: ch[k] | {"right": round(float(v.mean()), 2), "ci": q(v)} for k, v in acc.items()}, "minus_base": {k: {"points": round(float((v - acc["base"]).mean()), 2), "ci": q(v - acc["base"])} for k, v in acc.items() if k != "base"}}
    d = acc[carrier] - acc["base"]; good = d.mean() >= 3 and q(d)[0] > 0; one = 0 in (ch["base"]["temp"], ch[carrier]["temp"])  # one answer per problem at temperature 0
    res |= {"carrier": carrier, "decision": ("go on" if good else "stop") if both else "512 more" if one else "go on" if good else "stop" if d.mean() < 1 else "512 more"}
    (out / "verdict.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1), flush=True); return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(required=True)
    p = sub.add_parser("problems"); p.set_defaults(run=problems); p.add_argument("out")
    p = sub.add_parser("run"); p.set_defaults(run=run); p.add_argument("problems"); p.add_argument("out"); p.add_argument("--rule", required=True); p.add_argument("--proj", required=True)
    p.add_argument("--lora", nargs="*", default=[]); p.add_argument("--data", required=True); p.add_argument("--states", required=True); p.add_argument("--memory", type=float, default=0.85); p.add_argument("--seen")
    p = sub.add_parser("verdict"); p.set_defaults(run=verdict); p.add_argument("out")
    x = ap.parse_args(); x.run(x)
