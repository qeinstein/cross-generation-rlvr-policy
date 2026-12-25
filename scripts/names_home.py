"""Home check (PREREGISTERED_NAMES.md): does the rule of step 1 give Qwen3-1.7B more right answers when it is installed there?

  python scripts/names_home.py problems OUT.json                                      # laptop: problems 1024-1663 of the usual order, with answers
  python scripts/names_home.py run P.json OUT --rule self_0.pt --proj proj_r17.pt --lora NAME=FILE ... --data DATA --states R17    # GPU, vLLM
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
    for p in cv.calibration_problems(42, FIRST + PICK + JUDGE)[FIRST:]:
        r = train[int(p["id"].split("_")[-1])]; assert r["problem"] == p["problem"]
        out.append({"id": p["id"], "problem": p["problem"], "gold": extract_boxed(r["solution"]), "prompt": cv.audit.build_prompt(p["problem"], "simplerl")})
    assert len({p["id"] for p in out}) == PICK + JUDGE and all(p["gold"] for p in out); Path(a.out).write_text(json.dumps(out)); print(len(out), "problems")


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
                self.model.layers[k - 1].register_forward_hook(lambda m, i, o, q=q: self.seen.__setitem__(q, o[0] if isinstance(o, tuple) else o))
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


def check(llm, a: argparse.Namespace) -> None:
    """The engine's log-prob of every word of some cached answers, with the rule on, against the training code's numbers for the same places."""
    import names_step1 as n1
    from names_compile import keep_mass
    from vllm import SamplingParams

    f = Path(a.data); L = {k: np.load(f / f"{k}.npy", mmap_mode="r") for k in ("ids", "idoff", "off", "plen", "prompt", "top", "base_lp")}; X = np.load(Path(a.states) / "x.npy", mmap_mode="r")
    s = torch.load(a.rule, map_location="cpu", weights_only=False); m = n1.Rule(len(s["words"]), *(s["info"][k] for k in ("k", "r", "drop")), torch.Generator()); m.load_state_dict(s["state"]); m.eval()
    small = torch.full((200000,), len(s["words"])); small[s["words"]] = torch.arange(len(s["words"])); gaps = {0.0: [], 1.0: []}; moved = []
    pick = [i for i in np.flatnonzero((L["prompt"] >= 128) & (L["prompt"] < 192)) if L["idoff"][i + 1] - L["idoff"][i] < 1500][:8]
    for size in gaps:
        use(llm, size, None, 1.0)
        outs = llm.generate([{"prompt_token_ids": L["ids"][L["idoff"][i]:L["idoff"][i + 1]].tolist()} for i in pick], SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0))
        for i, o in zip(pick, outs):
            q = slice(L["off"][i], L["off"][i + 1]); base, top = torch.from_numpy(np.array(L["base_lp"][q])), torch.from_numpy(np.array(L["top"][q], dtype=np.int64)); h = base[:, :-1].log_softmax(-1)
            with torch.no_grad():
                d = keep_mass(m(torch.from_numpy(np.array(X[q])), h, small[top]), base[:, :-1]).clamp(-3, 3)
            ids = torch.from_numpy(np.array(L["ids"][L["idoff"][i] + L["plen"][i]:L["idoff"][i + 1]], dtype=np.int64)); hit = top == ids[:, None]; ok = hit.any(-1); want = (base[:, :-1] + size * d)[hit]
            got = torch.tensor([list(p.values())[0].logprob if len(p) == 1 else p[int(t)].logprob for p, t in zip(o.prompt_logprobs[L["plen"][i]:], ids)])[ok]; gaps[size].append((got - want).abs().mean().item())
            if size:
                moved.append(d[hit].abs().mean().item())
    off, on, eff = np.mean(gaps[0.0]), np.mean(gaps[1.0]), np.mean(moved); print(f"CHECK mean |log-prob gap| {off:.4f} without the rule, {on:.4f} with it; the rule itself moves them by {eff:.4f}", flush=True)
    if not (off < 0.06 and on < 0.08 and on < 0.4 * eff):
        raise SystemExit("the engine and the training code disagree about the rule")


# ---------------------------------------------------------------- the run
def run(a: argparse.Namespace) -> None:
    from vllm import SamplingParams

    from analyze_v2 import grade
    from step1_teacher_eval_audit import CHATML_STOP_IDS

    out, t0 = Path(a.out), time.time(); out.mkdir(parents=True, exist_ok=True); P = json.loads(Path(a.problems).read_text()); pick, judge = P[:PICK], P[PICK:]
    llm = engine(a.rule, a.proj, gpu_memory_utilization=a.memory, max_num_seqs=256, seed=0); check(llm, a)
    loras = {n: torch.load(f, map_location="cpu", weights_only=False)["lora"] for n, f in (x.split("=", 1) for x in a.lora)}; arms = ["base", "rule", *loras]

    def ask(arm: str, size: float, temp: float, ps: list[dict], n: int, seed: int, tag: str) -> float:
        f = out / f"{tag}__{arm}__x{size:g}__T{temp:g}.json.gz"
        if not f.exists():
            use(llm, size if arm == "rule" else 0.0, loras.get(arm), size); n = n if temp else 1
            got = llm.generate([p["prompt"] for p in ps], SamplingParams(n=n, temperature=temp, top_p=0.95, max_tokens=CAP, stop_token_ids=CHATML_STOP_IDS, seed=seed))
            rows = [{"id": p["id"], "gold": p["gold"], "samples": [{"text": o.text, "n_tokens": len(o.token_ids), "finish": o.finish_reason} for o in g.outputs]} for p, g in zip(ps, got)]
            for r in rows:
                for s in r["samples"]:
                    s["right"] = grade(s["text"], r["gold"], "simplerl")
            tmp = f.with_suffix(".tmp"); tmp.write_bytes(gzip.compress(json.dumps(rows).encode())); os.replace(tmp, f)
        rows = json.loads(gzip.decompress(f.read_bytes())); s = [x for r in rows for x in r["samples"]]; acc = 100 * float(np.mean([np.mean([x["right"] for x in r["samples"]]) for r in rows]))
        print(f"{time.time() - t0:.0f}s", tag, arm, f"size {size:g} T {temp:g}: {acc:.1f}% right, {np.mean([x['n_tokens'] for x in s]):.0f} tokens, cut off {100 * np.mean([x['finish'] == 'length' for x in s]):.1f}%", flush=True); return acc

    chosen = {}
    for arm in arms:
        chosen[arm] = max((ask(arm, s, t, pick, N_PICK, 1, "pick"), -s, -t) for s in (SIZES if arm != "base" else (1.0,)) for t in TEMPS)
        (out / "chosen.json").write_text(json.dumps({k: {"pick": v[0], "size": -v[1], "temp": -v[2]} for k, v in chosen.items()}))
    for arm in arms:
        ask(arm, -chosen[arm][1], -chosen[arm][2], judge, N_JUDGE, 2, "judge")
    verdict(argparse.Namespace(out=a.out)); print("HOMEEND", flush=True)


def verdict(a: argparse.Namespace) -> None:
    """Right answers on the judged problems; differences to base with 95% intervals by drawing problems."""
    out = Path(a.out); ch = json.loads((out / "chosen.json").read_text()); acc, ids = {}, None
    for arm, c in ch.items():
        rows = json.loads(gzip.decompress((out / f"judge__{arm}__x{c['size']:g}__T{c['temp']:g}.json.gz").read_bytes())); now = [r["id"] for r in rows]; ids = ids or now; assert now == ids
        acc[arm] = np.array([np.mean([s["right"] for s in r["samples"]]) for r in rows]) * 100
    draw = np.random.default_rng(0).integers(len(ids), size=(5000, len(ids))); q = lambda x: np.quantile(x[draw].mean(1), (0.025, 0.975)).round(2).tolist()  # noqa: E731
    res = {"problems": len(ids), "arms": {k: ch[k] | {"right": round(float(v.mean()), 2), "ci": q(v)} for k, v in acc.items()}, "minus_base": {k: {"points": round(float((v - acc["base"]).mean()), 2), "ci": q(v - acc["base"])} for k, v in acc.items() if k != "base"}}
    (out / "verdict.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(required=True)
    p = sub.add_parser("problems"); p.set_defaults(run=problems); p.add_argument("out")
    p = sub.add_parser("run"); p.set_defaults(run=run); p.add_argument("problems"); p.add_argument("out"); p.add_argument("--rule", required=True); p.add_argument("--proj", required=True)
    p.add_argument("--lora", nargs="*", default=[]); p.add_argument("--data", required=True); p.add_argument("--states", required=True); p.add_argument("--memory", type=float, default=0.85)
    p = sub.add_parser("verdict"); p.set_defaults(run=verdict); p.add_argument("out")
    x = ap.parse_args(); x.run(x)
