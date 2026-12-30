"""Step 1 of PREREGISTERED_NAMES.md: how much of RL's change can a small rule say when a big model reads the answers?

  python scripts/names_step1.py read REPO DATA OUT             # GPU: REPO reads the cached answers; whitened states at three depths
  python scripts/names_step1.py fit DATA READER OUT            # the rule with that reader: settings on the choice problems, three seeds on the test problems
  python scripts/names_step1.py tables DATA OUT                # temperature, one push per word, the table by the last two words
  python scripts/names_step1.py verdict OUT                    # shares, paired intervals and the pass rule

DATA is a slim shift cache (scripts/slim_shift.py). The place that predicts answer token j is p_len - 1 + j. The rivals' network is
scripts/universal_probe.py with PER_OUT=OUT/net_SEED.npz. Every arm writes OUT/ARM_SEED.npz: KL left per test answer.
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DEPTHS, KEEP, WORDS, CHECK, BATCH, EPOCHS = (0.45, 0.75, 0.95), 512, 16000, 50, 4096, 15
SPLITS = {"test": (0, 128), "choice": (128, 192), "fit": (192, 1024)}
GRID = {"k": (128, 512), "r": (64, 128), "lr": (3e-4, 1e-3, 3e-3), "drop": (0.2, 0.5, 0.8)}
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- reading
def passes(lengths: np.ndarray, rows, tokens: int) -> list[list[int]]:
    """Answers of similar length together, at most `tokens` with padding."""
    out, cur = [], []
    for i in sorted(rows, key=lambda i: -lengths[i]):
        if cur and lengths[cur[0]] * (len(cur) + 1) > tokens:
            out.append(cur); cur = []
        cur.append(i)
    return out + [cur] if cur else out


@torch.no_grad()
def read(a: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM

    f, out, t = Path(a.data), Path(a.out), time.time(); out.mkdir(parents=True, exist_ok=True)
    ids, idoff, off, plen, prompt = (np.load(f / f"{k}.npy") for k in ("ids", "idoff", "off", "plen", "prompt"))
    lm = AutoModelForCausalLM.from_pretrained(a.repo, dtype=torch.bfloat16 if DEV == "cuda" else torch.float32, attn_implementation="sdpa", device_map={"": DEV}).eval()  # straight to the card: the 7B may not fit in normal RAM
    body, got = lm.base_model, {}
    ks = [round(len(body.layers) * x) for x in DEPTHS]  # the state after k blocks
    for q, k in enumerate(ks):
        body.layers[k - 1].register_forward_hook(lambda m, i, o, q=q: got.__setitem__(q, o[0] if isinstance(o, tuple) else o))
    size = np.diff(idoff)

    def states(rows):
        for p in passes(size, rows, a.pass_tokens):
            x = torch.zeros(len(p), size[p[0]], dtype=torch.long)
            for r, i in enumerate(p):
                x[r, :size[i]] = torch.from_numpy(ids[idoff[i]:idoff[i + 1]].astype(np.int64))
            body(input_ids=x.to(DEV), use_cache=False)  # right padding cannot reach earlier places of a causal model
            for r, i in enumerate(p):
                s = slice(plen[i] - 1, plen[i] - 1 + off[i + 1] - off[i])
                yield i, [got[q][r, s].float() for q in range(len(ks))]

    if a.proj:  # the axes of an earlier reading: a rule trained on them goes on working
        z = torch.load(a.proj, map_location=DEV, weights_only=False); assert z["repo"] == a.repo and z["depths"] == ks; mu, P, n = z["mu"], z["P"], 0
    else:
        mu, P, n = axes(a, states, ks, prompt, lm.config.hidden_size)
    x = np.lib.format.open_memmap(out / "x.npy", "w+", np.float16, (int(off[-1]), len(ks), P[0].shape[1]))
    for i, h in states(range(len(plen))):
        x[off[i]:off[i + 1]] = torch.stack([(v - m) @ p for v, m, p in zip(h, mu, P)], 1).clamp(-6e4, 6e4).half().cpu().numpy()
    x.flush(); torch.save({"repo": a.repo, "depths": ks, "mu": [v.cpu() for v in mu], "P": [v.cpu() for v in P]}, out / "proj.pt")
    bad = int((~np.isfinite(x)).any((1, 2)).sum()); print(f"READ {a.repo}: {len(plen)} answers, {off[-1]} places, not finite {bad}, whitened on {n} places, {time.time() - t:.0f}s", flush=True); assert not bad


def axes(a: argparse.Namespace, states, ks: list[int], prompt: np.ndarray, d: int) -> tuple[list, list, int]:
    """Centre and whitened main directions of the states at each depth, from every third answer to the fit problems."""
    lo, hi = SPLITS["fit"]; fit = [i for i in range(len(prompt)) if lo <= prompt[i] < hi][::a.cov_every]; n = 0
    m0, su, co = None, [torch.zeros(d, dtype=torch.float64, device=DEV) for _ in ks], [torch.zeros(d, d, dtype=torch.float64, device=DEV) for _ in ks]
    for _, h in states(fit):
        m0 = m0 or [x.mean(0) for x in h]  # a first guess of the centre keeps the sums small
        n += len(h[0])
        for q, x in enumerate(h):
            y = x - m0[q]; su[q] += y.sum(0); co[q] += y.T @ y
    P, mu = [], []
    for q in range(len(ks)):
        c = su[q] / n; w, U = torch.linalg.eigh(co[q] / n - torch.outer(c, c)); w, U = w.flip(0)[:KEEP], U.flip(1)[:, :KEEP]
        mu.append((m0[q] + c).float()); P.append((U / w.clamp_min(1e-8 * w[0]).sqrt()).float())
        print(f"depth {ks[q]}: first {P[-1].shape[1]} directions hold {100 * w.sum() / (co[q] / n - torch.outer(c, c)).trace():.1f}%, largest {100 * w[0] / w.sum():.1f}%", flush=True)
    return mu, P, n


# ---------------------------------------------------------------- data
class Data:
    def __init__(self, folder: str, reader: str | None = None):
        f = Path(folder); L = {k: np.load(f / f"{k}.npy") for k in ("ids", "idoff", "off", "plen", "prompt", "top", "host", "shift")}; off = L["off"]
        self.prompt, self.n = L["prompt"], int(off[-1])
        at = np.concatenate([L["idoff"][i] + L["plen"][i] - 1 + np.arange(off[i + 1] - off[i]) for i in range(len(off) - 1)])  # where each place sits in ids
        self.l1, self.l2 = (torch.from_numpy(L["ids"][at - k].astype(np.int64)).to(DEV) for k in (0, 1))
        self.ans = torch.from_numpy(np.repeat(np.arange(len(off) - 1), np.diff(off))).to(DEV)
        self.top = torch.from_numpy(L["top"].astype(np.int64)).to(DEV)
        self.h = torch.from_numpy(L["host"].astype(np.float32)).to(DEV).log_softmax(-1)
        self.d = torch.from_numpy(L["shift"].astype(np.float32) / 256).to(DEV)
        self.q = (self.h + self.d).log_softmax(-1); self.kl0 = (self.q.exp() * (self.q - self.h)).sum(-1)
        pr = torch.from_numpy(self.prompt.astype(np.int64)).to(DEV)[self.ans]
        self.rows = {k: ((pr >= lo) & (pr < hi)).nonzero()[:, 0] for k, (lo, hi) in SPLITS.items()}
        fit = self.rows["fit"]; V = int(self.top.max()) + 1
        mass = torch.zeros(V, device=DEV).index_add_(0, self.top[fit].flatten(), self.h[fit].exp().flatten())
        words = mass.topk(min(WORDS, int((mass > 0).sum()))).indices.sort().values; self.words = words
        small = torch.full((V,), len(words), device=DEV); small[words] = torch.arange(len(words), device=DEV); self.ci = small[self.top]  # the last row stays empty
        self.x = None if reader is None else torch.from_numpy(np.load(Path(reader) / "x.npy")).to(DEV)

    def kl(self, push: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        return (self.q[i].exp() * (self.q[i] - (self.h[i] + push).log_softmax(-1))).sum(-1)

    def closed(self, kl: torch.Tensor, split: str) -> float:
        return 100 * (1 - kl.double().sum() / self.kl0[self.rows[split]].double().sum()).item()

    def save(self, path: Path, kl: torch.Tensor, **extra) -> None:
        """KL left and KL before, per test answer."""
        i = self.rows["test"]; a = self.ans[i]; n = len(self.prompt); s = lambda v: torch.zeros(n, dtype=torch.float64, device=DEV).index_add_(0, a, v.double()).cpu().numpy()  # noqa: E731
        keep = np.flatnonzero((self.prompt >= SPLITS["test"][0]) & (self.prompt < SPLITS["test"][1]))
        np.savez(path, left=s(kl)[keep], before=s(self.kl0[i])[keep], answers=keep, problems=self.prompt[keep], info=json.dumps(extra))


# ---------------------------------------------------------------- the rule
class Rule(torch.nn.Module):
    """push(w) = t log p(w) + b_w + c_w . z,  z = U x   (deep: z = U gelu(W x), a ceiling)."""

    def __init__(self, words: int, k: int, r: int, drop: float, g: torch.Generator, deep: bool = False):
        super().__init__()
        p, self.k, self.deep, inp = torch.nn.Parameter, k, deep, 3 * k
        if deep:
            self.W = p(torch.randn(inp, 512, generator=g) / inp ** 0.5); inp = 512
        self.U = p(torch.randn(inp, r, generator=g) / inp ** 0.5)
        self.C, self.b, self.t, self.drop = p(torch.randn(words + 1, r, generator=g) * 0.01), p(torch.zeros(words + 1)), p(torch.zeros(())), drop

    def code(self, x: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x[:, :, :self.k].flatten(1).float(), self.drop, self.training)
        return (F.gelu(x @ self.W) if self.deep else x) @ self.U

    def forward(self, x, h, ci):
        return self.t * h + (self.b[ci] + torch.einsum("nkr,nr->nk", self.C[ci], self.code(x))) * (ci < len(self.b) - 1)


@torch.no_grad()
def scored(m: Rule, D: Data, split: str) -> torch.Tensor:
    m.eval(); out = torch.cat([D.kl(m(D.x[i], D.h[i], D.ci[i]), i) for i in D.rows[split].split(32768)]); m.train(); return out


def train(D: Data, seed: int, k: int, r: int, lr: float, drop: float, deep: bool = False) -> tuple[Rule, dict]:
    g = torch.Generator().manual_seed(seed); torch.manual_seed(seed); m = Rule(len(D.words), k, r, drop, g, deep).to(DEV); fit = D.rows["fit"]
    slow = [m.b, m.t]; opt = torch.optim.AdamW([{"params": slow, "lr": 3e-3}, {"params": [p for p in m.parameters() if all(p is not q for q in slow)], "lr": lr}], weight_decay=1e-2, betas=(0.9, 0.99))
    steps = EPOCHS * -(-len(fit) // BATCH); warm = min(100, steps // 5) + 1; sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, 1 - s / steps)); best, st = (-1e9, 0, None), 0
    for _ in range(EPOCHS):
        for j in torch.randperm(len(fit), generator=g).to(DEV).split(BATCH):
            i = fit[j]; loss = D.kl(m(D.x[i], D.h[i], D.ci[i]), i).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); st += 1
            if st % CHECK == 0 or st == steps:
                s = D.closed(scored(m, D, "choice"), "choice")
                if s > best[0]:
                    best = s, st, {n: p.detach().clone() for n, p in m.state_dict().items()}
    m.load_state_dict(best[2]); return m, {"choice": round(best[0], 2), "step": best[1], "of": steps, "seed": seed, "k": k, "r": r, "lr": lr, "drop": drop, "deep": deep}


def fit(a: argparse.Namespace) -> None:
    t, out = time.time(), Path(a.out); out.mkdir(parents=True, exist_ok=True); D = Data(a.data, a.reader)
    print({k: len(v) for k, v in D.rows.items()}, "words", len(D.words), "plain KL", round(D.kl0[D.rows["test"]].mean().item(), 4), flush=True)

    def choose(deep: bool) -> dict:
        runs = []
        for v in itertools.product(*GRID.values()):
            s = dict(zip(GRID, v)); _, info = train(D, 0, **s, deep=deep); runs.append((info["choice"], -len(runs), s)); print(f"{time.time() - t:.0f}s", json.dumps(info), flush=True)
        return max(runs, key=lambda r: r[:2])[2]

    def final(name: str, s: dict, seeds, deep=False) -> None:
        for seed in seeds:
            m, info = train(D, seed, **s, deep=deep); kl = scored(m, D, "test"); D.save(out / f"{name}_{seed}.npz", kl, **info)
            torch.save({"state": m.state_dict(), "words": D.words.cpu(), "info": info}, out / f"{name}_{seed}.pt"); print(f"FINAL {name}", json.dumps(info), "test", round(D.closed(kl, "test"), 2), flush=True)

    best = choose(False); final(a.name, best, range(3))
    if a.extras:
        final(f"{a.name}deep", choose(True), range(3), deep=True)
        g = torch.Generator().manual_seed(0)
        for i in D.rows.values():  # every place gets the state of another place of the same split
            D.x[i] = D.x[i[torch.randperm(len(i), generator=g).to(DEV)]]
        final(f"{a.name}shuffled", best, range(1))


# ---------------------------------------------------------------- tables
LAMS, ROUNDS, TEMPS = (1, 3, 10, 30, 100, 300), (100, 40, 20), (0, 0.05, 0.1, 0.15, 0.2, 0.3)


class Level:
    """One number per (context, candidate). A step moves each number until its words get, summed over the fit places, the probability the target gives them."""

    def __init__(self, D: Data, ctx: torch.Tensor, B: int):
        self.D, self.ctx, self.B = D, ctx, B; f = D.rows["fit"]
        self.key, self.j = (ctx[f][:, None] * B + D.top[f]).flatten().unique(return_inverse=True); self.want = self.sum(D.q[f].exp())

    def sum(self, v: torch.Tensor) -> torch.Tensor:
        return torch.zeros(len(self.key), dtype=torch.float64, device=DEV).index_add_(0, self.j, v.flatten().double())

    def at(self, i: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        kk = self.ctx[i][:, None] * self.B + self.D.top[i]; p = torch.searchsorted(self.key, kk).clamp_max(len(self.key) - 1); return p, self.key[p] == kk

    def step(self, g: torch.Tensor, push: torch.Tensor, lam: float) -> torch.Tensor:
        f = self.D.rows["fit"]; now = self.sum((self.D.h[f] + push + g[self.j].view_as(push).float()).softmax(-1)); return g + ((self.want + lam) / (now + lam)).log()


def fitted_tables(D: Data, t: float, levels: list[Level]) -> list[dict]:
    """Push = t log p + one number per word + one per (last word, word) + one per (last two words, word), each level fitted on the KL after the one before."""
    split = ("fit", "choice", "test"); push, out = {k: t * D.h[D.rows[k]] for k in split}, []; look = [{k: v.at(D.rows[k]) for k in ("choice", "test")} for v in levels]
    for v, places, n in zip(levels, look, ROUNDS):
        p, ok = places["choice"]; best = (D.closed(D.kl(push["choice"], D.rows["choice"]), "choice"), 0, 0, None)
        for lam in LAMS:
            g = torch.zeros(len(v.key), dtype=torch.float64, device=DEV)
            for r in range(1, n + 1):
                g = v.step(g, push["fit"], lam); s = D.closed(D.kl(push["choice"] + (g[p] * ok).float(), D.rows["choice"]), "choice")
                if s > best[0]:
                    best = s, lam, r, g
        if best[3] is not None:
            g = best[3]; push["fit"] = push["fit"] + g[v.j].view_as(push["fit"]).float()
            for k, (p, ok) in places.items():
                push[k] = push[k] + (g[p] * ok).float()
        out.append({"choice": best[0], "lam": best[1], "rounds": best[2], "t": t, "test": push["test"]})
    return out


def tables(a: argparse.Namespace) -> None:
    D, out = Data(a.data), Path(a.out); out.mkdir(parents=True, exist_ok=True); i, e = D.rows["choice"], D.rows["test"]; B = int(max(D.top.max(), D.l1.max(), D.l2.max())) + 1
    s, t = max((D.closed(D.kl(t * D.h[i], i), "choice"), t) for t in (-0.2, -0.1, -0.05, 0, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0)); res = {"temperature": {"choice": s, "t": t, "test": t * D.h[e]}}
    levels = [Level(D, c, B) for c in (torch.zeros_like(D.l1), D.l1, D.l2 * B + D.l1)]
    for t in TEMPS:
        for name, r in zip(("word", "table1", "table2"), fitted_tables(D, t, levels)):
            if name not in res or r["choice"] > res[name]["choice"]:
                res[name] = r
    for name, r in res.items():
        kl = D.kl(r.pop("test"), e); D.save(out / f"{name}_0.npz", kl, **r); print("TABLE", name, json.dumps(r), "test", round(D.closed(kl, "test"), 2), flush=True)


# ---------------------------------------------------------------- verdict
def verdict(a: argparse.Namespace) -> dict:
    out = Path(a.out); arms, ref = {}, None
    for f in sorted(out.glob("*_[0-9].npz")):
        z = np.load(f); arms.setdefault(f.stem[:-2], []).append(z["left"]); ref = ref or (z["before"], z["problems"], z["answers"])
        assert (z["answers"] == ref[2]).all() and np.allclose(z["before"], ref[0], rtol=2e-3, atol=1e-2), f"{f} was scored on something else"
    _, at = np.unique(ref[1], return_inverse=True); by = lambda v: np.bincount(at, v)  # noqa: E731
    pick = np.random.default_rng(0).integers(at.max() + 1, size=(5000, at.max() + 1)); b = by(ref[0]); left = {k: by(np.mean(v, 0)) for k, v in arms.items()}
    share = lambda v: 100 * (1 - v.sum() / b.sum()); draws = {k: 100 * (1 - v[pick].sum(1) / b[pick].sum(1)) for k, v in left.items()}; ci = lambda x: [round(float(q), 2) for q in np.quantile(x, (0.025, 0.975))]  # noqa: E731
    r = {k: {"closed": round(float(share(v)), 2), "ci": ci(draws[k]), "seeds": [round(float(share(by(s))), 2) for s in arms[k]]} for k, v in left.items()}
    res = {"answers": len(ref[2]), "problems": int(at.max() + 1), "arms": r}
    if all(k in left and len(arms[k]) == n for k, n in (("rule", 3), ("net", 3), ("table2", 1))):
        gap = {k: {"points": round(float(share(left["rule"]) - share(left[k])), 2), "ci": ci(draws["rule"] - draws[k])} for k in left if k != "rule"}; low = lambda k: np.quantile(draws["rule"] - draws[k], 0.025)  # noqa: E731
        c = {"twice the table": bool(share(left["rule"]) >= 2 * share(left["table2"])), "above the table": bool(low("table2") > 0), "2 points above the network": bool(share(left["rule"]) - share(left["net"]) >= 2 and low("net") > 0)}
        res |= {"rule_minus": gap, "checks": c, "PASS": all(c.values())}
    (out / "verdict.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1)); return res


def main() -> None:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(required=True)
    p = sub.add_parser("read"); p.set_defaults(run=read); p.add_argument("repo"); p.add_argument("data"); p.add_argument("out"); p.add_argument("--pass-tokens", type=int, default=16000); p.add_argument("--cov-every", type=int, default=3); p.add_argument("--proj")
    p = sub.add_parser("fit"); p.set_defaults(run=fit); p.add_argument("data"); p.add_argument("reader"); p.add_argument("out"); p.add_argument("--name", default="rule"); p.add_argument("--extras", action="store_true")
    p = sub.add_parser("tables"); p.set_defaults(run=tables); p.add_argument("data"); p.add_argument("out")
    p = sub.add_parser("verdict"); p.set_defaults(run=verdict); p.add_argument("out")
    a = ap.parse_args(); a.run(a)


if __name__ == "__main__":
    main()
