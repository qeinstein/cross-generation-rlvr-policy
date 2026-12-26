"""Does the host's own small inner adapter filter the noise out of the rule's pushes? Choice problems only (PREREGISTERED_NAMES.md, "Idea check").

  python scripts/gadget.py prepare Qwen/Qwen3-1.7B-Base=DATA                    # the plain host's log-probs (base_lp.npy)
  python scripts/names_compile.py make DATA READER_SELF READER_BIG OUT_OF_STEP1 ROOT      # READER_BIG "-": without the 7B
  python scripts/gadget.py fit --arm lora --hosts Qwen/Qwen3-1.7B-Base=ROOT/ARM --texts EMPTY.json --lr 5e-4 --out ROOT/lora_ARM    # for every arm
  python scripts/names_compile.py show ROOT

Half A of the fit problems teaches the rule. On half B, which the rule never saw, the rule's pushes replace the RL shift, and an adapter is trained
inside the host on those pushes alone. ROOT/ARM holds the answers to B and to the choice problems (128-191); the choice answers keep the true shift, so
`gadget.py fit` reports how much of the REAL change the adapter closes. The test problems are not even copied.
Arms: true (the real shift on B: the ceiling), self (rule read by the host itself), big (rule read by the 7B), table (the two-word table).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import names_curve as nc  # noqa: E402
import names_step1 as n1  # noqa: E402

PER_ANSWER, PER_PLACE = ("plen", "prompt"), ("top", "host", "ent")


def keep_mass(push: torch.Tensor, lp: torch.Tensor) -> torch.Tensor:
    """The rule is fitted on 32 words alone, so a push common to all 32 means nothing. Take it out: the 32 words keep the probability they had together."""
    return push - (push + lp.log_softmax(-1)).logsumexp(-1, keepdim=True)


def left(base: torch.Tensor, d: torch.Tensor, push: torch.Tensor) -> torch.Tensor:
    """KL left per place as gadget.py counts it: 32 words and one bucket for all others."""
    full = lambda x: torch.cat([base[:, :-1] + x, base[:, -1:]], -1).log_softmax(-1)  # noqa: E731
    q = full(d); return (q.exp() * (q - full(push))).sum(-1).double()


def share(base: torch.Tensor, d: torch.Tensor, push: torch.Tensor) -> float:
    return 100 * (1 - left(base, d, push).sum() / left(base, d, torch.zeros_like(push)).sum()).item()


def tuned(base: torch.Tensor, d: torch.Tensor, raw: torch.Tensor) -> tuple[float, float, float]:
    """The rule at its best size and extra temperature on the choice problems: what a plain knob could add."""
    return max((share(base, d, keep_mass(s * raw + t * base[:, :-1], base[:, :-1]).clamp(-3, 3)), s, t) for s in (0.7, 0.85, 1.0, 1.2, 1.4, 1.7) for t in (-0.1, 0.0, 0.1, 0.2, 0.3))


def echo(D: n1.Data, B: torch.Tensor, C: torch.Tensor, push: torch.Tensor, info: dict) -> torch.Tensor:
    """Control: the same kind of rule fitted again on its own pushes on half B, last step, no inner adapter. Returns its pushes on the choice places."""
    D.d = D.d.clone(); D.d[B] = push; D.q = (D.h + D.d).log_softmax(-1); D.kl0 = (D.q.exp() * (D.q - D.h)).sum(-1); D.rows["fit"] = B; keep = n1.CHECK; n1.CHECK = 10 ** 9
    try:
        m, now = n1.train(D, 0, *(info[k] for k in ("k", "r", "lr", "drop")))  # with CHECK out of reach only the last step is looked at
    finally:
        n1.CHECK = keep
    assert now["step"] == now["of"]; m.eval()
    with torch.no_grad():
        return torch.cat([m(D.x[j], D.h[j], D.ci[j]) for j in C.split(32768)])


def chosen(arm: str, step1: Path) -> dict:
    """The settings step 1 chose for this reader."""
    return torch.load(step1 / f"{'self' if arm == 'self' else 'rule'}_0.pt", weights_only=False)["info"]


def pushes(D: n1.Data, arm: str, step1: Path, i: torch.Tensor) -> torch.Tensor:
    """Fits on D.rows['fit'] and returns the pushes at the places i."""
    if arm == "table":
        B = int(max(D.top.max(), D.l1.max(), D.l2.max())) + 1; levels = [n1.Level(D, c, B) for c in (torch.zeros_like(D.l1), D.l1, D.l2 * B + D.l1)]
        D.rows["test"] = i  # fitted_tables gives the pushes for the choice places only as a score; the places wanted here take the slot of the test places
        best = max((n1.fitted_tables(D, t, levels)[2] for t in n1.TEMPS), key=lambda r: r["choice"]); print("table", {k: v for k, v in best.items() if k != "test"}, flush=True); return best["test"]
    info = chosen(arm, step1); m, now = n1.train(D, 0, *(info[k] for k in ("k", "r", "lr", "drop"))); print(arm, json.dumps(now), flush=True)
    m.eval()
    with torch.no_grad():
        return torch.cat([m(D.x[j], D.h[j], D.ci[j]) for j in i.split(32768)])


def make(data: str, r_self: str, r_big: str, step1: str, root: str) -> None:
    f, out = Path(data), Path(root); L = {k: np.load(f / f"{k}.npy") for k in ("ids", "idoff", "off", "shift", "base_lp", *PER_ANSWER, *PER_PLACE)}; res, epochs = {}, n1.EPOCHS
    for arm, reader in (("true", None), ("table", None), ("self", r_self), ("big", r_big)):
        if reader == "-":
            continue
        D = n1.Data(data, reader); whole = D.rows["fit"]; A = nc.subset(D, 1 / 2, 0); B = whole[~torch.isin(whole, A)]; C = D.rows["choice"]; both = torch.cat([C, B])
        pa, pb, pc = (set(L["prompt"][D.ans[x].unique().cpu().numpy()].tolist()) for x in (A, B, C)); assert not (pa & pb or pa & pc or pb & pc) and min(pa | pb) >= 192 and min(pc) >= 128 and max(pc) < 192
        shift = L["shift"].copy(); base = torch.from_numpy(L["base_lp"][both.cpu().numpy()]).to(n1.DEV)
        if arm != "true":
            D.rows["fit"], n1.EPOCHS = A, 2 * epochs; raw = pushes(D, arm, Path(step1), both); push = keep_mass(raw, base[:, :-1]).clamp(-3, 3); n = len(C)
            res[arm] = {"raw_choice": round(share(base[:len(C)], D.d[C], push[:len(C)]), 2), "raw_B": round(share(base[len(C):], D.d[B], push[len(C):]), 2)}
            res[arm] |= dict(zip(("best_choice", "size", "temperature"), tuned(base[:n], D.d[C], raw[:n])))
            who = D.ans[C]; per = lambda v: torch.zeros(len(L["prompt"]), dtype=torch.float64, device=n1.DEV).index_add_(0, who, v)[who.unique()].tolist()  # noqa: E731
            best = keep_mass(res[arm]["size"] * raw[:n] + res[arm]["temperature"] * base[:n, :-1], base[:n, :-1]).clamp(-3, 3)
            res[arm] |= {"problems": L["prompt"][who.unique().cpu().numpy()].tolist(), "left": per(left(base[:n], D.d[C], push[:n])), "left_best": per(left(base[:n], D.d[C], best)), "before": per(left(base[:n], D.d[C], push[:n] * 0))}
            shift[B.cpu().numpy()] = (push[len(C):] * 256).round().short().cpu().numpy()
        if arm == "self":
            truth = D.d[C].clone(); res[arm]["echo_choice"] = round(share(base[:n], truth, keep_mass(echo(D, B, C, push[n:], chosen(arm, Path(step1))), base[:n, :-1]).clamp(-3, 3)), 2)
        n1.EPOCHS = epochs
        # an own folder with the answers to B and to the choice problems
        want = [i for i in range(len(L["prompt"])) if L["prompt"][i] in pb | pc]; g = out / arm; g.mkdir(parents=True, exist_ok=True); L["shift_now"] = shift
        place = np.concatenate([np.arange(L["off"][i], L["off"][i + 1]) for i in want]); tok = np.concatenate([np.arange(L["idoff"][i], L["idoff"][i + 1]) for i in want])
        for k in PER_ANSWER:
            np.save(g / f"{k}.npy", L[k][want])
        for k, n in (*((k, k) for k in PER_PLACE), ("shift_now", "shift"), ("base_lp", "base_lp")):
            np.save(g / f"{n}.npy", L[k][place])
        np.save(g / "ids.npy", L["ids"][tok]); np.save(g / "off.npy", np.cumsum([0] + [L["off"][i + 1] - L["off"][i] for i in want])); np.save(g / "idoff.npy", np.cumsum([0] + [L["idoff"][i + 1] - L["idoff"][i] for i in want]))
        print("MADE", arm, len(want), "answers,", len(pb), "problems in B,", json.dumps({k: v for k, v in res.get(arm, {}).items() if not isinstance(v, list)}), flush=True)
        (out / "raw.json").write_text(json.dumps(res)); del D; torch.cuda.empty_cache()


def show(root: str) -> None:
    """Adapter minus the rule (at its best size and temperature), mean of the adapter's seeds, 95% interval by drawing problems."""
    raw, runs = json.loads((Path(root) / "raw.json").read_text()), {}
    for f in sorted(Path(root).glob("lora_*.json")):
        r = json.loads(f.read_text()); runs.setdefault(f.stem.split("_")[1], []).append(next(iter(r["rows"]["choice"].values()))); print(f.stem, "closes", *r["choice"].values(), "| follows its own targets", *r["seen"].values(), flush=True)
    names = sorted({q for rows in runs.values() for q, *_ in rows[0]}); at = {q: i for i, q in enumerate(names)}; pick = np.random.default_rng(0).integers(len(names), size=(5000, len(names)))
    by = lambda q, v: np.bincount([at[x] for x in q], v, len(names))  # noqa: E731
    kl = {a: np.mean([by([x[0] for x in rows], [x[1] for x in rows]) for rows in v], 0) for a, v in runs.items()}; b = np.mean([by([x[0] for x in v[0]], [x[2] for x in v[0]]) for v in runs.values()], 0)
    kl |= {f"rule {a}": by(r["problems"], r["left_best"]) for a, r in raw.items()}
    sh = lambda v, p=None: 100 * (1 - (v.sum() / b.sum() if p is None else v[p].sum(1) / b[p].sum(1)))  # noqa: E731
    for x, y in (*((a, f"rule {a}") for a in raw if a in runs), *(("self", y) for y in ("table",) if "self" in runs and "table" in runs)):
        print("MINUS", json.dumps({"adapter": x, "against": y, "closes": round(float(sh(kl[x])), 2), "the other": round(float(sh(kl[y])), 2), "points": round(float(sh(kl[x]) - sh(kl[y])), 2), "ci": np.quantile(sh(kl[x], pick) - sh(kl[y], pick), (0.025, 0.975)).round(2).tolist(), "seeds": len(runs[x])}), flush=True)
    print("ECHO", raw.get("self", {}).get("echo_choice"), flush=True)


if __name__ == "__main__":
    {"make": make, "show": show}[sys.argv[1]](*sys.argv[2:])
