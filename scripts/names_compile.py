"""Does the host's own small inner adapter filter the noise out of the rule's pushes? Choice problems only (PREREGISTERED_NAMES.md, "Idea check").

  python scripts/gadget.py prepare Qwen/Qwen3-1.7B-Base=DATA                    # the plain host's log-probs (base_lp.npy)
  python scripts/names_compile.py make DATA READER_SELF READER_BIG OUT_OF_STEP1 ROOT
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


def share(base: torch.Tensor, d: torch.Tensor, push: torch.Tensor) -> float:
    """Closed share as gadget.py counts it: 32 words and one bucket for all others."""
    full = lambda x: torch.cat([base[:, :-1] + x, base[:, -1:]], -1).log_softmax(-1)  # noqa: E731
    q, kl = full(d), lambda x: (full(d).exp() * (full(d) - full(x))).sum(-1).double().sum(); assert q.isfinite().all()  # noqa: E731
    return 100 * (1 - kl(push) / kl(torch.zeros_like(push))).item()


def pushes(D: n1.Data, arm: str, step1: Path, i: torch.Tensor) -> torch.Tensor:
    """Fits on D.rows['fit'] and returns the pushes at the places i."""
    if arm == "table":
        B = int(max(D.top.max(), D.l1.max(), D.l2.max())) + 1; levels = [n1.Level(D, c, B) for c in (torch.zeros_like(D.l1), D.l1, D.l2 * B + D.l1)]
        D.rows["test"] = i  # fitted_tables gives the pushes for the choice places only as a score; the places wanted here take the slot of the test places
        best = max((n1.fitted_tables(D, t, levels)[2] for t in n1.TEMPS), key=lambda r: r["choice"]); print("table", {k: v for k, v in best.items() if k != "test"}, flush=True); return best["test"]
    info = torch.load(step1 / f"{'self' if arm == 'self' else 'rule'}_0.pt", weights_only=False)["info"]; m, now = n1.train(D, 0, *(info[k] for k in ("k", "r", "lr", "drop"))); print(arm, json.dumps(now), flush=True)
    m.eval()
    with torch.no_grad():
        return torch.cat([m(D.x[j], D.h[j], D.ci[j]) for j in i.split(32768)])


def make(data: str, r_self: str, r_big: str, step1: str, root: str) -> None:
    f, out = Path(data), Path(root); L = {k: np.load(f / f"{k}.npy") for k in ("ids", "idoff", "off", "shift", "base_lp", *PER_ANSWER, *PER_PLACE)}; res, epochs = {}, n1.EPOCHS
    for arm, reader in (("true", None), ("table", None), ("self", r_self), ("big", r_big)):
        D = n1.Data(data, reader); whole = D.rows["fit"]; A = nc.subset(D, 1 / 2, 0); B = whole[~torch.isin(whole, A)]; C = D.rows["choice"]; both = torch.cat([C, B])
        pa, pb, pc = (set(L["prompt"][D.ans[x].unique().cpu().numpy()].tolist()) for x in (A, B, C)); assert not (pa & pb or pa & pc or pb & pc) and min(pa | pb) >= 192 and min(pc) >= 128 and max(pc) < 192
        shift = L["shift"].copy(); base = torch.from_numpy(L["base_lp"][both.cpu().numpy()]).to(n1.DEV)
        if arm != "true":
            D.rows["fit"], n1.EPOCHS = A, 2 * epochs; push = keep_mass(pushes(D, arm, Path(step1), both), base[:, :-1]).clamp(-3, 3); n1.EPOCHS = epochs
            res[arm] = {"raw_choice": round(share(base[:len(C)], D.d[C], push[:len(C)]), 2), "raw_B": round(share(base[len(C):], D.d[B], push[len(C):]), 2)}
            shift[B.cpu().numpy()] = (push[len(C):] * 256).round().short().cpu().numpy()
        # an own folder with the answers to B and to the choice problems
        want = [i for i in range(len(L["prompt"])) if L["prompt"][i] in pb | pc]; g = out / arm; g.mkdir(parents=True, exist_ok=True); L["shift_now"] = shift
        place = np.concatenate([np.arange(L["off"][i], L["off"][i + 1]) for i in want]); tok = np.concatenate([np.arange(L["idoff"][i], L["idoff"][i + 1]) for i in want])
        for k in PER_ANSWER:
            np.save(g / f"{k}.npy", L[k][want])
        for k, n in (*((k, k) for k in PER_PLACE), ("shift_now", "shift"), ("base_lp", "base_lp")):
            np.save(g / f"{n}.npy", L[k][place])
        np.save(g / "ids.npy", L["ids"][tok]); np.save(g / "off.npy", np.cumsum([0] + [L["off"][i + 1] - L["off"][i] for i in want])); np.save(g / "idoff.npy", np.cumsum([0] + [L["idoff"][i + 1] - L["idoff"][i] for i in want]))
        print("MADE", arm, len(want), "answers,", len(pb), "problems in B,", json.dumps(res.get(arm)), flush=True)
        (out / "raw.json").write_text(json.dumps(res)); del D; torch.cuda.empty_cache()


def show(root: str) -> None:
    raw = json.loads((Path(root) / "raw.json").read_text())
    for f in sorted(Path(root).glob("lora_*.json")):
        r = json.loads(f.read_text()); arm = f.stem.split("_")[1]
        print("COMPILED", f.stem, "closes on the choice problems", list(r["choice"].values())[0], "| the rule itself", raw.get(arm, {}).get("raw_choice"), "| follows its own targets", list(r["seen"].values())[0], flush=True)


if __name__ == "__main__":
    {"make": make, "show": show}[sys.argv[1]](*sys.argv[2:])
