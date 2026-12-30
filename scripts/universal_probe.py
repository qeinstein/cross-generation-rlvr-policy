"""Can a tiny, model-neutral module at the output learn RL's nudge? CPU probe on cached shifts, no language model needed.

  python scripts/universal_probe.py FOLDER KIND SEED EPOCHS [OTHER_FOLDER]
    FOLDER  slim copy of the cache (scripts/slim_shift.py); OTHER_FOLDER: the other teacher on the same answers, scored too, never trained on
    KIND    full: reads the text and the host's candidates and probabilities; nohost: the text and the bare list of candidates; nocontext: probabilities and candidates, no text;
            bias: one number per candidate string plus a temperature rule; temperature: the temperature rule alone;
            big: full with eleven times the parameters; half: full on half of the problems, same number of updates
    Settings from the environment: EMB_LR (rate of the string vectors), DROP (dropout), TUNE=1 (score the choice problems only, never the test)

It sees only what every language model has: the text so far and the host's 32 likeliest next tokens, both as byte strings, with their
log-probs. Target: softmax(host + RL shift clipped to +-3), as for the port. Score: share of KL(target || host) closed on answers to
problems it never saw. The per-model rank-1 adapter with the same 1,024 answers closes 37% on unseen answers.
"""
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

KIND = sys.argv[2] if len(sys.argv) > 2 else "full"
BUCKETS, D, H, LAYERS = (32768, 256, 576, 3) if KIND == "big" else (8192, 96, 192, 2)  # 1.45 M parameters, 2.9 MB at half precision
EMB_LR, DROP, TUNE = float(os.environ.get("EMB_LR", "1e-2")), float(os.environ.get("DROP", "0")), os.environ.get("TUNE") == "1"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class Block(nn.Module):
    """A causal attention layer with distances built in (ALiBi), so length needs no parameters."""

    def __init__(self, heads: int = 6):
        super().__init__()
        self.a, self.b, self.qkv, self.out, self.heads = nn.LayerNorm(H), nn.LayerNorm(H), nn.Linear(H, 3 * H), nn.Linear(H, H), heads
        self.ff = nn.Sequential(nn.Linear(H, 2 * H), nn.GELU(), nn.Linear(2 * H, H))

    def forward(self, x, bias):
        q, k, v = self.qkv(self.a(x)).view(*x.shape[:2], 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        x = x + self.out(nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).flatten(2))
        return x + self.ff(self.b(x))


def causal_bias(n: int, heads: int = 6) -> torch.Tensor:
    gap = torch.arange(n, device=DEV)[:, None] - torch.arange(n, device=DEV)
    slope = torch.tensor([1.0, 0.25, 0.06, 0.015, 0.002, 0.0][:heads], device=DEV)[:, None, None]  # from next-door neighbours to the whole text
    return torch.where(gap >= 0, -slope * gap, float("-inf"))


def grams(b: bytes) -> list[int]:
    s = b"\x02" + b + b"\x03"
    return sorted({zlib.crc32(b"w" + s) % BUCKETS} | {zlib.crc32(s[i:i + n]) % BUCKETS for n in (1, 2, 3) for i in range(len(s) - n + 1)})


class Answers:
    """The cached answers, read from disk one at a time (scripts/slim_shift.py writes the folder), so memory stays small."""

    def __init__(self, folder: Path, other_shift_only: "Answers | None" = None):
        if other_shift_only is not None:  # the same answers and host, another teacher
            self.__dict__.update(other_shift_only.__dict__)
            self.shift, self.kept = np.load(folder / "shift.npy", mmap_mode="r"), {}
            return
        self.top, self.host, self.ids = (np.load(folder / f"{k}.npy", mmap_mode="r") for k in ("top", "host", "ids"))
        self.shift = np.load(folder / "shift.npy", mmap_mode="r")  # RL teacher minus its base, clipped to +-3, in steps of 1/256
        self.ent, self.off, self.idoff, self.prompt, self.plen = (np.load(folder / f"{k}.npy") for k in ("ent", "off", "idoff", "prompt", "plen"))
        seen = np.zeros(int(max(self.top.max(), self.ids.max())) + 1, bool)
        seen[self.ids] = True
        for a in range(0, len(self.top), 50000):
            seen[self.top[a:a + 50000]] = True
        self.used = np.flatnonzero(seen)
        self.small = np.cumsum(seen) - 1
        names = json.loads((folder.parent / "student_token_bytes_hex.json").read_text())
        bags = [grams(bytes.fromhex(names[t]) if t < len(names) and names[t] else b"\x04stop") for t in self.used]
        self.bags = torch.tensor([g for b in bags for g in b], device=DEV), torch.tensor([0] + [len(b) for b in bags[:-1]], device=DEV).cumsum(0)
        self.kept = {}

    def rows(self, lo: int, hi: int) -> list[int]:
        return [i for i, p in enumerate(self.prompt) if lo <= p < hi]

    def __getitem__(self, i: int) -> dict:
        if DEV == "cpu":
            return self.read(i)
        if i not in self.kept:
            self.kept[i] = {k: v.to(DEV) if torch.is_tensor(v) else v for k, v in self.read(i).items()}
        return self.kept[i]

    def read(self, i: int) -> dict:
        s = slice(self.off[i], self.off[i + 1])
        lp = torch.from_numpy(self.host[s].astype(np.float32)).log_softmax(-1)
        shift = torch.from_numpy(self.shift[s].astype(np.float32) / 256)
        return {"p": int(self.plen[i]), "ids": torch.from_numpy(self.small[self.ids[self.idoff[i]:self.idoff[i + 1]]]), "top": torch.from_numpy(self.small[self.top[s]]),
                "lp": lp, "want": (lp + shift).softmax(-1), "ent": torch.from_numpy(self.ent[s])}


class Nudge(nn.Module):
    def __init__(self, bags, kind: str):
        super().__init__()
        (self.flat, self.off), self.kind = bags, kind
        self.len = torch.diff(self.off, append=torch.tensor([len(self.flat)], device=DEV))
        self.emb = nn.EmbeddingBag(BUCKETS, D, mode="mean")
        self.inp = nn.Linear(2 * D + 34, H)
        self.drop = nn.Dropout(DROP)
        self.reader = nn.ModuleList(Block() for _ in range(LAYERS))
        self.norm = nn.LayerNorm(H)
        self.q = nn.Linear(H, D)
        self.mlp = nn.Sequential(nn.Linear(D + H // 4 + 5, 96), nn.GELU(), nn.Linear(96, 1))
        self.h2 = nn.Linear(H, H // 4)
        self.beta = nn.Parameter(torch.zeros(4))
        self.bias = nn.Linear(D, 1)

    def table(self, qs):
        """Vectors of only the tokens this batch uses, and where each one sits."""
        used, where = torch.cat([torch.cat([q["ids"], q["top"].flatten()]) for q in qs]).unique(return_inverse=True)
        n = self.len[used]
        off = n.cumsum(0) - n
        flat = self.flat[torch.repeat_interleave(self.off[used] - off, n) + torch.arange(int(n.sum()), device=DEV)]
        return self.emb(flat, off), where

    def forward(self, qs, rows=slice(None)):
        """The change to each candidate's log-prob, for the chosen answer positions of the batch, one answer after the other."""
        lp, ent = torch.cat([q["lp"] for q in qs])[rows], torch.cat([q["ent"] for q in qs])[rows, None]
        temp = lp * self.beta[0] if self.kind == "nohost" else lp * (self.beta[0] + self.beta[1] * ent + self.beta[2] * ent ** 2)
        if self.kind == "temperature":
            return temp
        table, where = self.table(qs)
        xs, cs = [], []
        for q in qs:
            a, b, where = where[:len(q["ids"])], where[len(q["ids"]):len(q["ids"]) + q["top"].numel()], where[len(q["ids"]) + q["top"].numel():]
            cs.append(b.view(-1, 32))
            host, seen, at = torch.zeros(len(a), 34, device=DEV), torch.zeros(len(a), D, device=DEV), slice(q["p"] - 1, q["p"] - 1 + len(q["lp"]))  # step t reads token t-1 and the host's view of step t
            if self.kind != "nohost":
                host[at, :32], host[at, 32] = q["lp"].clamp(-12) / 6, q["ent"]
                seen[at] = (q["lp"].exp()[..., None] * table[cs[-1]]).sum(1)  # what the host itself wants to say, as one vector
            host[q["p"] - 1:, 33] = 1
            xs.append(torch.cat([self.drop(table[a]), self.drop(seen), host], -1))
        c = table[torch.cat(cs)[rows]]
        if self.kind == "bias":
            return temp + 3 * torch.tanh(self.bias(c)[..., 0])
        out = self.inp(nn.utils.rnn.pad_sequence(xs, batch_first=True))
        bias = causal_bias(out.shape[1])
        for block in self.reader:
            out = block(out, bias)
        h = torch.cat([out[i, q["p"] - 1:q["p"] - 1 + len(q["lp"])] for i, q in enumerate(qs)])[rows]
        h = self.drop(self.norm(h))
        if self.kind == "nocontext":
            h = h * 0
        feats = torch.stack([lp.clamp(-12) / 6, lp - lp[:, :1], ent.expand_as(lp), torch.arange(32, device=DEV).expand_as(lp) / 32, lp.exp()], -1)
        if self.kind == "nohost":
            feats = feats * 0
        s = (c * self.q(h)[:, None]).sum(-1) / D ** 0.5 + self.mlp(torch.cat([c, self.h2(h)[:, None].expand(-1, 32, -1), feats], -1))[..., 0]
        return temp + 3 * torch.tanh(s)


def score(m, data, rows) -> tuple[dict, torch.Tensor]:
    """Sums over all steps of the given answers, plus the KL before and after per answer (for intervals over problems)."""
    a, per = torch.zeros(6), []
    m.eval()
    with torch.no_grad():
        for q in map(data.__getitem__, rows):
            new = (q["lp"] + m([q])).log_softmax(-1)
            t = q["want"]
            lt = t.clamp_min(1e-12).log()
            flip = t.argmax(-1) != q["lp"].argmax(-1)
            r = torch.stack([(t * (lt - q["lp"])).sum(), (t * (lt - new)).sum(), flip.sum(), (flip & (new.argmax(-1) == t.argmax(-1))).sum(),
                             (~flip & (new.argmax(-1) != t.argmax(-1))).sum(), torch.tensor(len(t), device=DEV)]).float().cpu()
            a += r
            per.append(r[:2])
    m.train()
    return {"kl_closed_%": round(100 * float(1 - a[1] / a[0]), 2), "kl_before": round(float(a[0] / a[5]), 4), "first_choice_changes_%": round(100 * float(a[2] / a[5]), 1),
            "of_these_right_%": round(100 * float(a[3] / a[2]), 1), "wrong_changes_%": round(100 * float(a[4] / a[5]), 2)}, torch.stack(per)


def interval(per: torch.Tensor, problems: list[int]) -> list[float]:
    """95% interval of the KL closed, drawing problems with replacement."""
    names, at = np.unique(problems, return_inverse=True)
    by = np.zeros((len(names), 2))
    np.add.at(by, at, per.numpy())
    pick = np.random.default_rng(0).integers(len(names), size=(5000, len(names)))
    x = by[pick].sum(1)
    return [round(float(v), 2) for v in np.quantile(100 * (1 - x[:, 1] / x[:, 0]), (0.025, 0.975))]


def main() -> None:
    folder, seed, epochs = Path(sys.argv[1]), int(sys.argv[3]), int(sys.argv[4])
    torch.manual_seed(seed)
    torch.set_flush_denormal(True)
    data = Answers(folder)
    test, dev, train = (data.rows(lo, hi) for lo, hi in ((0, 128), (128, 192), (192, 1024)))
    if KIND == "half":
        train = [i for i in train if data.prompt[i] % 2]
    m = Nudge(data.bags, "full" if KIND in ("big", "half") else KIND).to(DEV)
    rates = [1e-3, EMB_LR]
    opt = torch.optim.AdamW([{"params": [p for n, p in m.named_parameters() if not n.startswith("emb.")]}, {"params": m.emb.parameters()}], 1e-3, weight_decay=0.05)
    epochs *= 2 if KIND == "half" else 1
    print(KIND, seed, "parameters", sum(p.numel() for p in m.parameters()), "answers", len(train), len(dev), len(test), flush=True)
    start, best, g, step, steps = time.time(), (-1e9, 0, None), torch.Generator().manual_seed(seed), 0, epochs * -(-len(train) // 4)
    for epoch in range(1, epochs + 1):
        for idx in torch.randperm(len(train), generator=g).split(4):
            for gr, top_lr in zip(opt.param_groups, rates):
                gr["lr"] = top_lr * min((step + 1) / 100, 1 - step / steps)
            batch = [data[train[i]] for i in idx]
            new = (torch.cat([q["lp"] for q in batch]) + m(batch)).log_softmax(-1)
            loss = -(torch.cat([q["want"] for q in batch]) * new).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            step += 1
        r = score(m, data, dev)[0]
        print(f"epoch {epoch} {time.time() - start:.0f}s dev", r, flush=True)
        if r["kl_closed_%"] > best[0]:
            best = r["kl_closed_%"], epoch, {k: v.clone() for k, v in m.state_dict().items()}
    if TUNE:
        print("TUNED", json.dumps({"kind": KIND, "emb_lr": EMB_LR, "drop": DROP, "epochs": epochs, "best_epoch": best[1], "choice_problems": best[0], "at_the_end": r["kl_closed_%"]}), flush=True)
        return
    m.load_state_dict(best[2])
    r, per = score(m, data, test)
    if os.environ.get("PER_OUT"):  # KL per test answer, to compare arms on the same answers (scripts/names_step1.py verdict)
        np.savez(os.environ["PER_OUT"], before=per[:, 0].numpy(), left=per[:, 1].numpy(), answers=np.array(test), problems=data.prompt[test], info=json.dumps({"best_epoch": best[1], "choice": best[0]}))
    out = {"kind": KIND, "seed": seed, "best_epoch": best[1], "epochs": epochs, "emb_lr": EMB_LR, "drop": DROP, "choice_problems": best[0], "test": r, "test_95": interval(per, data.prompt[test]), "on_100_training_answers": score(m, data, train[:100])[0]}
    if len(sys.argv) > 5:
        out["same_nudge_scored_on_the_other_teacher"] = score(m, Answers(Path(sys.argv[5]), other_shift_only=data), test)[0]
    print("RESULT", json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
