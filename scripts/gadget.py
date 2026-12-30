"""Universal gadget, forward scan (GADGET_DESIGN.md): one set of word weights that any host turns into its own nudges.

  python scripts/gadget.py texts OUT.json --per-text 64            # laptop: the shipped texts and their marked words
  python scripts/gadget.py prepare REPO=FOLDER                     # the plain host's log-probs, once per host
  python scripts/gadget.py fit --arm words --hosts REPO=FOLDER ... --texts T.json --lr 0.003 --out RUN
  python scripts/gadget.py test RUN.pt ... --hosts REPO=FOLDER ... --out RESULTS.json
  python scripts/gadget.py serve                                   # one command per line as a JSON list; hosts, scans and bases stay in memory

FOLDER is a slim shift cache (scripts/slim_shift.py): the host's own answers, its 32 likeliest tokens and the RL shift there.

A host reads the shipped texts once. At every block its activations h_i at the marked words become directions:
    look for   A_r = sum_i a[u,r,i] (S + 0.1 tr(S)/d)^-1 (h_i - mean), divided by the size of its signal on shipped texts without marked words
    add        B_r = sum_i b[u,r,i] (h_i - mean)
    nudge      h <- h + sum_r clamp(A_r.(h - mean), +-10) B_r      u = depth of the block between 0 and 1
Only a, b and the texts are shipped. Arms: words (that); layer (words, but separate weights for every block: one host only);
free (any directions at the same places: the ceiling of the place); lora (the old rank-1 adapter on seven matrices per block).
Training, choice and test problems are split by problem: 0-127 test, 128-191 choice, the rest fit. `fit` never scores the test problems; it also
scores 126 of the answers it trained on (`seen`), to tell an arm that memorises from one that is too weak.
"""
import argparse
import gc
import json
import math
import os
import random
import re
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.compiler.fit_passes import micro_batches  # noqa: E402

CLIP, SHRINK, GATE, SKIP_WORDS, SEEN = 3.0, 0.1, 10.0, 2, 126  # the first words carry a few huge activations in every model
SPLITS = {"test": lambda p: p < 128, "choice": lambda p: (p >= 128) & (p < 192), "fit": lambda p: p >= 192}


# ---------------------------------------------------------------- texts
def word_ends(text: str) -> list[int]:
    return [m.end() for m in re.finditer(r"\S+", text)]


def mark(text: str, per_text: int) -> list[int]:
    """End positions of evenly spaced words, without the first two."""
    w = word_ends(text)[SKIP_WORDS:]
    if len(w) < per_text:
        raise ValueError(f"{len(w)} words, {per_text} wanted")
    return [w[int(i)] for i in np.linspace(0, len(w) - 1, per_text).round()]


def locate(tok, text: str, ends: list[int]) -> tuple[list[int], list[int], int]:
    """Token ids, the token that finishes each marked word, and the first token after the skipped words."""
    e = tok(text, return_offsets_mapping=True)
    stop = np.maximum.accumulate(np.array([o[1] for o in e["offset_mapping"]]))
    at = np.searchsorted(stop, ends)
    if len(at) and at.max() >= len(stop):
        raise ValueError("a marked word lies after the last token")
    return e["input_ids"], at.tolist(), int(np.searchsorted(stop, word_ends(text)[SKIP_WORDS - 1])) + 1


# ---------------------------------------------------------------- a host and its data
class fast_products:
    """TF32 on inside, back to its old state after the last thread has left (several cards run at once; the switch is global)."""
    lock, inside, old = threading.Lock(), 0, False

    def __init__(self, on: bool):
        self.on = on

    def __enter__(self):
        if self.on:
            with fast_products.lock:
                if fast_products.inside == 0:
                    fast_products.old = torch.backends.cuda.matmul.allow_tf32
                    torch.backends.cuda.matmul.allow_tf32 = True
                fast_products.inside += 1

    def __exit__(self, *_):
        if self.on:
            with fast_products.lock:
                fast_products.inside -= 1
                if fast_products.inside == 0:
                    torch.backends.cuda.matmul.allow_tf32 = fast_products.old


class TopLogZ(torch.autograd.Function):
    """Logits of the chosen tokens and the log-sum over the vocabulary: two matrix products and no kept logits.

    Hidden states and head come from bf16, so TF32 products hold them exactly; it is switched on in here only."""

    @staticmethod
    def forward(ctx, h, top, W, bias, scale, chunk):
        x, need = h.float(), ctx.needs_input_grad[0]
        lt, lz, mw = x.new_empty(top.shape), x.new_empty(len(x)), torch.empty_like(x) if need else None
        with fast_products(h.dtype == torch.bfloat16):
            for i in range(0, len(x), chunk):
                s = slice(i, i + chunk)
                lg = F.linear(x[s], W, bias) * scale
                z = lg.logsumexp(-1); lt[s] = lg.gather(-1, top[s]); lz[s] = z
                if need:
                    mw[s] = lg.sub_(z[:, None]).exp_() @ W  # the mean head row under the host's own probabilities
        ctx.save_for_backward(top, W, mw); ctx.a = (scale, chunk, h.dtype)
        return lt, lz

    @staticmethod
    def backward(ctx, gt, gz):
        (top, W, mw), (scale, chunk, dtype) = ctx.saved_tensors, ctx.a
        g = mw * gz[:, None]
        for i in range(0, len(g), chunk):
            s = slice(i, i + chunk); g[s] += torch.bmm(gt[s, None], W[top[s]])[:, 0]
        return (g * scale).to(dtype), None, None, None, None, None


class Host:
    def __init__(self, repo: str, folder: str, device: str, dtype=None, model=None, tok=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.repo, self.folder, self.dev = repo, Path(folder), device
        self.tok = tok or AutoTokenizer.from_pretrained(repo)
        if model is None:
            kw = dict(dtype=dtype or torch.bfloat16, attn_implementation="sdpa")
            try:
                model = AutoModelForCausalLM.from_pretrained(repo, **kw)
            except ValueError:  # a text model inside a picture model
                from transformers import AutoModelForImageTextToText
                model = AutoModelForImageTextToText.from_pretrained(repo, **kw)
        self.lm = model.to(device).eval().requires_grad_(False)
        self.body, cfg = self.lm.base_model, self.lm.config.get_text_config()
        self.body = getattr(self.body, "language_model", self.body)
        self.L, self.d = cfg.num_hidden_layers, cfg.hidden_size
        self.blocks = next(m for m in self.body.modules() if isinstance(m, torch.nn.ModuleList) and len(m) == self.L)
        head = self.lm.get_output_embeddings()
        self.head, self.bias = head.weight.detach(), None if head.bias is None else head.bias.detach().float()
        self.logit_scale, self.softcap = 1.0 / getattr(cfg, "logits_scaling", 1.0), getattr(cfg, "final_logit_softcapping", None)
        if os.environ.get("GADGET_COMPILE"):  # the hooks stay outside; training, scoring and the old adapter each need their own versions
            torch._dynamo.config.recompile_limit = 64
            for b in self.blocks:
                b.forward = torch.compile(b.forward, dynamic=True)
        self.nudge = self.seen = None  # nudge: (mean, A, B) per block
        self.gates = self.steady = None  # gates: collects the signals; steady: fixed signals [blocks, rank] in their place
        self.scans, self.bases, self.read = {}, {}, None  # kept in main memory, moved to the card when used
        for i, b in enumerate(self.blocks):
            b.register_forward_hook(self._hook(i))

    def _hook(self, i: int):
        def f(_m, _a, out):
            h = out[0] if isinstance(out, tuple) else out
            if self.seen is not None:
                self.seen.append(h.detach())
            if self.nudge is None:
                return out
            mean, A, B = (t[i] for t in self.nudge)
            g = ((h.float() - mean) @ A.T).clamp(-GATE, GATE) if self.steady is None else self.steady[i].expand(*h.shape[:-1], -1)
            if self.gates is not None:
                self.gates.append(g.detach())
            h = h + (g @ B).to(h.dtype)
            return (h, *out[1:]) if isinstance(out, tuple) else h
        return f

    @property
    def W(self) -> torch.Tensor:
        """The head in float32, made when needed: several hosts share a card."""
        return self.head.float()

    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
        """Last hidden states. Right padding needs no mask: attention is causal and padded places are never read."""
        return self.body(input_ids=ids.to(self.dev), use_cache=False).last_hidden_state

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        x = F.linear(h.float(), self.W, self.bias) * self.logit_scale
        return x if self.softcap is None else torch.tanh(x / self.softcap) * self.softcap

    def top_lp(self, h: torch.Tensor, top: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
        """Log-probs of 32 tokens and, in the last column, of all others together. The full logits are not kept."""
        if self.softcap is None:
            lt, lz = TopLogZ.apply(h, top, self.W, self.bias, self.logit_scale, chunk)
            lp = lt - lz[:, None]; inside = lp.logsumexp(-1, keepdim=True).clamp(max=-1e-6)
            return torch.cat([lp, torch.log(-torch.expm1(inside))], -1)

        def part(h, top):
            lg = self.logits(h)
            lp = lg.gather(-1, top) - lg.logsumexp(-1, keepdim=True)
            inside = lp.logsumexp(-1, keepdim=True).clamp(max=-1e-6)
            return torch.cat([lp, torch.log(-torch.expm1(inside))], -1)
        parts = zip(h.split(chunk), top.split(chunk))
        if h.requires_grad:
            return torch.cat([checkpoint(part, a, b, use_reentrant=False) for a, b in parts])
        return torch.cat([part(a, b) for a, b in parts])

    # ---- data
    def data(self) -> None:
        f = lambda k: np.load(self.folder / f"{k}.npy", mmap_mode="r")  # noqa: E731
        self.ids, self.idoff, self.off, self.plen, self.prob, self.top, self.shift = (f(k) for k in ("ids", "idoff", "off", "plen", "prompt", "top", "shift"))
        base = self.folder / "base_lp.npy"
        self.base = np.load(base, mmap_mode="r") if base.exists() else None

    def split(self, name: str) -> list[int]:
        if name == "seen":
            return self.split("fit")[:SEEN]
        return np.flatnonzero(SPLITS[name](np.asarray(self.prob))).tolist()

    def passes(self, answers: list[int], tokens: int) -> list[list[int]]:
        """Groups of similar length with the least padding, longest first; the padded size stays under the limit."""
        n = [int(self.idoff[i + 1] - self.idoff[i]) for i in answers]
        return [[answers[i] for i in g] for g in micro_batches(n, tokens)]

    def batch(self, answers: list[int]) -> dict:
        n = [int(self.idoff[i + 1] - self.idoff[i]) for i in answers]
        ids = torch.zeros(len(answers), max(n), dtype=torch.long)
        row, col, top, shift, base = [], [], [], [], []
        for r, i in enumerate(answers):
            ids[r, :n[r]] = torch.from_numpy(np.array(self.ids[self.idoff[i]:self.idoff[i + 1]], dtype=np.int64))
            s = slice(int(self.off[i]), int(self.off[i + 1]))
            k, p = s.stop - s.start, int(self.plen[i])
            assert p + k == n[r] and p > 0, (i, p, k, n[r])
            row.append(torch.full((k,), r)); col.append(torch.arange(p - 1, p - 1 + k))  # the place that predicts answer token j is p - 1 + j
            top.append(torch.from_numpy(np.array(self.top[s], dtype=np.int64)))
            shift.append(torch.from_numpy(np.array(self.shift[s], dtype=np.float32) / 256))
            if self.base is not None:
                base.append(torch.from_numpy(np.array(self.base[s])))
        cat = lambda x: torch.cat(x).to(self.dev, non_blocking=True)  # noqa: E731
        return {"ids": ids, "row": cat(row), "col": cat(col), "top": cat(top), "shift": cat(shift).clamp(-CLIP, CLIP), "base": cat(base) if base else None}

    def kl(self, b: dict) -> torch.Tensor:
        """KL(plain host + RL shift || nudged host) at every answer token, over 32 tokens and the rest."""
        goal = torch.cat([b["base"][:, :-1] + b["shift"], b["base"][:, -1:]], -1).log_softmax(-1)
        lp = self.top_lp(self.hidden(b["ids"])[b["row"], b["col"]], b["top"])
        return (goal.exp() * (goal - lp)).sum(-1)

    def plain(self, split: str) -> float:
        """KL per token of the plain host from its target."""
        s, n = 0.0, 0
        for i in self.split(split):
            c = slice(int(self.off[i]), int(self.off[i + 1])); base = torch.from_numpy(np.array(self.base[c])); d = torch.from_numpy(np.array(self.shift[c], dtype=np.float32) / 256).clamp(-CLIP, CLIP)
            goal = torch.cat([base[:, :-1] + d, base[:, -1:]], -1).log_softmax(-1)
            s += (goal.exp() * (goal - base)).sum().item(); n += c.stop - c.start
        return s / n

    @torch.no_grad()
    def score(self, split: str, tokens: int) -> list[tuple[int, float, float, int]]:
        """Per answer: problem, summed KL with the nudge, summed KL of the plain host, tokens."""
        out = []
        for p in self.passes(self.split(split), tokens):
            b = self.batch(p)
            k = self.kl(b)
            goal = torch.cat([b["base"][:, :-1] + b["shift"], b["base"][:, -1:]], -1).log_softmax(-1)
            k0 = (goal.exp() * (goal - b["base"])).sum(-1)
            for r, i in enumerate(p):
                m = b["row"] == r
                out.append((int(self.prob[i]), k[m].sum().item(), k0[m].sum().item(), int(m.sum())))
        return out

    # ---- the scan
    SCAN = ("mean", "rho", "EA", "EB", "Q")  # Q: how the signals of any two words vary together, EA S EA^T; S comes from texts that shape no direction
    FREE = ("mean", "rho", "S", "half")  # for any directions

    def scan(self, texts: list[dict], free: bool = False) -> None:
        """What the word weights are multiplied with at every block; a text file is read once per host."""
        self.read = json.dumps(texts)
        if self.read not in self.scans:
            self.scans[self.read] = {k: v.cpu() for k, v in self._scan(texts).items()}
        for k in {*self.SCAN, *self.FREE}:
            setattr(self, k, None)
        for k in self.FREE if free else self.SCAN:
            setattr(self, k, self.scans[self.read][k].to(self.dev))

    @torch.no_grad()
    def _scan(self, texts: list[dict]) -> dict[str, torch.Tensor]:
        words, every, apart = ([[] for _ in self.blocks] for _ in range(3))
        keep, self.nudge = self.nudge, None
        for t in texts:
            ids, at, first = locate(self.tok, t["text"], t["ends"])
            self.seen = []
            self.hidden(torch.tensor([ids]))
            for l, h in enumerate(self.seen):
                if t["ends"]:
                    words[l].append(h[0, at].float().cpu()); every[l].append(h[0, first:].float().cpu())
                else:
                    apart[l].append(h[0, first:].float().cpu())
        self.seen, self.nudge = None, keep
        eye = torch.eye(self.d, device=self.dev, dtype=torch.float64)
        out: dict[str, list] = {k: [] for k in ("mean", "S", "rho", "EA", "EB", "half", "Q")}
        for w, x, y in zip(words, every, apart):
            w, x = (torch.cat(v).to(self.dev).double() for v in (w, x))
            m = x.mean(0)
            C = (x - m).T @ (x - m) / len(x)
            e, V = torch.linalg.eigh(C + SHRINK * C.trace() / self.d * eye)
            r = C.trace().sqrt()
            A = (w - m) @ (V / e) @ V.T
            if y:  # on the texts that made C a signal looks about a third smaller than elsewhere, more so the wider the host
                y = torch.cat(y).to(self.dev).double() - m; C = y.T @ y / len(y)
            for k, v in dict(mean=m, S=C, rho=r, EA=A, EB=w - m, half=V / e.sqrt() @ V.T, Q=A @ C @ A.T).items():
                out[k].append(v.float())
        return {k: torch.stack(v) for k, v in out.items()}


# ---------------------------------------------------------------- word weights
def depth_mix(L: int, U: int) -> torch.Tensor:
    """[L, U]: every block takes a straight-line mix of the two nearest of U depths."""
    x = ((torch.arange(L) + 0.5) / L * U - 0.5).clamp(0, U - 1)
    lo = x.floor().long().clamp(max=max(U - 2, 0))
    m = torch.zeros(L, U)
    m[torch.arange(L), lo] = 1 - (x - lo)
    if U > 1:
        m[torch.arange(L), lo + 1] = x - lo
    return m


@torch.no_grad()
def shared_basis(hosts: list[Host], U: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per depth, coordinates in which the training hosts' directions are about orthonormal, so that Adam treats them alike.

    It is folded into the shipped weights, so installing needs only a and b. Mixes of words that move no training host are left out:
    training cannot see them, so Adam would fill them with noise that another host may react to."""
    key = (tuple((h.repo, h.read) for h in hosts), U)
    if key in hosts[0].bases:
        return hosts[0].bases[key]
    CA, CB = [], []
    for u in range(U):
        ga = gb = 0
        for h in hosts:
            l = min(h.L - 1, int((u + 0.5) / U * h.L))
            ga = ga + (h.EA[l] @ h.EB[l].T).cpu().double() / len(hosts)
            gb = gb + (h.EB[l] @ h.EB[l].T / h.rho[l] ** 2).cpu().double() / len(hosts)
        for g, out in ((ga, CA), (gb, CB)):
            e, V = torch.linalg.eigh((g + g.T) / 2)
            out.append(V * (e > 1e-5 * e.mean()) / (e.clamp_min(0) + 1e-2 * e.clamp_min(0).mean()).sqrt())
    hosts[0].bases[key] = torch.stack(CA).float(), torch.stack(CB).float()
    return hosts[0].bases[key]


def build(h: Host, a: torch.Tensor, b: torch.Tensor, free: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Word weights [depths, rank, words] (or free ones [blocks, rank, width]) -> the host's own nudges."""
    a, b = a.to(h.dev), b.to(h.dev)
    if free:
        A, B = a @ h.half, b * h.rho[:, None, None]
        var = ((A @ h.S) * A).sum(-1, keepdim=True)
    else:
        D = depth_mix(h.L, len(a)).to(h.dev)
        x = torch.einsum("lu,urn->lrn", D, a)
        A, B, var = x @ h.EA, torch.einsum("lu,urn->lrn", D, b) @ h.EB, ((x @ h.Q) * x).sum(-1, keepdim=True)
    return h.mean, A / var.clamp_min(1e-12).sqrt(), B


class Weights(torch.nn.Module):
    """The trained numbers of one arm. `shipped` returns what goes into the file."""

    def __init__(self, arm: str, hosts: list[Host], rank: int, depths: int, seed: int):
        super().__init__()
        self.arm, h = arm, hosts[0]
        if arm in ("layer", "free") and len(hosts) > 1:
            raise SystemExit(f"{arm} is for one host")
        U = depths if arm == "words" else h.L
        N = h.d if arm == "free" else h.EA.shape[1]
        g = torch.Generator().manual_seed(seed)
        self.a = torch.nn.Parameter((torch.randn(U, rank, N, generator=g) / math.sqrt(N)).to(h.dev))
        self.b = torch.nn.Parameter(torch.zeros(U, rank, N, device=h.dev))
        if arm != "free":
            CA, CB = shared_basis(hosts, U)
            self.register_buffer("CA", CA.to(h.dev)); self.register_buffer("CB", CB.to(h.dev))

    def shipped(self) -> tuple[torch.Tensor, torch.Tensor]:
        """b is divided by the root of its width: one Adam step then moves an add vector by about lr times the size of the host's activations."""
        b = self.b / math.sqrt(self.b.shape[-1])
        if self.arm == "free":
            return self.a, b
        return self.a @ self.CA.mT, b @ self.CB.mT


# ---------------------------------------------------------------- fitting
def closed(rows: list[tuple[int, float, float, int]]) -> float:
    return 100 * (1 - sum(r[1] for r in rows) / sum(r[2] for r in rows))


def interval(rows: list[tuple[int, float, float, int]], n: int = 2000) -> list[float]:
    """95% interval of the closed share; problems are drawn again, not tokens."""
    p = sorted({r[0] for r in rows})
    x = np.zeros((len(p), 2)); at = {q: i for i, q in enumerate(p)}
    for q, k, k0, _ in rows:
        x[at[q]] += k, k0
    s = x[np.random.default_rng(0).integers(0, len(p), (n, len(p)))].sum(1)
    return np.percentile(100 * (1 - s[:, 0] / s[:, 1]), [2.5, 97.5]).round(2).tolist()


def batches(hosts: list[Host], epochs: int, size: int, seed: int) -> list[list[tuple[int, list[int]]]]:
    """Steps with one batch of every host. Each host gets the order it would get alone; a host with fewer answers starts again."""
    todo = []
    for h in hosts:
        rng, mine = random.Random(seed), []
        for _ in range(epochs):
            x = h.split("fit"); rng.shuffle(x)
            now = [x[i:i + size] for i in range(0, len(x), size)]
            rng.shuffle(now); mine += now
        todo.append(mine)
    return [[(k, m[i % len(m)]) for k, m in enumerate(todo)] for i in range(max(map(len, todo)))]


def fit(a: argparse.Namespace) -> None:
    t0 = time.time()
    hosts = open_hosts(a.hosts)
    for h in hosts:
        h.nudge = None
    texts = json.loads(Path(a.texts).read_text())
    if a.arm == "lora":
        from src.compiler.rank_adapter import attach_rank_adapters
        assert len(hosts) == 1, "lora is for one host"
        torch.manual_seed(a.seed)
        ad = attach_rank_adapters(hosts[0].body, rank=1)
        params, W = [p for m in ad.values() for p in (m.lora_A, m.lora_B)], None
    else:
        for h in hosts:
            h.scan(texts, a.arm == "free")
        W = Weights(a.arm, hosts, a.rank, a.depths, a.seed)
        params = [W.a, W.b]
    plan = batches(hosts, a.epochs, 16, a.seed)
    if a.steps:
        plan = plan[:a.steps]  # a trial run, not a result
    opt, warm = torch.optim.Adam(params, lr=a.lr), max(1, len(plan) // 10)
    plain = [h.plain("fit") for h in hosts] if len(hosts) > 1 else [1.0]
    even = [sum(plain) / len(plain) / x for x in plain]  # every family counts by the share it has closed, however large its own shift is
    print(f"{a.arm} {sum(p.numel() for p in params)} numbers, {len(plan)} steps, ready after {time.time() - t0:.0f}s, host weights {[round(x, 2) for x in even]}", flush=True)
    where: dict[str, list[int]] = {}
    for k, h in enumerate(hosts):
        where.setdefault(str(h.dev), []).append(k)
    pool = ThreadPoolExecutor(len(where), initializer=lambda: setattr(torch._dynamo.config, "recompile_limit", 64))  # the setting belongs to a thread
    log, t1 = [], time.time()
    for step, now in enumerate(plan):
        for g in opt.param_groups:
            g["lr"] = a.lr * (min(1, (step + 1) / warm) if step < warm else 0.5 + 0.5 * math.cos(math.pi * (step - warm) / (len(plan) - warm)))
        opt.zero_grad(set_to_none=True)
        if W is not None:  # built once per step; the passes collect gradients on the built directions
            file = W.shipped(); made, leaf = [], []
            for h in hosts:
                m = build(h, *file, free=a.arm == "free"); made += m[1:]
                leaf += (mine := [t.detach().requires_grad_() for t in m[1:]]); h.nudge = (m[0], *mine)

        def passes(ks: list[int]) -> list[float]:
            """The batches of the hosts on one card."""
            out = []
            for k in ks:
                h, answers = hosts[k], now[k][1]; loss, total = 0.0, sum(int(h.off[i + 1] - h.off[i]) for i in answers)
                for p in h.passes(answers, a.pass_tokens):
                    part = h.kl(h.batch(p)).sum() / total
                    (part * even[k] / len(hosts)).backward(); loss += part.item()
                out.append(loss)
            return out
        # The first steps compile, one card after the other. After them nothing may compile: it breaks the other card's thread. A batch of a new kind then runs uncompiled.
        with torch.compiler.set_stance("eager_on_recompile" if step > 1 else "default"):
            each = list((pool.map if step > 1 else map)(passes, where.values()))
        got = dict(zip((k for ks in where.values() for k in ks), (x for r in each for x in r)))
        if W is not None:
            torch.autograd.backward(made, [t.grad for t in leaf])
            for h in hosts:
                h.nudge = None
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        if not math.isfinite(gn):
            raise SystemExit(f"step {step}: the gradient is not finite")
        opt.step(); log += [(k, got[k]) for k in range(len(hosts))]
        if step % 10 == 0:
            print(f"step {step} KL {' '.join(f'{got[k]:.4f}' for k in range(len(hosts)))} grad {gn:.3f} {time.time() - t1:.0f}s", flush=True)
    pool.shutdown()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    state = {"arm": a.arm, "texts": texts, "config": {k: v for k, v in vars(a).items() if k != "run"}}
    if W is None:
        state["lora"] = {k: (m.lora_A.detach().cpu(), m.lora_B.detach().cpu()) for k, m in ad.items()}
    else:
        state["a"], state["b"] = (t.detach().cpu() for t in W.shipped())
    torch.save(state, f"{out}.pt")  # not with_suffix: names hold learning rates with dots
    res = {"arm": a.arm, "lr": a.lr, "seed": a.seed, "rank": a.rank, "depths": a.depths, "epochs": a.epochs, "train_seconds": round(time.time() - t1),
           "loss": log, "choice": {}, "seen": {}}
    for h in hosts:
        if W is not None:
            with torch.no_grad():
                h.nudge = build(h, *W.shipped(), free=a.arm == "free")
        for k in ("choice", "seen"):
            rows = h.score(k, 2 * a.pass_tokens); res[k][h.repo] = round(closed(rows), 2); res.setdefault("rows", {}).setdefault(k, {})[h.repo] = rows  # per answer, for paired intervals
        h.nudge = None
    if W is None:
        unwrap(hosts[0].body)
    Path(f"{out}.json").write_text(json.dumps(res))
    print("CHOICE", json.dumps({k: v for k, v in res.items() if k not in ("loss", "rows")}), f"{time.time() - t0:.0f}s in all", flush=True)


def unwrap(body: torch.nn.Module) -> None:
    """Take the old adapter off again."""
    from src.compiler.rank_adapter import RankKLinear

    for m in list(body.modules()):
        for k, c in list(m.named_children()):
            if isinstance(c, RankKLinear):
                setattr(m, k, c.base)


# ---------------------------------------------------------------- testing
def install(h: Host, state: dict, shuffle: int | None = None, size: float = 1.0) -> None:
    """Plug a file into a host. shuffle: every word gets another word's weights, and every add vector keeps its real length times `size`.

    Without that length the shuffled add vectors come out several times too long and any file would look useless when shuffled."""
    if state["arm"] == "lora":
        raise SystemExit("lora files are not built from a scan")
    h.scan(state["texts"], state["arm"] == "free")
    a, b = state["a"], state["b"]
    with torch.no_grad():
        h.nudge = build(h, a, b, free=state["arm"] == "free")
        if shuffle is not None:
            p = torch.randperm(a.shape[-1], generator=torch.Generator().manual_seed(shuffle)); real = h.nudge[2].norm(dim=-1, keepdim=True)
            mean, A, B = build(h, a[..., p], b[..., p]); h.nudge = (mean, A, B / B.norm(dim=-1, keepdim=True).clamp_min(1e-12) * real * size)


@torch.no_grad()
def always_on(h: Host) -> torch.Tensor:
    """[blocks, rank]: the average signal of the installed nudges over the host's answers to the choice problems."""
    s, n = 0, 0
    for i in h.split("choice"):  # one answer at a time: no padding
        h.gates = []; h.hidden(h.batch([i])["ids"]); g = torch.stack([x[0, int(h.plen[i]) - 1:-1].sum(0) for x in h.gates]); h.gates = None
        s, n = s + g, n + int(h.off[i + 1] - h.off[i])
    return s / n


def test(a: argparse.Namespace) -> None:
    """Scores files on the test problems. --shuffles N also scores N shuffles of every word file at full, half and quarter size.
    --steady also scores every word file with its signals held at their average: a constant push that reads nothing."""
    out = {}
    for spec in a.hosts:
        h = open_hosts([spec])[0]; h.nudge = None

        def add(tag: str, state: dict) -> None:
            rows = h.score("test", 2 * a.pass_tokens)
            r = {"host": h.repo, "file": tag, "arm": state["arm"], "closed": round(closed(rows), 2), "ci95": interval(rows),
                 "kl_plain": round(sum(x[2] for x in rows) / sum(x[3] for x in rows), 5), "answers": len(rows)}
            out[f"{h.repo}|{tag}"] = r | {"rows": rows}
            print("TEST", json.dumps(r), flush=True)
        for f in a.files:
            state, name = torch.load(f, weights_only=False, map_location="cpu"), Path(f).name.removesuffix(".pt")
            if state["arm"] == "lora":
                from src.compiler.rank_adapter import attach_rank_adapters
                ad = attach_rank_adapters(h.body, rank=1)
                assert set(ad) == set(state["lora"]), "the adapter belongs to another host"
                with torch.no_grad():
                    for k, (x, y) in state["lora"].items():
                        ad[k].lora_A.copy_(x); ad[k].lora_B.copy_(y)
                add(name, state); unwrap(h.body)
                continue
            install(h, state); add(name, state)
            if a.steady:
                h.steady = always_on(h); add(f"{name}|steady", state); h.steady = None
            for n in range(a.shuffles if state["arm"] in ("words", "layer") else 0):
                for size in (1.0, 0.5, 0.25):
                    install(h, state, n, size); add(f"{name}|shuffle{n}x{size:g}", state)
            h.nudge = None
        del h; torch.cuda.empty_cache()
    Path(a.out).write_text(json.dumps(out))


# ---------------------------------------------------------------- preparation
OPEN: dict[str, Host] | None = None  # `serve` keeps its hosts here


def open_hosts(specs: list[str]) -> list[Host]:
    """REPO=FOLDER or REPO=FOLDER@cuda:1"""
    out = []
    for s in specs:
        if OPEN is None or s not in OPEN:
            repo, rest = s.split("=", 1)
            folder, _, dev = rest.partition("@")
            h = Host(repo, folder, dev or ("cuda" if torch.cuda.is_available() else "cpu"))
            if OPEN is not None:
                OPEN[s] = h
        else:
            h = OPEN[s]
        h.data(); out.append(h)
    return out


def serve(_a: argparse.Namespace) -> None:
    """Runs fits one after another in one process. A failed one leaves clean hosts behind for the next."""
    global OPEN
    OPEN = {}
    for line in sys.stdin:
        try:
            a = parser().parse_args(json.loads(line)); a.run(a); bad = 0
        except (Exception, SystemExit):
            traceback.print_exc(file=sys.stdout); OPEN.clear(); bad = 1
        gc.collect(); torch.cuda.empty_cache()
        print("SERVED", bad, flush=True)


@torch.no_grad()
def prepare(a: argparse.Namespace) -> None:
    for h in open_hosts(a.hosts):
        out = np.zeros((len(h.top), h.top.shape[1] + 1), np.float32)
        for p in h.passes(list(range(len(h.plen))), 2 * a.pass_tokens):
            b = h.batch(p)
            lp = h.top_lp(h.hidden(b["ids"])[b["row"], b["col"]], b["top"]).cpu().numpy()
            i0 = 0
            for i in p:
                n = int(h.off[i + 1] - h.off[i]); out[int(h.off[i]):int(h.off[i + 1])] = lp[i0:i0 + n]; i0 += n
        np.save(h.folder / "base_lp.npy", out)
        gap = np.abs(np.exp(out[:, 0]) - np.exp(np.load(h.folder / "host.npy", mmap_mode="r")[:, 0].astype(np.float32))) if (h.folder / "host.npy").exists() else np.zeros(1)
        print(f"PREPARED {h.repo}: {len(out)} places, likeliest token's probability off by {gap.mean():.4f} on average from the cache, worst {gap.max():.3f}", flush=True)
        h.data(); print(f"NOISE {h.repo}: a host without any nudge scores {closed(h.score('choice', a.pass_tokens)):.2f}% (0 but for rounding)", flush=True)


def texts(a: argparse.Namespace) -> None:
    """RL-teacher answers to fit problems, cut to about 512 of its tokens. The file holds plain text only. The last --extra texts have no
    marked words: a host measures the size of its signals on them."""
    import compile_v2 as cv

    pair, seed, n = "7b_1.7b", 42, 1024
    seqs = torch.load(ROOT / a.source, weights_only=False, mmap=True)
    seqs = seqs["seqs"] if isinstance(seqs, dict) else seqs
    tok, probs, out = cv.tokenizer(pair, "rl"), cv.calibration_problems(seed, n), []
    for q in seqs:
        i, g = int(q["prompt_idx"]), q["ids"].tolist()[int(q["p_len"]):]
        if i < 192 or not 400 <= len(g) <= 1500:
            continue
        s = probs[i]["problem"] + "\n" + tok.decode(g[:512], skip_special_tokens=True)
        if len(word_ends(s)) >= a.per_text + SKIP_WORDS + 40 and s.isascii():
            out.append({"prompt": i, "text": s, "ends": mark(s, a.per_text) if len(out) < a.n_texts else []})
        if len(out) == a.n_texts + a.extra:
            break
    assert len(out) == a.n_texts + a.extra, len(out)
    Path(a.out).write_text(json.dumps(out)); print(len(out), "texts", sum(len(t["ends"]) for t in out), "marked words", Path(a.out).stat().st_size, "bytes")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(required=True)
    p = sub.add_parser("texts"); p.set_defaults(run=texts); p.add_argument("out"); p.add_argument("--per-text", type=int, default=64); p.add_argument("--extra", type=int, default=0)
    p.add_argument("--n-texts", type=int, default=16); p.add_argument("--source", default="results/adapters_v2/7b_1.7b/cache_rollouts_teacher_f16_s42_m2048_n1024.pt")
    p = sub.add_parser("prepare"); p.set_defaults(run=prepare); p.add_argument("hosts", nargs="+"); p.add_argument("--pass-tokens", type=int, default=6000)
    p = sub.add_parser("fit"); p.set_defaults(run=fit); p.add_argument("--arm", choices=("words", "layer", "free", "lora"), required=True)
    p.add_argument("--hosts", nargs="+", required=True); p.add_argument("--texts", required=True); p.add_argument("--lr", type=float, required=True)
    p.add_argument("--out", required=True); p.add_argument("--rank", type=int, default=8); p.add_argument("--depths", type=int, default=12)
    p.add_argument("--epochs", type=int, default=3); p.add_argument("--steps", type=int, default=0); p.add_argument("--seed", type=int, default=0); p.add_argument("--pass-tokens", type=int, default=6000)
    p = sub.add_parser("test"); p.set_defaults(run=test); p.add_argument("files", nargs="+"); p.add_argument("--hosts", nargs="+", required=True)
    p.add_argument("--shuffles", type=int, default=0); p.add_argument("--steady", action="store_true"); p.add_argument("--out", required=True); p.add_argument("--pass-tokens", type=int, default=6000)
    p = sub.add_parser("serve"); p.set_defaults(run=serve)
    return ap


def main() -> None:
    a = parser().parse_args(); a.run(a)


if __name__ == "__main__":
    main()
