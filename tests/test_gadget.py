"""scripts/gadget.py on tiny random models of two families."""
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import gadget as G  # noqa: E402

V = 300


class Tok:
    """Characters in groups of n: a stand-in for a tokenizer with offsets."""

    def __init__(self, n):
        self.n = n

    def __call__(self, text, return_offsets_mapping=False):
        s = [(i, min(i + self.n, len(text))) for i in range(0, len(text), self.n)]
        return {"input_ids": [sum(map(ord, text[a:b])) % V for a, b in s], "offset_mapping": s}


def model(kind, d=32, L=3, seed=0):
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    kw = dict(vocab_size=V, hidden_size=d, intermediate_size=2 * d, num_hidden_layers=L, num_attention_heads=4, num_key_value_heads=2,
              max_position_embeddings=512, initializer_range=0.2, attn_implementation="sdpa")
    m = Qwen3ForCausalLM(Qwen3Config(head_dim=d // 4, tie_word_embeddings=False, **kw)) if kind == "qwen" else LlamaForCausalLM(LlamaConfig(tie_word_embeddings=True, **kw))
    return m.float()


def write_data(folder, m, n=230, seed=0):
    """Random answers with the model's own 32 likeliest tokens and a random shift."""
    folder.mkdir(parents=True, exist_ok=True)
    g, ids, top, shift, off, idoff, plen, prob = np.random.default_rng(seed), [], [], [], [0], [0], [], []
    for p in list(range(0, 6)) + list(range(128, 134)) + list(range(192, 192 + n - 12)):
        pl, k = int(g.integers(3, 8)), int(g.integers(4, 20))
        x = g.integers(0, V, pl + k)
        with torch.no_grad():
            t = m(torch.tensor(x[None])).logits[0, pl - 1:pl - 1 + k].topk(32).indices.numpy()
        ids.append(x); top.append(t); shift.append((np.where(t % 7 == 0, 1.5, -0.2) * 256).astype(np.int16))
        off.append(off[-1] + k); idoff.append(idoff[-1] + pl + k); plen.append(pl); prob.append(p)
    for k, v in dict(ids=np.concatenate(ids).astype(np.int32), top=np.concatenate(top).astype(np.int32), shift=np.concatenate(shift), off=np.array(off),
                     idoff=np.array(idoff), plen=np.array(plen), prompt=np.array(prob)).items():
        np.save(folder / f"{k}.npy", v)


def texts():
    r = np.random.default_rng(3); w = ["so", "therefore", "x=2", "wait,", "we", "have", "1+1", "sum", "prime", "thus"]
    out = []
    for _ in range(4):
        s = " ".join(r.choice(w, 60)); out.append({"text": s, "ends": G.mark(s, 20)})
    return out


def host(kind, tmp, tok=2, **kw):
    m = model(kind, **kw); f = tmp / f"{kind}{kw.get('seed', 0)}"
    if not f.exists():
        write_data(f, m)
    h = G.Host(kind, f, "cpu", model=m, tok=Tok(tok)); h.data()
    return h


@pytest.fixture
def ready(tmp_path, monkeypatch):
    made = {}

    def opener(specs):
        for s in specs:
            if s not in made:
                made[s] = host(s, tmp_path, tok=2 if s == "qwen" else 3, **({} if s == "qwen" else dict(d=48, L=5)))
            made[s].nudge = None; made[s].data()
        return [made[s] for s in specs]
    monkeypatch.setattr(G, "open_hosts", opener)
    G.prepare(SimpleNamespace(hosts=["qwen", "llama"], pass_tokens=64)); opener(["qwen", "llama"])
    (tmp_path / "t.json").write_text(json.dumps(texts()))
    return SimpleNamespace(tmp=tmp_path, open=opener, texts=str(tmp_path / "t.json"))


def args(r, arm, hosts, out, **kw):
    return SimpleNamespace(**dict(arm=arm, hosts=hosts, texts=r.texts, lr=0.01, out=str(r.tmp / out), rank=2, depths=2, epochs=3, seed=0, pass_tokens=256) | kw)


def test_kl_by_hand_and_batching(ready):
    h = ready.open(["qwen"])[0]
    i = 7
    x, p = torch.tensor(np.array(h.ids[h.idoff[i]:h.idoff[i + 1]], dtype=np.int64)), int(h.plen[i])
    lp = h.lm(x[None]).logits[0].log_softmax(-1).double(); want = []
    for j in range(int(h.off[i + 1] - h.off[i])):
        row = lp[p - 1 + j]; top = torch.tensor(np.array(h.top[h.off[i] + j], dtype=np.int64)); s = torch.tensor(np.array(h.shift[h.off[i] + j])) / 256
        inside = row[top].exp(); rest = 1 - inside.sum()
        goal = torch.cat([inside * s.exp(), rest[None]]); goal = goal / goal.sum()
        want.append((goal * (goal / torch.cat([inside, rest[None]])).log()).sum().item())
    alone = h.kl(h.batch([i])); mixed = h.batch([3, i, 20]); got = h.kl(mixed)[mixed["row"] == 1]
    assert np.allclose(alone.numpy(), want, atol=1e-5) and np.allclose(got.numpy(), want, atol=1e-5) and max(want) > 0.01


def test_zero_weights_change_nothing(ready):
    h = ready.open(["qwen"])[0]; h.scan(texts()); b = h.batch([1, 2])
    before = h.kl(b); W = G.Weights("words", [h], 2, 2, 0); h.nudge = G.build(h, *W.shipped())
    assert torch.equal(before, h.kl(b).detach())


def test_nudge_is_what_the_formula_says(ready):
    """The nudged model equals one whose blocks are edited by hand, and the signal has SD 1 over the scan."""
    h = ready.open(["qwen"])[0]; h.scan(texts()); a, b = torch.randn(2, 2, 80), torch.randn(2, 2, 80) * 0.01
    mean, A, B = G.build(h, a, b); sig, H, W = [], [], []
    for t in texts():
        ids, at, first = G.locate(h.tok, t["text"], t["ends"]); h.seen = []; h.hidden(torch.tensor([ids])); H.append(h.seen[1][0, first:]); W.append(h.seen[1][0, at]); h.seen = None
    H, W = torch.cat(H).double(), torch.cat(W).double(); m = H.mean(0); C = (H - m).T @ (H - m) / len(H)
    D = G.depth_mix(3, 2)[1].double(); aw = torch.einsum("u,urn->rn", D, a.double()); bw = torch.einsum("u,urn->rn", D, b.double())
    raw = aw @ (W - m) @ torch.linalg.inv(C + 0.1 * C.trace() / h.d * torch.eye(h.d, dtype=torch.double))
    assert torch.allclose(A[1].double(), raw / ((H - m) @ raw.T).pow(2).mean(0).sqrt()[:, None], rtol=1e-3, atol=1e-4)
    assert torch.allclose(B[1].double(), bw @ (W - m), rtol=1e-3, atol=1e-5)
    assert torch.allclose(((H - m) @ A[1].double().T).std(0, unbiased=False), torch.ones(2, dtype=torch.double), atol=1e-3)


def test_rotating_the_host_changes_nothing(tmp_path):
    """Another basis for the same model must give the same gadget: only then does it read the model and not its coordinates."""
    m = model("qwen")
    Q = torch.linalg.qr(torch.randn(32, 32, dtype=torch.double, generator=torch.Generator().manual_seed(5)))[0].float()
    r = copy.deepcopy(m)
    with torch.no_grad():
        r.model.embed_tokens.weight.copy_(m.model.embed_tokens.weight @ Q); r.lm_head.weight.copy_(m.lm_head.weight @ Q)
        for x, y in zip(m.model.layers, r.model.layers):
            for k in ("q_proj", "k_proj", "v_proj"):
                getattr(y.self_attn, k).weight.copy_(getattr(x.self_attn, k).weight @ Q)
            y.self_attn.o_proj.weight.copy_(Q.T @ x.self_attn.o_proj.weight)
            for k in ("gate_proj", "up_proj"):
                getattr(y.mlp, k).weight.copy_(getattr(x.mlp, k).weight @ Q)
            y.mlp.down_proj.weight.copy_(Q.T @ x.mlp.down_proj.weight)
    ids = torch.randint(0, V, (2, 30)); a, b = torch.randn(2, 2, 80), torch.randn(2, 2, 80) * 0.02
    out = []
    for q in (m, r):
        h = G.Host("x", tmp_path, "cpu", model=q, tok=Tok(2)); plain = q(ids).logits; h.scan(texts()); h.nudge = G.build(h, a, b); out.append((plain, q(ids).logits))
    change = (out[0][1] - out[0][0]).abs().mean()
    assert (out[0][0] - out[1][0]).abs().max() < 1e-3 and change > 0.05 and (out[0][1] - out[1][1]).abs().max() < 0.01 * change + 1e-3


def test_gradient(ready):
    h = ready.open(["qwen"])[0]; h.scan(texts()); W = G.Weights("words", [h], 2, 2, 0); b = h.batch([14, 15, 16])
    with torch.no_grad():
        W.b.normal_(0, 0.05)

    def loss():
        h.nudge = G.build(h, *W.shipped()); return h.kl(b).sum()
    loss().backward()
    for p in (W.a, W.b):
        g = torch.Generator().manual_seed(1); v = torch.randn(p.shape, generator=g); v = v / v.norm() + p.grad / p.grad.norm(); v = v / v.norm(); e = 5e-3; keep = p.data.clone()
        with torch.no_grad():
            p.data = keep + e * v; up = loss(); p.data = keep - e * v; down = loss(); p.data = keep
        assert abs((up - down).item() / (2 * e) / (p.grad * v).sum().item() - 1) < 0.05


@pytest.mark.parametrize("arm,hosts", [("words", ["qwen"]), ("words", ["qwen", "llama"]), ("layer", ["qwen"]), ("free", ["qwen"])])
def test_fit_then_test(ready, arm, hosts):
    G.fit(args(ready, arm, hosts, "run", lr=0.003 if len(hosts) > 1 else 0.01)); res = json.loads((ready.tmp / "run.json").read_text())
    n = len(res["loss"]) // 3; first, last = (np.mean([x[1] for x in q]) for q in (res["loss"][:n], res["loss"][-n:]))
    assert last < first and all(v > 0 for v in res["choice"].values()), res["choice"]
    G.test(SimpleNamespace(files=[str(ready.tmp / "run.pt")], hosts=["qwen", "llama"] if arm == "words" else hosts, out=str(ready.tmp / "o.json"), pass_tokens=64))
    out = json.loads((ready.tmp / "o.json").read_text())
    assert {r[0] for v in out.values() for r in v["rows"]} == set(range(6))  # the test problems and no others
    h = ready.open(["qwen"])[0]; state = torch.load(ready.tmp / "run.pt", weights_only=False); G.install(h, state)
    assert abs(G.closed(h.score("choice", 128)) - res["choice"]["qwen"]) < 0.02  # the file alone rebuilds the trained nudges
    assert out["qwen|run"]["ci95"][0] <= out["qwen|run"]["closed"] <= out["qwen|run"]["ci95"][1]


def test_lora_last(ready):
    G.fit(args(ready, "free", ["qwen"], "f")); G.fit(args(ready, "lora", ["qwen"], "l", lr=0.003))
    m = ready.open(["qwen"])[0].lm
    for x in m.modules():  # start the test from a clean host, as a new process does
        for k, c in list(x.named_children()):
            if type(c).__name__ == "RankKLinear":
                setattr(x, k, c.base)
    G.test(SimpleNamespace(files=[str(ready.tmp / "l.pt"), str(ready.tmp / "f.pt")], hosts=["qwen"], out=str(ready.tmp / "o.json"), pass_tokens=64))
    out = json.loads((ready.tmp / "o.json").read_text()); assert list(out) == ["qwen|f", "qwen|l"] and out["qwen|l"]["closed"] > 0


def test_splits_and_batches(ready):
    h = ready.open(["qwen"])[0]; s = {k: {int(h.prob[i]) for i in h.split(k)} for k in G.SPLITS}
    assert s["test"] == set(range(6)) and s["choice"] == set(range(128, 134)) and min(s["fit"]) == 192
    plan = G.batches([h], 2, 16, 0); seen = sorted(i for _, b in plan for i in b); assert seen == sorted(2 * h.split("fit"))
    for p in h.passes(h.split("fit"), 64):
        n = [int(h.idoff[i + 1] - h.idoff[i]) for i in p]; assert max(n) * len(n) <= 64


def test_depth_mix():
    for L, U in ((28, 12), (5, 12), (12, 12), (3, 1)):
        m = G.depth_mix(L, U); assert torch.allclose(m.sum(1), torch.ones(L)) and (m >= 0).all()
    assert torch.equal(G.depth_mix(12, 12), torch.eye(12))


@pytest.mark.parametrize("name", ["smol", "gpt2", "opt", "pythia"])
def test_marked_words_in_real_tokenizers(name):
    f = Path.home() / ".cache/rlvr_tmp/fwdscan" / name
    if not f.exists():
        pytest.skip("no tokenizer here")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(f); s = "Find x.\nSo $x^2 = 14.5$, therefore \\boxed{x} is odd; wait, we must check: 3 + 4 = 7."; ends = G.word_ends(s)[2:]
    ids, at, first = G.locate(tok, s, ends)
    for e, t in zip(ends, at):  # the text up to this token holds the word, the text up to the one before does not
        a, b = (tok.decode(ids[:k], skip_special_tokens=True, clean_up_tokenization_spaces=False) for k in (t + 1, t)); assert len(a) >= e > len(b)
    assert first <= at[0]
