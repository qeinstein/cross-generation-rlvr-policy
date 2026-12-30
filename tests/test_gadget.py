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
    return SimpleNamespace(**dict(arm=arm, hosts=hosts, texts=r.texts, lr=0.01, out=str(r.tmp / out), rank=2, depths=2, epochs=3, seed=0, steps=0, pass_tokens=256) | kw)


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
    G.test(SimpleNamespace(files=[str(ready.tmp / "run.pt")], hosts=["qwen", "llama"] if arm == "words" else hosts, out=str(ready.tmp / "o.json"), pass_tokens=64, shuffles=2, steady=True))
    out = json.loads((ready.tmp / "o.json").read_text())
    if arm != "free":  # a file whose words are shuffled closes little at any size, and its add vectors keep their real length
        fake = [v["closed"] for k, v in out.items() if k.startswith("qwen|run|shuffle")]
        assert len(fake) == 6 and max(fake) < 0.5 * out["qwen|run"]["closed"], (fake, out["qwen|run"]["closed"])
    assert {r[0] for v in out.values() for r in v["rows"]} == set(range(6))  # the test problems and no others
    h = ready.open(["qwen"])[0]; state = torch.load(ready.tmp / "run.pt", weights_only=False); G.install(h, state)
    assert abs(G.closed(h.score("choice", 128)) - res["choice"]["qwen"]) < 0.02  # the file alone rebuilds the trained nudges
    assert out["qwen|run"]["ci95"][0] <= out["qwen|run"]["closed"] <= out["qwen|run"]["ci95"][1]


def test_lora_and_nudges_on_one_host(ready):
    G.fit(args(ready, "free", ["qwen"], "f")); G.fit(args(ready, "lora", ["qwen"], "l", lr=0.003))
    assert not any(type(x).__name__ == "RankKLinear" for x in ready.open(["qwen"])[0].lm.modules())  # fit leaves a clean host
    G.test(SimpleNamespace(files=[str(ready.tmp / "l.pt"), str(ready.tmp / "f.pt")], hosts=["qwen"], out=str(ready.tmp / "o.json"), pass_tokens=64, shuffles=0, steady=False))
    out = json.loads((ready.tmp / "o.json").read_text()); assert set(out) == {"qwen|f", "qwen|l"} and out["qwen|l"]["closed"] > 0


def test_head_against_autograd():
    """TopLogZ gives the log-probs and gradients of the plain formula, with a bias and a logit scale."""
    g = torch.Generator().manual_seed(0); h, W, bias = torch.randn(50, 32, generator=g).double(), torch.randn(V, 32, generator=g).double(), torch.randn(V, generator=g).double()
    top, w = torch.randint(0, V, (50, 32), generator=g), torch.randn(50, 32, generator=g); out = []
    for fast in (True, False):
        x = h.float().requires_grad_()
        if fast:
            lt, lz = G.TopLogZ.apply(x, top, W.float(), bias.float(), 0.5, 7)
        else:
            lg = (x @ W.float().T + bias.float()) * 0.5; lt, lz = lg.gather(-1, top), lg.logsumexp(-1)
        ((lt * w).sum() + (lz * w[:, 0]).sum()).backward(); out.append((lt.detach(), lz.detach(), x.grad))
    for a, b in zip(*out):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-4)


def test_serve_is_the_same_as_separate_runs(ready, monkeypatch, capsys):
    """Fits in one process, scans and bases shared and a broken one in between, write the same files as fits on their own."""
    import io

    def words(arm, out, lr, hosts=("qwen",)):
        return ["fit", "--arm", arm, "--hosts", *hosts, "--texts", ready.texts, "--lr", str(lr), "--out", str(ready.tmp / out), "--rank", "2", "--depths", "2", "--pass-tokens", "256", "--epochs", "1"]
    jobs = [("words", 0.01), ("layer", 0.01), ("lora", 0.003), ("words", 0.003), ("free", 0.01)]
    for i, (arm, lr) in enumerate(jobs):
        h = ready.open(["qwen"])[0]; h.scans, h.bases = {}, {}; a = G.parser().parse_args(words(arm, f"one{i}", lr)); a.run(a)
    h.scans, h.bases = {}, {}; lines = [words(arm, f"many{i}", lr) for i, (arm, lr) in enumerate(jobs)]; lines.insert(1, ["fit", "--arm", "nonsense"])
    monkeypatch.setattr("sys.stdin", io.StringIO("\n".join(map(json.dumps, lines)) + "\n")); capsys.readouterr(); G.serve(None); G.OPEN = None
    assert [x for x in capsys.readouterr().out.splitlines() if x.startswith("SERVED")] == ["SERVED 0", "SERVED 1"] + ["SERVED 0"] * 4
    for i, (arm, _) in enumerate(jobs):
        x, y = (torch.load(ready.tmp / f"{k}{i}.pt", weights_only=False) for k in ("one", "many"))
        if arm == "lora":
            assert all(torch.equal(p, q) for k in x["lora"] for p, q in zip(x["lora"][k], y["lora"][k]))
        else:
            assert torch.equal(x["a"], y["a"]) and torch.equal(x["b"], y["b"])


def test_words_that_move_no_host_get_no_weight(ready):
    """80 marked words in a host of width 32: at least 48 mixes of words are invisible there and must not be shipped."""
    G.fit(args(ready, "layer", ["qwen"], "w", epochs=1)); h = ready.open(["qwen"])[0]; h.scan(json.loads(Path(ready.texts).read_text()))
    f = torch.load(ready.tmp / "w.pt", weights_only=False)
    for l in range(3):
        seen = torch.linalg.svd(h.EB[l].double(), full_matrices=False); Q = seen.U[:, seen.S > 1e-4 * seen.S[0]]
        for x in (f["a"][l].double(), f["b"][l].double()):
            assert (x - x @ Q @ Q.T).norm() < 0.02 * x.norm()


def test_two_families_count_alike(ready):
    """Every step holds one batch of each host, in the order the host gets alone; the plain KL is the one the scores use."""
    q, l = ready.open(["qwen", "llama"]); two, one = G.batches([q, l], 2, 16, 0), G.batches([q], 2, 16, 0)
    assert [s[0] for s in two] == [s[0] for s in one] and all(len(s) == 2 for s in two)
    rows = q.score("choice", 64); assert abs(q.plain("choice") - sum(r[2] for r in rows) / sum(r[3] for r in rows)) < 1e-5


def test_shuffled_lengths(ready):
    h = ready.open(["qwen"])[0]; s = {"arm": "words", "texts": texts(), "a": torch.randn(2, 2, 80), "b": torch.randn(2, 2, 80)}
    G.install(h, s); real = h.nudge[2]; G.install(h, s, 1, 0.5); assert torch.allclose(h.nudge[2].norm(dim=-1), real.norm(dim=-1) / 2, rtol=1e-4) and not torch.allclose(h.nudge[2] * 2, real, rtol=0.1)


def test_bf16_agrees(ready):
    """The GPU runs in bf16: the plain host must score about 0 there, and the gradient must point the same way as in fp32."""
    h = ready.open(["qwen"])[0]; h.scan(texts()); W = G.Weights("words", [h], 2, 2, 0); b = h.batch([14, 15, 16]); g = []
    with torch.no_grad():
        W.b.normal_(0, 1)
    for t in (torch.float32, torch.bfloat16):
        h.lm.to(t); W.zero_grad(); h.nudge = G.build(h, *W.shipped()); h.kl(b).sum().backward(); g.append(torch.cat([W.a.grad.flatten(), W.b.grad.flatten()]))
    h.nudge = None; noise = G.closed(h.score("choice", 64)); h.lm.float()
    assert torch.cosine_similarity(*g, 0) > 0.99 and abs(noise) < 3, noise


WRAP = """
import sys; sys.path[:0] = [{tests!r}]
from pathlib import Path
import test_gadget as T, gadget as G
real = G.Host
def small(specs):
    out = []
    for s in specs:
        if G.OPEN is not None and s in G.OPEN: h = G.OPEN[s]
        else:
            f = Path({tmp!r}) / "qwen0"
            if not f.exists(): T.write_data(f, T.model("qwen"), n=60)
            h = T.host("qwen", Path({tmp!r}))
            if G.OPEN is not None: G.OPEN[s] = h
        h.data(); out.append(h)
    return out
G.open_hosts = small; real_fit = G.fit
def fit(a):
    a.rank, a.depths, a.pass_tokens = 2, 2, 256
    flag = Path({tmp!r}) / "broke"
    if a.arm == "words" and a.lr == 0.001 and not flag.exists(): flag.write_text(""); import os; os._exit(9)
    real_fit(a)
G.fit = fit; G.main()
"""


def test_queue_from_grid_to_verdict(tmp_path):
    """The real fits on a tiny host through the real queue, with one process that dies on the way."""
    import os
    import subprocess

    (tmp_path / "w.py").write_text(WRAP.format(tests=str(ROOT / "tests"), tmp=str(tmp_path))); (tmp_path / "t.json").write_text(json.dumps(texts())); t = str(tmp_path / "t.json")
    env = os.environ | {"GADGET_CMD": f"{sys.executable} {tmp_path / 'w.py'}", "OMP_NUM_THREADS": "1"}; q = str(ROOT / "scripts/gadget_step1.py"); o = str(tmp_path / "o")
    r = subprocess.run([sys.executable, q, "run", "x=y", "--texts", t, t, "--out", o, "--gpus", "2", "--arms", "lora", "words"], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "broke: words_lr0.001_s0 attempt 1" in r.stdout and "failed runs: []" in r.stdout and "NOISE" in r.stdout, r.stdout + r.stderr
    r = subprocess.run([sys.executable, q, "verdict", o, "--out", str(tmp_path / "v.json")], capture_output=True, text=True); assert r.returncode == 0, r.stderr
    v = json.loads((tmp_path / "v.json").read_text()); assert all(len(x["per_seed"]) == 3 for x in v["arms"].values()) and len(v["checks"]["shuffled"]["all"]) == 9
    c = v["checks"]["words_against_the_old_adapter"]; assert c["ci95"][0] <= c["percent"] <= c["ci95"][1] and abs(c["percent"] - 100 * v["arms"]["words"]["closed"] / v["arms"]["lora"]["closed"]) < 0.5
    tried = json.loads((tmp_path / "o/choice.json").read_text())["lora"]["tried"]; assert len(tried) >= 4 and {f"lora_lr{float(k):g}_s0.pt" for k in tried} <= {f.name for f in (tmp_path / "o/runs").iterdir()}


WRAP2 = """
import sys; sys.path[:0] = [{tests!r}]
from pathlib import Path
import test_gadget as T, gadget as G
def small(specs):
    out = []
    for s in specs:
        if G.OPEN is not None and s in G.OPEN: h = G.OPEN[s]
        else:
            kind = s.split("=")[0]; seed = 1 if "old" in s else 0
            kw = dict(seed=seed) if kind == "qwen" else dict(d=48, L=5, seed=seed)
            f = Path({tmp!r}) / (kind + str(seed))
            if not f.exists(): T.write_data(f, T.model(kind, **kw), n=60)
            h = T.host(kind, Path({tmp!r}), tok=2 if kind == "qwen" else 3, **kw)
            if G.OPEN is not None: G.OPEN[s] = h
        h.data(); out.append(h)
    return out
G.open_hosts = small; real_fit = G.fit
def fit(a):
    a.rank, a.depths = 2, 2; real_fit(a)
G.fit = fit; G.main()
"""


def test_several_families_from_grid_to_verdict(tmp_path):
    """Step 2 on tiny hosts: joint runs on a pair of cards, one-host runs side by side, every file scored where the rules say."""
    import os
    import subprocess

    (tmp_path / "w.py").write_text(WRAP2.format(tests=str(ROOT / "tests"), tmp=str(tmp_path))); (tmp_path / "t.json").write_text(json.dumps(texts())); w = [sys.executable, str(tmp_path / "w.py")]
    env = os.environ | {"GADGET_CMD": " ".join(w), "OMP_NUM_THREADS": "1"}; q = str(ROOT / "scripts/gadget_step2.py"); o = tmp_path / "o"
    assert subprocess.run([*w, "prepare", "qwen=a", "llama=b", "llama=old", "--pass-tokens", "256"], env=env, capture_output=True).returncode == 0
    r = subprocess.run([sys.executable, q, "run", "--practice", "qwen=a", "llama=b", "--unseen", "llama=old", "--texts", str(tmp_path / "t.json"),
                        "--out", str(o), "--cards", "4", "--pass-tokens", "256", "--wide-tokens", "256"], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "failed runs: []" in r.stdout and "FAILED" not in r.stdout, r.stdout + r.stderr
    before = json.loads((o / "choice.json").read_text()); times = {f: f.stat().st_mtime_ns for f in (o / "runs").glob("*.json")}; lost = [o / "runs/own_1_lr0.0003_s2.json", o / "runs/test_practice_0.json"]; [f.unlink() for f in lost]
    again = subprocess.run(r.args, env=env, capture_output=True, text=True); assert again.returncode == 0 and json.loads((o / "choice.json").read_text()) == before, again.stdout + again.stderr  # paused and started again
    assert {f for f, t in times.items() if f.stat().st_mtime_ns != t} == set(lost)
    got = json.loads((o / "choice.json").read_text()); assert set(got) == {"joint", "own_unseen", "own_0", "own_1"} and [h.split("@")[1] for h in got["joint"]["hosts"]] == ["cuda:0", "cuda:1"]
    run = json.loads((o / "runs" / f"joint_lr{got['joint']['best']:g}_s0.json").read_text()); assert set(run["choice"]) == {"qwen", "llama"}  # the unseen host is nowhere in it
    t = json.loads((o / "runs/test_unseen_shuffled.json").read_text()); assert len(t) == 11
    assert {k: len(json.loads((o / f"runs/test_{k}.json").read_text())) for k in ("unseen", "unseen_one_family", "practice_0", "practice_1")} == {"unseen": 10, "unseen_one_family": 12, "practice_0": 12, "practice_1": 12}
    r = subprocess.run([sys.executable, q, "verdict", str(o), "--out", str(tmp_path / "v.json")], capture_output=True, text=True); assert r.returncode == 0, r.stderr
    c = json.loads((tmp_path / "v.json").read_text()); assert set(c["checks"]) == {"unseen", "better_than_one_family", "better_than_always_on", "practice", "shuffled"} and {"only_qwen", "only_llama"} <= set(c["closed"]["llama"])


def test_step2_verdict(tmp_path):
    """Known numbers in, the right ratios and passes out."""
    import subprocess

    runs = tmp_path / "o/runs"; runs.mkdir(parents=True)
    def file(name, host, share):
        return {f"{host}|{name}": {"host": host, "file": name, "arm": "words", "closed": share, "kl_plain": 0.1, "rows": [(p, (1 - share / 100) * (1 + p % 3), 1.0 * (1 + p % 3), 10) for p in range(40)]}}
    def write(name, *f):
        (runs / f"test_{name}.json").write_text(json.dumps({k: v for x in f for k, v in x.items()}))
    def three(name, h, v, still):
        return [file(f"{name}_lr0.0003_s{s}{e}", h, x) for s in range(3) for e, x in (("", v), ("|steady", still))]
    j = three("joint", "new/x", 18, 6); write("unseen", *three("own_unseen", "new/x", 30, 9), *j[2:]); write("unseen_shuffled", *j[:2], *[file(f"joint_lr0.0003_s0|shuffle{n}x{z:g}", "new/x", -2.0) for n in range(3) for z in (1, 0.5, 0.25)])
    write("unseen_one_family", *three("own_0", "new/x", 3, 40), *three("own_1", "new/x", 5, 1))
    write("practice_0", *three("joint", "a/a", 12, 1), *three("own_0", "a/a", 24, 1)); write("practice_1", *three("joint", "b/b", 21, 1), *three("own_1", "b/b", 28, 1))
    (tmp_path / "o/choice.json").write_text(json.dumps({"joint": {"hosts": ["a/a=q@cuda:0", "b/b=r@cuda:1"]}, "own_unseen": {"hosts": ["new/x=s"]}})); (tmp_path / "o/join.json").write_text('{"new/x": {"no_shift_percent": 8.5}}')
    ask = [sys.executable, str(ROOT / "scripts/gadget_step2.py"), "verdict", str(tmp_path / "o"), "--out", str(tmp_path / "v.json")]
    r = subprocess.run(ask, capture_output=True, text=True); assert r.returncode == 0, r.stderr
    v = json.loads((tmp_path / "v.json").read_text()); c = v["checks"]; assert v["data"]["new/x"]["no_shift_percent"] == 8.5
    assert c["unseen"]["percent"] == 60 and c["unseen"]["pass"] and c["practice"]["each"] == {"a/a": 50.0, "b/b": 75.0} and c["practice"]["percent"] == 62.5 and not c["practice"]["pass"] and c["shuffled"]["pass"]
    assert (c["better_than_one_family"]["against"], c["better_than_one_family"]["points"]) == ("only_b/b", 13) and c["better_than_always_on"]["points"] == 12 and c["better_than_always_on"]["pass"] and c["better_than_always_on"]["it_reaches_percent_of_joint"] == 33.3
    write("unseen", *three("own_unseen", "new/x", -9, -9), *three("joint", "new/x", -6, -7)[2:]); write("unseen_shuffled", *three("joint", "new/x", -6, -7)[:2], *[file(f"joint_lr0.0003_s0|shuffle{n}x{z:g}", "new/x", -8.0) for n in range(3) for z in (1, 0.5, 0.25)])
    assert subprocess.run(ask, capture_output=True).returncode == 0 and not json.loads((tmp_path / "v.json").read_text())["checks"]["unseen"]["pass"]  # both files harm the host: 67% of nothing
    write("unseen_shuffled", *three("joint", "new/x", 18, 6)[:2]); r = subprocess.run(ask, capture_output=True, text=True); assert r.returncode != 0 and "shuffles" in r.stderr
    (runs / "test_practice_1.json").unlink(); r = subprocess.run(ask, capture_output=True, text=True); assert r.returncode != 0 and "b/b|joint" in r.stderr


def test_signal_size_comes_from_the_unmarked_texts(ready):
    """With extra texts the signal has size 1 there, and the directions themselves stay as they were."""
    t = texts(); r = np.random.default_rng(9); more = [{"text": " ".join(r.choice(["the", "sum", "x=2", "is", "prime,", "so"], 60)), "ends": []} for _ in range(3)]
    h = ready.open(["qwen"])[0]; h.scan(t); a, b = torch.randn(2, 2, 80), torch.randn(2, 2, 80); m0, A0, B0 = G.build(h, a, b)
    h.scan(t + more); m, A, B = G.build(h, a, b); assert torch.equal(m, m0) and torch.equal(B, B0) and torch.allclose(torch.cosine_similarity(A, A0, -1), torch.ones(3, 2), atol=1e-4)
    H = []
    for x in more:
        ids, at, first = G.locate(h.tok, x["text"], x["ends"]); assert at == []; h.seen = []; h.hidden(torch.tensor([ids])); H.append(h.seen[2][0, first:]); h.seen = None
    s = ((torch.cat(H) - m[2]) @ A[2].T).pow(2).mean(0).sqrt(); assert torch.allclose(s, torch.ones(2), atol=1e-3)


def test_always_on_is_the_average_signal(ready):
    """By hand: the mean clamped signal over the answer places of the choice problems, and then a push that no longer depends on the text."""
    h = ready.open(["qwen"])[0]; h.scan(texts()); nudge = G.build(h, torch.randn(2, 2, 80), torch.randn(2, 2, 80) * 0.05); mean, A, B = (t[0] for t in nudge)

    def after_block_0(ids, steady=None):
        """Plain and nudged state after block 0."""
        out = []; hook = h.blocks[1].register_forward_pre_hook(lambda m, a, k: out.append(a[0] if a else k["hidden_states"]), with_kwargs=True); h.steady = steady
        for n in (None, nudge):
            h.nudge = n; h.hidden(ids)
        hook.remove(); h.steady = None; return out
    h.nudge = nudge; got = G.always_on(h); assert got.shape == (3, 2) and h.gates is None
    with torch.no_grad():
        s = [((after_block_0(h.batch([i])["ids"])[0][0, int(h.plen[i]) - 1:-1] - mean) @ A.T).clamp(-G.GATE, G.GATE) for i in h.split("choice")]
        assert torch.allclose(got[0], torch.cat(s).mean(0), atol=1e-4) and sum(map(len, s)) == sum(int(h.off[i + 1] - h.off[i]) for i in h.split("choice"))
        plain, pushed = after_block_0(h.batch([20])["ids"], got)
    assert torch.allclose(pushed - plain, (got[0] @ B).expand_as(plain), atol=1e-4)


def test_splits_and_batches(ready):
    h = ready.open(["qwen"])[0]; s = {k: {int(h.prob[i]) for i in h.split(k)} for k in G.SPLITS}
    assert s["test"] == set(range(6)) and s["choice"] == set(range(128, 134)) and min(s["fit"]) == 192
    plan = G.batches([h], 2, 16, 0); seen = sorted(i for now in plan for _, b in now for i in b); assert seen == sorted(2 * h.split("fit"))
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
