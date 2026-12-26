"""scripts/names_step1.py on a made-up case with a known answer: the shift is a planted straight-line rule of the reader's own state."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import names_step1 as n1  # noqa: E402

V, W, D, L = 3000, 100, 32, 20  # many words to read, few to push: a table cannot learn the rule by heart


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    p = tmp_path_factory.mktemp("names"); torch.manual_seed(0); g = np.random.default_rng(0)
    lm = Qwen2ForCausalLM(Qwen2Config(vocab_size=V, hidden_size=D, intermediate_size=64, num_hidden_layers=L, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)).eval(); lm.save_pretrained(p / "m")
    prompt = np.sort(np.concatenate([g.choice(128, 25, False), 128 + g.choice(64, 15, False), 192 + g.choice(832, 160, False)]))
    ids, plen, off, top, host, shift = [], [], [0], [], [], []; A = torch.randn(D, W) * 0.25
    for _ in prompt:
        a, n = int(g.integers(4, 9)), int(g.integers(30, 70)); x = g.integers(0, V, a + n); ids.append(x); plen.append(a); off.append(off[-1] + n)
        with torch.no_grad():
            h = lm(torch.tensor(x)[None], output_hidden_states=True).hidden_states[round(L * 0.75)][0, a - 1:a - 1 + n]
        t = np.stack([g.choice(W, 32, False) for _ in range(n)]); lp = np.sort(g.normal(0, 1.5, (n, 32)), 1)[:, ::-1]; lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
        z = (h - h.mean(0)) @ A; top.append(t); host.append(lp); shift.append(np.clip(np.take_along_axis(z.numpy(), t, 1), -3, 3))
    d = p / "data"; d.mkdir(); s = lambda k, v: np.save(d / f"{k}.npy", v)  # noqa: E731
    s("ids", np.concatenate(ids).astype(np.int32)); s("idoff", np.cumsum([0] + [len(x) for x in ids])); s("off", np.array(off)); s("plen", np.array(plen)); s("prompt", prompt)
    s("top", np.concatenate(top).astype(np.int32)); s("host", np.concatenate(host).astype(np.float16)); s("shift", np.round(np.concatenate(shift) * 256).astype(np.int16))
    n1.read(argparse.Namespace(repo=str(p / "m"), data=str(d), out=str(p / "r"), pass_tokens=300, cov_every=1, proj=None))
    return p, lm


def test_states_are_those_of_an_unpadded_pass(case):
    p, lm = case; x = np.load(p / "r/x.npy"); z = torch.load(p / "r/proj.pt"); f = {k: np.load(p / f"data/{k}.npy") for k in ("ids", "idoff", "off", "plen")}
    assert z["depths"] == [9, 15, 19]
    for i in (0, 7, 199):
        with torch.no_grad():
            h = lm(torch.tensor(f["ids"][f["idoff"][i]:f["idoff"][i + 1]].astype(np.int64))[None], output_hidden_states=True).hidden_states
        for q, k in enumerate(z["depths"]):
            want = (h[k][0, f["plen"][i] - 1:-1] - z["mu"][q]) @ z["P"][q]; assert np.allclose(want.numpy(), x[f["off"][i]:f["off"][i + 1], q], atol=2e-2)
    fit = n1.Data(str(p / "data")).rows["fit"].numpy(); w = torch.from_numpy(x[fit].astype(np.float32)); assert np.allclose(w.mean(0), 0, atol=1e-2)
    assert np.allclose((w[:, 1].T @ w[:, 1] / len(w)).numpy(), np.eye(D), atol=2e-2)
    n1.read(argparse.Namespace(repo=str(p / "m"), data=str(p / "data"), out=str(p / "r2"), pass_tokens=300, cov_every=1, proj=str(p / "r/proj.pt"))); y, z2 = np.load(p / "r2/x.npy"), torch.load(p / "r2/proj.pt")
    assert np.allclose(x, y, atol=1e-3) and all(torch.equal(u, v) for k in ("mu", "P") for u, v in zip(z[k], z2[k]))  # a second reading in the saved axes


def test_the_planted_rule_is_found_and_the_controls_fail(case, monkeypatch):
    p, _ = case; out = p / "out"; monkeypatch.setattr(n1, "GRID", {"k": (32,), "r": (32,), "lr": (2e-2,), "drop": (0.0,)}); monkeypatch.setattr(n1, "BATCH", 256); monkeypatch.setattr(n1, "EPOCHS", 15)
    n1.fit(argparse.Namespace(data=str(p / "data"), reader=str(p / "r"), out=str(out), name="rule", extras=True)); n1.tables(argparse.Namespace(data=str(p / "data"), out=str(out)))
    D_ = n1.Data(str(p / "data")); te = D_.rows["test"]; z = np.load(out / "rule_0.npz")
    assert set(z["problems"]) == set(D_.prompt[D_.prompt < 128]) and np.isclose(z["before"].sum(), D_.kl0[te].sum().item(), rtol=1e-4)
    for s in range(3):  # a stand-in for the network
        np.savez(out / f"net_{s}.npz", left=z["before"] * 0.9, before=z["before"], answers=z["answers"], problems=z["problems"])
    v = n1.verdict(argparse.Namespace(out=str(out))); r = {k: a["closed"] for k, a in v["arms"].items()}
    assert r["rule"] > 60 and r["ruledeep"] > 30 and r["ruleshuffled"] < 5 and r["table2"] < 40 and abs(r["net"] - 10) < 1e-6 and v["PASS"]
    for s in range(3):
        np.savez(out / f"net_{s}.npz", left=np.load(out / f"rule_{s}.npz")["left"] * 1.001, before=z["before"], answers=z["answers"], problems=z["problems"])
    assert not n1.verdict(argparse.Namespace(out=str(out)))["PASS"]  # less than 2 points above the network
    assert json.loads((out / "verdict.json").read_text())["checks"]["above the table"]


def test_tables_match_the_target_and_find_a_shift_that_depends_on_the_last_word(case, monkeypatch, tmp_path):
    p, _ = case; D_ = n1.Data(str(p / "data")); f = D_.rows["fit"]; B = V + 1; ids, z = np.load(p / "data/ids.npy"), {k: np.load(p / f"data/{k}.npy") for k in ("idoff", "plen", "off")}
    i = int(D_.rows["test"][5]); a = int(D_.ans[i]); j = z["idoff"][a] + z["plen"][a] + i - z["off"][a]; assert int(D_.l1[i]) == ids[j - 1] and int(D_.l2[i]) == ids[j - 2]
    word = n1.Level(D_, torch.zeros_like(D_.l1), B); g, push = torch.zeros(len(word.key), dtype=torch.float64), 0.1 * D_.h[f]
    for _ in range(300):
        g = word.step(g, push, 0.0)
    now = (D_.h[f] + push + g[word.j].view_as(push).float()).softmax(-1)
    for w in (0, 17, 99):  # the best number for a word gives it its target probability; slow count over all places
        m = D_.top[f] == w; assert abs((now[m].sum() / D_.q[f].exp()[m].sum()).item() - 1) < 1e-3
    monkeypatch.setattr(n1, "LAMS", (0.01, 1)); monkeypatch.setattr(n1, "TEMPS", (0, 0.1)); last = D_.l1 % 5; A = torch.randn(5, W, generator=torch.Generator().manual_seed(1)); D_.l1, D_.l2 = last, torch.zeros_like(last)
    D_.d = A[last[:, None], D_.top]; D_.q = (D_.h + D_.d).log_softmax(-1); D_.kl0 = (D_.q.exp() * (D_.q - D_.h)).sum(-1); monkeypatch.setattr(n1, "Data", lambda *_: D_)
    n1.tables(argparse.Namespace(data="", out=str(tmp_path))); c = {k: 1 - np.load(tmp_path / f"{k}_0.npz")["left"].sum() / np.load(tmp_path / f"{k}_0.npz")["before"].sum() for k in ("temperature", "word", "table1", "table2")}
    assert c["temperature"] < 0.1 and c["word"] < 0.5 and c["table1"] > 0.95 and c["table2"] > 0.95
    assert D_.kl(D_.d[f], f).abs().max() < 1e-5


def test_curve_uses_nested_shares_of_the_fit_problems_and_never_the_test_ones(case, monkeypatch, tmp_path):
    import names_curve as nc

    p, _ = case; D_ = n1.Data(str(p / "data"), str(p / "r")); pr = torch.from_numpy(D_.prompt)[D_.ans]; whole = D_.rows["fit"]
    half, quarter, other = nc.subset(D_, 1 / 2, 0), nc.subset(D_, 1 / 4, 0), nc.subset(D_, 1 / 2, 1)
    assert len(pr[half].unique()) == 80 and len(pr[quarter].unique()) == 40 and set(quarter.tolist()) < set(half.tolist()) < set(whole.tolist()) and set(half.tolist()) != set(other.tolist())
    seen, kl = [], n1.Data.kl; monkeypatch.setattr(n1.Data, "kl", lambda self, push, i: (seen.append(i), kl(self, push, i))[1])
    monkeypatch.setattr(n1, "BATCH", 256); monkeypatch.setattr(n1, "EPOCHS", 8); monkeypatch.setattr(nc, "GRID", {"k": (32,), "r": (32,), "lr": (2e-2,), "drop": (0.0,)})
    monkeypatch.setattr(nc, "SIZES", (1, 1 / 4)); monkeypatch.setattr(n1, "LAMS", (1,)); monkeypatch.setattr(n1, "TEMPS", (0,)); monkeypatch.setattr(n1, "ROUNDS", (5, 3, 2))
    monkeypatch.setattr(sys, "argv", ["x", str(p / "data"), str(p / "r"), str(tmp_path / "c.json")]); nc.main(); r = json.loads((tmp_path / "c.json").read_text())
    assert not (pr[torch.cat(seen)] < 128).any()
    m = lambda a, s: np.mean([x["choice"] for x in r if x["arm"] == a and x["share"] == s])  # noqa: E731
    assert len(r) == 3 + 1 + 6 + 2 and m("rule", 0.25) > 60 and m("table", 1) > m("table", 0.25) + 3 and all(abs(x["of"] - r[-1]["of"]) <= 0.1 * r[-1]["of"] for x in r if x["arm"] == "rule")
