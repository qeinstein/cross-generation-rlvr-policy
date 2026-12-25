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
    n1.read(argparse.Namespace(repo=str(p / "m"), data=str(d), out=str(p / "r"), pass_tokens=300, cov_every=1))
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


def test_the_table_equals_a_slow_count(case):
    p, _ = case; D_ = n1.Data(str(p / "data")); f = {k: np.load(p / f"data/{k}.npy") for k in ("ids", "idoff", "plen", "off", "top", "host", "shift", "prompt")}; te = D_.rows["test"][3:6]; got = n1.counts(D_)(te, 3.0, 3)
    rec = []  # answer by answer, the slow way
    for i in range(len(f["plen"])):
        if f["prompt"][i] >= 192:
            x = f["ids"][f["idoff"][i]:f["idoff"][i + 1]]
            for j in range(f["off"][i + 1] - f["off"][i]):
                t = f["off"][i] + j; h = f["host"][t].astype(np.float64); h = np.exp(h - np.log(np.exp(h).sum())); d = f["shift"][t] / 256; rec.append((x[f["plen"][i] + j - 1], x[f["plen"][i] + j - 2], f["top"][t], np.sqrt(h), d - (h * d).sum()))
    for r, t in enumerate(te.tolist()):
        a = int(np.searchsorted(f["off"], t, side="right")) - 1; x = f["ids"][f["idoff"][a]:]; j = t - f["off"][a] + f["plen"][a]; l1, l2 = x[j - 1], x[j - 2]
        for k in (0, 9, 31):
            w, v = f["top"][t, k], 0.0
            for same in (lambda q: True, lambda q: q[0] == l1, lambda q: q[0] == l1 and q[1] == l2):
                n = s = 0.0
                for q in rec:
                    if same(q):
                        m = q[2] == w; n += q[3][m].sum(); s += (q[3] * q[4])[m].sum()
                v = (s + 3 * v) / (n + 3)
            assert abs(v - got[r, k].item()) < 1e-4
    assert D_.kl(D_.d[te], te).abs().max() < 1e-5 and torch.allclose(D_.kl(torch.zeros_like(D_.h[te]), te), D_.kl0[te], atol=1e-6)
