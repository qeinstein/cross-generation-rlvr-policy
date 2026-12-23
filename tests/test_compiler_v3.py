"""The wider token set, the other losses and the token weights of compiler v3, against plain slow versions."""

import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from test_compile_v2 import VOCAB, cv, pair, run  # noqa: E402, F401
from src.compiler import offline_compiler as oc  # noqa: E402


def test_logits_and_log_z_match_autograd():
    torch.manual_seed(0)
    w, h = torch.randn(50, 12, dtype=torch.double), torch.randn(9, 12, dtype=torch.double)
    idx = torch.randint(0, 50, (9, 6))
    grads = []
    for slow in (True, False):
        x = h.clone().requires_grad_()
        if slow:
            lg = x @ w.T
            top, lz = lg.gather(-1, idx), torch.logsumexp(lg, -1)
        else:
            top, lz = oc._TopLogitsAndLogZ.apply(x, idx, w, None, 4)
        p = (top - lz[:, None]).exp()
        loss = (p * torch.arange(6)).sum() + (1 - 0.1 * p.sum(-1)).log().sum()
        loss.backward()
        grads.append((float(loss), x.grad))
    assert grads[0][0] == pytest.approx(grads[1][0], rel=1e-5) and torch.allclose(grads[0][1], grads[1][1], rtol=1e-4, atol=1e-6)


def dense(path, q):
    m = transformers.AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.bfloat16)
    with torch.inference_mode():
        return torch.log_softmax(m(q["ids"][None]).logits[0, q["p_len"] - 1:-1].float(), -1)


def test_union_targets_equal_a_dense_calculation(pair, monkeypatch):
    out = pair / "out" / "7b_1.7b"
    monkeypatch.setattr(cv.audit, "CHATML_STOP_IDS", [5, 7])
    monkeypatch.setattr(cv, "UNION", (6, 4))
    run(monkeypatch, "--arm", "port", "--name", "u", "--epochs", "3", "--lr", "0.003", "--reshuffle", "--support", "union", "--clip", "2")
    fit = json.loads((out / "u_s42.json").read_text())["fit"]
    assert fit["last_kl"] < fit["kl_init"]
    seqs = torch.load(out / "cache_shift_union_s42_m64_k16.pt", weights_only=False)
    targets, kls = cv.union_targets(seqs, 2.0), []
    for q, t in zip(seqs[:4], targets):
        stu, rl, base = (dense(pair / r, q) for r in ("student", "rl", "base"))
        for pos in range(q["g_len"]):
            want = set(stu[pos].topk(6).indices.tolist()) | set(rl[pos].topk(4).indices.tolist()) | {5, 7}
            keep = q["lp_m2"][pos] > -1e3
            ids = q["top_idx"][pos][keep].tolist()
            assert len(ids) == len(set(ids)) == len(want) and (set(ids) == want or VOCAB < 20 or len(set(ids) ^ want) <= 2)  # bf16 ties
            shift = torch.zeros(VOCAB)
            shift[ids] = (rl[pos] - base[pos])[ids].clamp(-2, 2)
            p = torch.softmax(stu[pos] + shift, -1)
            assert torch.allclose(t[pos, :-1][keep], p[ids], atol=0.01) and float(t[pos, :-1][~keep].sum()) == 0
            assert float(t[pos, -1]) == pytest.approx(1 - float(p[ids].sum()), abs=0.01)
    init = torch.cat([oc.token_kl(q, t) for q, t in zip(seqs, targets)]).mean()
    assert fit["kl_init"] == pytest.approx(float(init), rel=0.05)  # the trainer's real probabilities agree with the cache


@pytest.mark.parametrize("extra", [("--loss", "reverse"), ("--loss", "mix"), ("--weight-power", "0.5"),
                                   ("--loss", "mix", "--weight-power", "0.5", "--support", "union")])
def test_other_losses_learn_and_need_a_learning_rate(pair, monkeypatch, extra):
    args = ("--arm", "port", "--name", "x", "--epochs", "3", "--reshuffle", *extra)
    with pytest.raises(SystemExit, match="explicit --lr"):
        run(monkeypatch, *args)
    run(monkeypatch, *args, "--lr", "0.003")
    fit = json.loads((pair / "out" / "7b_1.7b" / "x_s42.json").read_text())["fit"]
    assert 0 < fit["last_kl"] < fit["kl_init"]


def test_switches_can_be_added_to_a_chosen_build(pair, monkeypatch):
    out = pair / "out" / "7b_1.7b"
    run(monkeypatch, "--arm", "port", "--name", "a", "--epochs", "4", "--lr", "0.002", "--reshuffle", "--clean")
    run(monkeypatch, "--arm", "port", "--name", "b", "--like", "a", "--loss", "mix", "--epochs", "2")
    c = json.loads((out / "b_s42.json").read_text())["config"]
    assert (c["epochs"], c["lr"], c["reshuffle"], c["clean"], c["loss"], c["support"]) == (2, 0.002, True, True, "mix", "top")
    run(monkeypatch, "--arm", "dpo", "--name", "d", "--epochs", "1", "--length-normalize", "--beta", "2")
    assert json.loads((out / "d_s42.json").read_text())["fit"]["length_normalize"]
    with pytest.raises(SystemExit):
        run(monkeypatch, "--arm", "sft", "--name", "s", "--loss", "mix")
