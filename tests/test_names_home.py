"""scripts/names_home.py: the installed rule must say exactly what the trained rule says, and the verdict must count right answers in pairs."""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "scripts")]
import names_home as nh  # noqa: E402
import names_step1 as n1  # noqa: E402
from names_compile import keep_mass  # noqa: E402
from test_names_step1 import case  # noqa: E402, F401


def test_installed_rule_equals_the_trained_one(case, tmp_path):  # noqa: F811
    p, lm = case; D = n1.Data(str(p / "data"), str(p / "r")); m = n1.Rule(len(D.words), 16, 8, 0.5, torch.Generator().manual_seed(1)); torch.nn.init.normal_(m.C, 0, 0.3); torch.nn.init.normal_(m.b, 0, 0.3); m.t.data.fill_(0.2); m.eval()
    torch.save({"state": m.state_dict(), "words": D.words, "info": {"k": 16, "r": 8, "deep": False}}, tmp_path / "rule.pt"); ins = nh.Installed(str(tmp_path / "rule.pt"), str(p / "r/proj.pt"))
    L = {k: np.load(p / f"data/{k}.npy") for k in ("ids", "idoff", "off", "plen", "top", "host")}; i = 11; q = slice(L["off"][i], L["off"][i + 1]); top = torch.from_numpy(L["top"][q].astype(np.int64)); h = torch.from_numpy(L["host"][q].astype(np.float32)).log_softmax(-1)
    with torch.no_grad():
        hs = lm(torch.tensor(L["ids"][L["idoff"][i]:L["idoff"][i + 1]].astype(np.int64))[None], output_hidden_states=True).hidden_states; states = torch.stack([hs[k][0, L["plen"][i] - 1:-1] for k in ins.depths], 1)
        want = keep_mass(m(D.x[q], D.h[q], D.ci[q]), h).clamp(-3, 3); assert torch.allclose(ins.push(states, h, top), want, atol=5e-2) and want.abs().mean() > 0.2
        lg = torch.full((len(top), 3000), -40.0).scatter(-1, top, h) + 4; new = ins.change(lg, states, 2.0); lp = lg.log_softmax(-1); near = lp.topk(32, -1).indices.sort(-1).values; assert (near == top.sort(-1).values).all()
        assert torch.allclose(new.gather(-1, top), lp.gather(-1, top) + 2 * want, atol=0.15) and torch.equal(new.scatter(-1, top, 0), lp.scatter(-1, top, 0))


def test_verdict_pairs_the_problems_and_decides_as_written(tmp_path):
    g = np.random.default_rng(0)

    def put(half, gain, temps=(0.5, 0.5), first=0):
        base = g.random((512, 4)) < 0.6; rule = base | (g.random((512, 4)) < gain / 40)
        for arm, x, t in (("base", base, temps[0]), ("rule", rule, temps[1]), ("self", base, 0.5)):
            rows = [{"id": str(first + i), "samples": [{"right": int(v)} for v in r]} for i, r in enumerate(x)]; (tmp_path / f"{half}__{arm}__x1__T{t:g}.json.gz").write_bytes(gzip.compress(json.dumps(rows).encode()))
        (tmp_path / "chosen.json").write_text(json.dumps({a: {"pick": k, "size": 1.0, "temp": t} for a, k, t in (("base", 1, temps[0]), ("rule", 3, temps[1]), ("self", 2, 0.5))})); return 100 * (rule.mean() - base.mean())
    say = lambda: nh.verdict(argparse.Namespace(out=str(tmp_path)))  # noqa: E731
    d = put("judge", 12); v = say(); assert v["carrier"] == "rule" and abs(v["minus_base"]["rule"]["points"] - d) < 0.01 and v["decision"] == "go on" and v["minus_base"]["self"]["points"] == 0
    put("judge", 0.5); assert say()["decision"] == "stop"
    a = put("judge", 2); v = say(); assert 1 < a < 3 and v["decision"] == "512 more" and v["problems"] == 512
    b = put("more", 12, first=512); v = say(); assert v["problems"] == 1024 and abs(v["minus_base"]["rule"]["points"] - (a + b) / 2) < 0.01 and v["decision"] == ("go on" if (a + b) / 2 >= 3 else "stop")
    for f in tmp_path.glob("more*"):
        f.unlink()
    put("judge", 12, (0.0, 0.5)); assert say()["decision"] == "512 more"


def test_a_restart_uses_the_old_practice_scores_and_judges_base_and_the_carrier_first(tmp_path, monkeypatch):
    calls, now = [], {}

    class Params:
        def __init__(self, **k):
            self.__dict__.update(k)

    class Fake:
        def generate(self, prompts, sp):
            assert len(prompts) == len(sp); calls.append((now["arm"], now["size"], sorted({s.temperature for s in sp}), {s.seed for s in sp}, len(prompts)))
            say = lambda p, s: "yes" if int(p) % 100 < 60 + 10 * (now["arm"] == "self") + 15 * (now["arm"] == "true") - 20 * s.temperature else "no"  # noqa: E731
            return [argparse.Namespace(prompt=p, outputs=[argparse.Namespace(text=say(p, s), token_ids=[1, 2], finish_reason="stop") for _ in range(s.n)]) for p, s in zip(prompts, sp)]

    def use(llm, size, lora, lsize):
        now.update(arm="rule" if size else "base" if lora is None else lora, size=size or lsize)
    for k, v in (("vllm", {"SamplingParams": Params}), ("analyze_v2", {"grade": lambda text, gold, kind: text == gold}), ("step1_teacher_eval_audit", {"CHATML_STOP_IDS": [7]})):
        m = type(sys)(k); m.__dict__.update(v); monkeypatch.setitem(sys.modules, k, m)
    monkeypatch.setattr(nh, "engine", lambda *a, **k: Fake()); monkeypatch.setattr(nh, "check", lambda *a: None); monkeypatch.setattr(nh, "use", use)
    (tmp_path / "p.json").write_text(json.dumps([{"id": str(i), "gold": "yes", "prompt": str(i)} for i in range(128 + 512 + 511)]))
    for k in ("self", "table", "true"):
        torch.save({"lora": k}, tmp_path / f"{k}.pt")
    old = {f"{a} {s} {t}": 50 - s - t for a in ("base", "rule", "self", "table", "true") for s in ((1,) if a == "base" else (1, 2)) for t in ("0", "0.3", "0.5", "0.7", "1") for t in [float(t)]}
    old = {f"{a} {float(s):g} {float(t):g}": v for (a, s, t), v in ((k.split(), v) for k, v in old.items())} | {"rule 2 0.3": 51, "self 1 0.5": 59.2}; del old["true 2 0.5"], old["true 2 1"]
    (tmp_path / "seen.json").write_text(json.dumps(old))
    go = lambda: nh.run(argparse.Namespace(out=str(tmp_path / "o"), problems=str(tmp_path / "p.json"), rule="", proj="", memory=0.5, lora=[f"{k}={tmp_path / k}.pt" for k in ("self", "table", "true")], seen=str(tmp_path / "seen.json")))  # noqa: E731
    go(); assert calls[0] == ("true", 2.0, [0.5, 1.0], {1}, 256)  # only the two settings that were never scored
    assert [c[0] for c in calls[1:]] == ["base", "self", "rule", "table", "true"] and all(c[3] == {2} and c[4] == 1023 for c in calls[1:]) and [c[2] for c in calls[1:4]] == [[0.0], [0.5], [0.3]] and calls[3][1] == 2.0
    v = json.loads((tmp_path / "o/verdict.json").read_text()); P = np.arange(128, 128 + 1023) % 100
    assert v["problems"] == 1023 and set(v["arms"]) == {"base", "rule", "self", "table", "true"} and v["carrier"] == "self" and abs(v["arms"]["self"]["right"] - 100 * (P < 60).mean()) < 0.01 and abs(v["arms"]["base"]["right"] - 100 * (P < 60).mean()) < 0.01 and v["decision"] == "stop"
    n = len(calls); (tmp_path / "o/more__table__x1__T0.json.gz").unlink(); go(); assert len(calls) == n + 1 and calls[-1][0] == "table" and calls[-1][4] == 511  # a second start writes only what is missing
    for f in (tmp_path / "o").glob("*__t*"):
        f.unlink()
    v = nh.verdict(argparse.Namespace(out=str(tmp_path / "o"))); assert set(v["arms"]) == {"base", "rule", "self"} and v["decision"] == "stop"  # decided as soon as base and the carrier are there
