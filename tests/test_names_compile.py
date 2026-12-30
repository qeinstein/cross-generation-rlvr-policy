"""scripts/names_compile.py on the made-up case of test_names_step1.py."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "scripts")]
import names_compile as nm  # noqa: E402
import names_step1 as n1  # noqa: E402
from test_names_step1 import case  # noqa: E402, F401


def test_folders_hold_half_b_with_the_rules_pushes_and_the_choice_problems_with_the_truth(case, monkeypatch, tmp_path, capsys):  # noqa: F811
    p, _ = case; d = p / "data"; L = {k: np.load(d / f"{k}.npy") for k in ("ids", "idoff", "off", "plen", "prompt", "top", "host", "shift")}
    lp = torch.from_numpy(L["host"].astype(np.float32)).log_softmax(-1) + np.log(0.98); np.save(d / "base_lp.npy", torch.cat([lp, torch.full((len(lp), 1), float(np.log(0.02)))], -1).numpy()); np.save(d / "ent.npy", np.zeros(len(lp), np.float32))
    monkeypatch.setattr(n1, "BATCH", 256); monkeypatch.setattr(n1, "EPOCHS", 15); monkeypatch.setattr(n1, "LAMS", (1,)); monkeypatch.setattr(n1, "TEMPS", (0,)); monkeypatch.setattr(n1, "ROUNDS", (5, 3, 2))
    for k in ("self", "rule"):
        torch.save({"info": {"k": 32, "r": 32, "lr": 2e-2, "drop": 0.0}}, tmp_path / f"{k}_0.pt")
    scored, kl = [], n1.Data.kl; monkeypatch.setattr(n1.Data, "kl", lambda self, push, i: (scored.append(self.prompt[self.ans[i].numpy()].min()), kl(self, push, i))[1])
    nm.make(str(d), str(p / "r"), str(p / "r"), str(tmp_path), str(tmp_path / "root")); assert min(scored) >= 128  # no test problem was ever scored
    raw = json.loads((tmp_path / "root/raw.json").read_text()); assert raw["big"]["raw_choice"] > 50 and raw["big"]["raw_B"] > 50 and raw["table"]["raw_choice"] < 30
    assert raw["self"]["echo_choice"] > 45 and raw["self"]["best_choice"] >= raw["self"]["raw_choice"] - 0.01 and len(raw["self"]["left"]) == 15 and abs(100 * (1 - sum(raw["self"]["left"]) / sum(raw["self"]["before"])) - raw["self"]["raw_choice"]) < 0.01
    for q in (0, 1):  # an adapter that leaves half of what the rule leaves
        rows = [[a, 0.5 * x, y, 1] for a, x, y in zip(raw["self"]["problems"], raw["self"]["left_best"], raw["self"]["before"])]; (tmp_path / f"root/lora_self_s{q}.json").write_text(json.dumps({"choice": {"m": 1}, "seen": {"m": 1}, "rows": {"choice": {"m": rows}}}))
    nm.show(str(tmp_path / "root")); said = [json.loads(x[6:]) for x in capsys.readouterr().out.splitlines() if x.startswith("MINUS")]; want = (100 - raw["self"]["best_choice"]) / 2
    assert len(said) == 1 and said[0]["seeds"] == 2 and abs(said[0]["points"] - want) < 0.02 and said[0]["ci"][0] < want < said[0]["ci"][1]
    for arm in ("true", "table", "self", "big"):
        g = {k: np.load(tmp_path / "root" / arm / f"{k}.npy") for k in ("ids", "idoff", "off", "plen", "prompt", "top", "host", "shift", "base_lp")}
        assert g["prompt"].min() >= 128 and (g["prompt"] >= 192).sum() == 80 and g["off"][-1] == len(g["top"]) == len(g["shift"]) and g["idoff"][-1] == len(g["ids"])
        for j, q in enumerate(g["prompt"]):  # every answer is its own, place by place
            i = int(np.flatnonzero(L["prompt"] == q)[0]); a, b = slice(g["off"][j], g["off"][j + 1]), slice(L["off"][i], L["off"][i + 1])
            assert (g["top"][a] == L["top"][b]).all() and (g["ids"][g["idoff"][j]:g["idoff"][j + 1]] == L["ids"][L["idoff"][i]:L["idoff"][i + 1]]).all() and g["plen"][j] == L["plen"][i]
            assert (g["shift"][a] == L["shift"][b]).all() == (q < 192 or arm == "true")
            if q >= 192 and arm == "big":  # the pushes sit at the right places and words
                x, y = g["shift"][a].astype(float), L["shift"][b].astype(float); x, y = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True); assert np.corrcoef(x.ravel(), y.ravel())[0, 1] > 0.5
    nm.make(str(d), str(p / "r"), "-", str(tmp_path), str(tmp_path / "no7")); again = json.loads((tmp_path / "no7/raw.json").read_text()); assert set(again) == {"table", "self"} and again["self"]["left"] == raw["self"]["left"] and not (tmp_path / "no7/big").exists()
    push = torch.randn(7, 32); q = torch.randn(7, 32).log_softmax(-1) - 0.1; assert torch.allclose((q + nm.keep_mass(push, q)).logsumexp(-1), q.logsumexp(-1), atol=1e-5)
