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
