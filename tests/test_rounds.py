"""Practice in rounds (scripts/rounds.py): all steps on a tiny model with a stand-in engine that really loads the adapter files."""
import argparse
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests")]
import rounds as rd  # noqa: E402
import votes as vt  # noqa: E402
from src.compiler.rank_adapter import save_rank_adapters  # noqa: E402
from test_votes import FakeEngine, Tok, names, tiny, tiny_plain  # noqa: E402, F401


def test_all_steps(tmp_path, monkeypatch):
    m, ads = tiny()
    with torch.no_grad():
        for v in ads.values():
            v.lora_B.normal_(0, 0.3)
    save_rank_adapters(ads, tmp_path / "shift.pt"); import transformers
    from src.compiler import offline_compiler
    monkeypatch.setattr(offline_compiler, "load_text_causal_lm", lambda *a, **k: tiny_plain()); monkeypatch.setattr(vt, "Engine", FakeEngine); monkeypatch.setattr(rd, "Engine", FakeEngine); monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: Tok())
    monkeypatch.setattr(rd, "SIZE", 10); monkeypatch.setattr(vt, "SMALL", 10); P = [{"n": n, "id": f"p{n}", "gold": "1", "prompt": f"q{n}"} for n in (*range(192, 252), *range(4224, 4264))]; vt.save(tmp_path / "P.json", P)
    base = dict(problems=str(tmp_path / "P.json"), dtype="float32", repo="tiny", tolerance=0.01, loss_scale=16.0, memory=0, max_seqs=0)
    for name, start in (("none", "none"), ("own", str(tmp_path / "shift.pt"))):  # what the vote test leaves behind
        vt.write(argparse.Namespace(**base, out=str(tmp_path / name), start=start))
    o = tmp_path / "none"; first = vt.load(o / "votes_small.json.gz")["rows"]; assert [r["id"] for r in first] == [p["id"] for p in rd.block(P, 1)]; starts = []
    from src.compiler import offline_baselines as ob
    fit = ob.fit_rank1_offline_dpo; monkeypatch.setattr(ob, "fit_rank1_offline_dpo", lambda *x, **k: (starts.append((Path(k["save_path"]).name, k["start"] and Path(k["start"]).name)), fit(*x, **{**k, "lr": 1e-2}))[1])
    for r in range(1, 7):
        a = argparse.Namespace(**base, out=str(o), round=r); n = len(FakeEngine.calls)
        if r > 1:
            rd.write(a); assert FakeEngine.calls[n:] == [("K", 10, 8), ("V", 10, 8)] and [x["id"] for x in vt.load(o / f"answers_V{r}.json.gz")["rows"]] == [f"p{k}" for k in range(192 + 10 * (r - 1), 192 + 10 * r)]
        rd.train(a); n = len(FakeEngine.calls), len(starts); rd.train(a); r > 1 and rd.write(a); assert n == (len(FakeEngine.calls), len(starts))  # a second call does nothing
    assert starts == [(f"{k}{r}.pt", f"{k}{r - 1}.pt" if r > 1 else None) for r in range(1, 7) for k in "KV"]  # each arm goes on from its own last adapter
    a = argparse.Namespace(**base, out=str(o), shift=str(tmp_path / "shift.pt"), shift_check=str(tmp_path / "own" / "check.json")); n = len(FakeEngine.calls); rd.judge(a)
    assert FakeEngine.calls[n:] == [(k, 40, 1) for k in ("K6", "V6", "K3", "V3", "K1", "V1", "C", None)]; rd.judge(a); assert len(FakeEngine.calls) == n + 8
    v = rd.verdict(a); assert v["problems"] == 40 and set(v["right"]) == {"A", "C", "K1", "K3", "K6", "V1", "V3", "V6"} and v["minus"]["K6 - V6"]["points"] == pytest.approx(v["right"]["K6"]["judged"] - v["right"]["V6"]["judged"], abs=0.11) and len(v["work"]["K"]["rounds"]) == 6
    (o / "judged_K6.json.gz").unlink(); (o / "K6.pt").write_bytes((o / "V1.pt").read_bytes())
    with pytest.raises(SystemExit, match="K6: the engine"):  # the wrong adapter file is noticed
        rd.judge(a)


def test_the_rule(tmp_path):
    def put(**right):
        for k in ("A", "C", "K1", "K3", "K6", "V1", "V3", "V6"):
            vt.save(tmp_path / f"judged_{k}.json.gz", [{"id": str(i), "samples": [{"right": i < right.get(k, 600), "finish": "stop"}]} for i in range(1000)])
        return {k[0]: v for k, v in rd.verdict(argparse.Namespace(out=str(tmp_path))).items() if k[0] in "1234"}

    vt.save(tmp_path / "votes_small.json.gz", {"tokens": 1, "seconds": 1})
    for k in "KV":
        for r in range(1, 7):
            vt.save(tmp_path / f"{k}{r}.json", {"answers": {}, "seconds": 1}); vt.save(tmp_path / f"answers_{k}{r}.json.gz", {"tokens": 1, "seconds": 1})
    assert put(K6=690, V6=650, K1=640, C=660) == {"1": {"K": "yes", "V": "yes"}, "2": "yes", "3": "yes", "4": "yes"}
    assert put(K6=690, V6=665, K1=670, C=695) == {"1": {"K": "yes", "V": "yes"}, "2": "not shown", "3": "undecided", "4": "not shown"}
    assert put(K6=600, V1=500, V3=500, V6=500, K1=500) == {"1": {"K": "not shown", "V": "not shown"}, "2": "not shown", "3": "undecided", "4": "not shown"}  # less harm than votes is not a gain
    assert put(K6=660, V1=660, V6=600)["3"] == "no"  # one free round reaches the same: the key only beat a damaged rival
