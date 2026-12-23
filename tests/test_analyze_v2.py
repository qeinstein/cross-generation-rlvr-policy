"""The Gate 1 analysis on synthetic answers with known accuracies."""

import json
import random
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
sys.path[:0] = [str(Path(__file__).resolve().parent.parent / "scripts")]

import analyze_v2 as az  # noqa: E402


def make(tmp_path, monkeypatch, acc, n_prob=200):
    monkeypatch.setattr(az.audit, "OUT_DIR", tmp_path)
    rng = random.Random(0)

    class A:
        student, rast = "stu", "rst"

    for arm in acc:
        for suite in ("dev", "confirm"):
            for prompt, temp in az.GRID.get(arm, [("simplerl", t) for t in az.TEMPS]):
                # every arm is best at T=0.5 on held-out problems, except base, which prefers the plain prompt at 0.3
                best = (prompt, temp) == (("harness", 0.3) if arm == "base" else ("simplerl", 0.5))
                for path in az.arm_paths(arm, arm, A, suite, prompt, temp):
                    p = acc[arm] - (0 if best else 0.15)
                    rows = [{"id": str(i), "gold": "7", "samples": [
                        {"text": f"\\boxed{{{7 if rng.random() < p else 8}}}", "finish": "stop"} for _ in range(8)]}
                        for i in range(n_prob)]
                    rng.shuffle(rows)  # pairing must go by problem id, not by position
                    az.audit.write_generations(path, {"rows": rows, "max_tokens": 4096})


def gate(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "gate", "--student", "stu", "--rast", "rst", "--draws", "1000"])
    az.main()
    return json.loads((tmp_path / "gate1_stu_confirm.json").read_text())


def test_pass(tmp_path, monkeypatch):
    make(tmp_path, monkeypatch, {"base": 0.4, "rast": 0.7, "port": 0.68, "sft": 0.5, "dpo": 0.5})
    r = gate(tmp_path, monkeypatch)
    assert r["chosen_on_held_out"]["base"]["prompt"] == "harness" and r["chosen_on_held_out"]["base"]["temperature"] == 0.3
    assert r["chosen_on_held_out"]["port"]["temperature"] == 0.5
    assert 0.85 < r["retention"]["value"] < 1.02 and r["gate_1_passes"]


@pytest.mark.parametrize("acc, failing", [
    ({"base": 0.4, "rast": 0.7, "port": 0.55, "sft": 0.4, "dpo": 0.4}, "retention >= 0.80 and CI low > 0.50"),
    ({"base": 0.4, "rast": 0.7, "port": 0.68, "sft": 0.5, "dpo": 0.70}, "port beats dpo"),
    ({"base": 0.6, "rast": 0.55, "port": 0.68, "sft": 0.5, "dpo": 0.5}, "rast beats base"),
])
def test_fail(tmp_path, monkeypatch, acc, failing):
    make(tmp_path, monkeypatch, acc)
    r = gate(tmp_path, monkeypatch)
    assert not r["tests"][failing] and not r["gate_1_passes"]


def test_variant_choice_and_setting(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(az.audit, "OUT_DIR", tmp_path)
    rng = random.Random(1)
    for name, p in (("sft_a", 0.3), ("sft_b", 0.6)):
        for t in (0.7, 1.0):
            az.audit.write_generations(tmp_path / "generations" / f"stu+{name}_s42__dev__simplerl__T{t}__s42.json.gz", {
                "max_tokens": 1, "rows": [{"id": str(i), "gold": "7", "samples": [
                    {"text": f"\\boxed{{{7 if rng.random() < p else 8}}}", "finish": "stop"}]} for i in range(100)]})
    argv = ["x", "variant", "--student", "stu", "--rast", "r", "--arm", "sft"]
    monkeypatch.setattr(sys, "argv", argv)
    az.main()
    assert capsys.readouterr().out.strip() == "sft_b"
    monkeypatch.setattr(sys, "argv", argv[:-1] + ["port"])
    with pytest.raises(SystemExit):
        az.main()


def test_gate_refuses_a_rebuilt_adapter(tmp_path, monkeypatch):
    make(tmp_path, monkeypatch, {"base": 0.4, "rast": 0.7, "port": 0.68, "sft": 0.5, "dpo": 0.5}, n_prob=20)

    class A:
        student, rast = "stu", "rst"

    p = az.arm_paths("port", "port", A, "confirm", "simplerl", 0.5)[1]
    az.audit.write_generations(p, {"adapter_sha": "new", "max_tokens": 1, "rows": [
        {"id": str(i), "gold": "7", "samples": [{"text": "", "finish": "stop"}]} for i in range(20)]})
    monkeypatch.setattr(az, "pick", lambda arm, name, args: ("simplerl", 0.5, 0.5) if arm != "base" else ("harness", 0.3, 0.5))
    with pytest.raises(SystemExit, match="different adapters"):
        gate(tmp_path, monkeypatch)


def test_tune_judges_every_build_at_its_own_best_temperature(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(az.audit, "OUT_DIR", tmp_path)
    right = {"flat": dict.fromkeys(az.TEMPS, 70), "peak": {**dict.fromkeys(az.TEMPS, 40), 0.3: 75}}  # the mean would pick "flat"
    right["twin"] = right["peak"]
    for name, acc in right.items():
        for t, k in acc.items():
            az.audit.write_generations(tmp_path / "generations" / f"stu+{name}_s42__dev__simplerl__T{t}__s42.json.gz", {
                "max_tokens": 1, "rows": [{"id": str(i), "gold": "7", "samples": [
                    {"text": f"\\boxed{{{7 if i < k else 8}}}", "finish": "stop"}]} for i in range(100)]})
    argv = ["x", "tune", "--student", "stu", "--names"]
    monkeypatch.setattr(sys, "argv", argv + ["flat", "peak", "twin"])
    az.main()
    assert capsys.readouterr().out.strip() == "peak"
    monkeypatch.setattr(sys, "argv", argv + ["flat", "missing"])
    with pytest.raises(SystemExit, match="missing"):
        az.main()
    with pytest.raises(SystemExit, match="only T=0"):  # tuning files hold another number of samples than final runs
        az.found("stu+peak_s42", "dev")
    row = {"id": "0", "gold": "7", "samples": [{"text": "7", "finish": "stop"}]}
    for s in (42, 123, 456):  # seed 42 comes from tuning, the other two are final runs
        for t in az.TEMPS:
            n = az.audit.n_tag(4 if s == 42 else 2, t)
            az.audit.write_generations(tmp_path / "generations" / f"stu+mix_s{s}__dev__simplerl__T{t}__s42{n}.json.gz", {"max_tokens": 1, "rows": [row]})
    with pytest.raises(SystemExit, match="only T=0"):
        az.found("stu+mix_s*", "dev")
