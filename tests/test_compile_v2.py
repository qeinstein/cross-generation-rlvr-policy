"""scripts/compile_v2.py on tiny random models: slicing, caching and all three fits."""

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
sys.path[:0] = [str(Path(__file__).resolve().parent.parent / "scripts")]

import compile_v2 as cv  # noqa: E402

VOCAB = 97


def tiny(cls, cfg_cls, path, seed, **kw):
    torch.manual_seed(seed)
    m = cls(cfg_cls(vocab_size=VOCAB, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
                    num_key_value_heads=2, max_position_embeddings=256, tie_word_embeddings=False, **kw))
    for p in m.parameters():
        p.data.mul_(3)  # random nets are nearly uniform; make them opinionated
    m.save_pretrained(path)


@pytest.fixture
def pair(tmp_path, monkeypatch):
    T = transformers
    tiny(T.Qwen3ForCausalLM, T.Qwen3Config, tmp_path / "student", 0, head_dim=8)
    tiny(T.Qwen2ForCausalLM, T.Qwen2Config, tmp_path / "rl", 1)
    tiny(T.Qwen2ForCausalLM, T.Qwen2Config, tmp_path / "base", 2)
    monkeypatch.setattr(cv, "repo_of", lambda pair, role: str(tmp_path / role))
    monkeypatch.setattr(cv, "_shared_vocab", lambda pair: (VOCAB, 0))
    monkeypatch.setattr(cv, "OUT_DIR", tmp_path / "out")
    g = torch.Generator().manual_seed(0)
    for src in ("student", "teacher"):
        seqs = []
        for k in range(20):
            n = int(torch.randint(5, 40, (1,), generator=g))
            seqs.append({"ids": torch.randint(1, VOCAB, (7 + n,), generator=g), "p_len": 7, "g_len": n, "prompt_idx": k})
        if src == "teacher":
            seqs.pop(3)  # an empty answer is dropped, so pairing must go by prompt
        p = cv.rollout_path("7b_1.7b", src, 42, 64)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"seqs": seqs}, p)
    return tmp_path


def run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["compile_v2.py", "fit", "--pair", "7b_1.7b", "--cap", "64", "--top-k", "16",
                                      "--micro-batch", "4", *argv])
    cv.main()


@pytest.mark.parametrize("arm", ["port", "sft", "dpo"])
def test_fit_all_arms(pair, monkeypatch, arm):
    run(monkeypatch, "--arm", arm, "--max-new-tokens", "24", "--epochs", "3", "--rank", "2" if arm == "port" else "1")
    out = pair / "out" / "7b_1.7b" / f"{arm}_s42"
    info = json.loads(out.with_suffix(".json").read_text())
    state = torch.load(out.with_suffix(".pt"), weights_only=True)
    assert len(state) == 14 and all(v["lora_B"].abs().sum() > 0 for v in state.values())
    if arm == "port":
        assert info["fit"]["last_kl"] < info["fit"]["kl_init"]


def test_slicing_equals_a_shorter_limit(pair, monkeypatch):
    """Cached log-probs of a cut answer must equal those computed from the cut answer directly."""
    from argparse import Namespace

    full = cv.cached_shift(Namespace(pair="7b_1.7b", seeds=[42], cap=64, top_k=16, cache_batch=4))[42]
    sliced = cv.cut(full, 10)
    raw = cv.cut(torch.load(cv.rollout_path("7b_1.7b", "student", 42, 64), weights_only=False)["seqs"], 10)
    p = cv.rollout_path("7b_1.7b", "student", 42, 10)
    torch.save({"seqs": raw}, p)
    direct = cv.cached_shift(Namespace(pair="7b_1.7b", seeds=[42], cap=10, top_k=16, cache_batch=4))[42]
    for a, b in zip(sliced, direct):
        assert a["g_len"] == b["g_len"] <= 10 and torch.equal(a["ids"], b["ids"])
        for k in ("lp_m2", "lp_m1_base", "lp_m1_rl"):
            assert torch.allclose(a[k], b[k], atol=0.15), k  # bf16, different padding


def test_same_name_with_other_settings_is_refused(pair, monkeypatch):
    run(monkeypatch, "--arm", "port", "--epochs", "1")
    run(monkeypatch, "--arm", "port", "--epochs", "1")  # same settings: skipped quietly
    with pytest.raises(SystemExit, match="other settings"):
        run(monkeypatch, "--arm", "port", "--epochs", "1", "--clip", "1000")


def test_generation_files_with_other_settings_are_refused(tmp_path):
    a = cv.audit
    p = tmp_path / "x.json.gz"
    a.write_generations(p, {"repo": "m", "max_tokens": 4096, "rows": [{"samples": [{}] * 4}]})
    assert a.already_done(p, repo="m", max_tokens=4096, n=4)
    assert not a.already_done(tmp_path / "missing.json.gz", n=4)
    with pytest.raises(SystemExit):
        a.already_done(p, n=8)


def test_every_run_has_its_own_random_stream():
    f = cv.audit.engine_seed
    a = [f("m", ["base"], "dev", 42), f("m", ["base"], "confirm", 42), f("m", ["port_s42"], "dev", 42), f("m", ["base"], "dev", 43)]
    assert len(set(a)) == 4 and a[0] == f("m", ["base"], "dev", 42)


def test_like_copies_settings(pair, monkeypatch):
    run(monkeypatch, "--arm", "sft", "--name", "sft_x", "--epochs", "1", "--lr", "0.002", "--max-new-tokens", "9")
    run(monkeypatch, "--arm", "sft", "--like", "sft_x")
    c = json.loads((pair / "out" / "7b_1.7b" / "sft_s42.json").read_text())["config"]
    assert (c["lr"], c["epochs"], c["max_new_tokens"]) == (0.002, 1, 9)


def test_controls():
    g = torch.Generator().manual_seed(0)
    seqs = []
    for n in (300, 41, 700):
        lp = torch.log_softmax(torch.randn(n, 16, generator=g) * 2, -1).sort(-1, descending=True).values
        rl = torch.randn(n, 16, generator=g) * 0.5 + torch.linspace(0.6, -0.6, 16)  # a shift that also sharpens
        seqs.append({"g_len": n, "lp_m2": lp, "lp_m1_base": torch.zeros(n, 16), "lp_m1_rl": rl,
                     "ent_m2": -(lp.exp() * lp).sum(-1)})
    real = [torch.softmax(q["lp_m2"] + q["lp_m1_rl"].clamp(-3, 3), -1) for q in seqs]
    p, info = cv.control_targets(seqs, real, "sharpen", 3.0, 42)
    assert [len(x) for x in p] == [300, 41, 700]
    assert abs(info["entropy_control_targets"] - info["entropy_real_targets"]) < 1e-3
    assert info["inverse_temperature"] > 1
    p, info = cv.control_targets(seqs, real, "shuffled", 3.0, 42)
    used = torch.cat(p).log() - torch.cat([q["lp_m2"] for q in seqs])
    used, d = used - used.mean(-1, keepdim=True), torch.cat([q["lp_m1_rl"] for q in seqs]).clamp(-3, 3)
    d = d - d.mean(-1, keepdim=True)
    near = torch.cdist(used, d).argmin(-1)
    assert torch.allclose(d[near], used, atol=1e-3)
    assert sorted(near.tolist()) == list(range(1041)) and (near != torch.arange(1041)).all()  # each used once, none in place


def test_many_fits_in_one_process_equal_separate_runs(pair, monkeypatch, tmp_path):
    base = "--pair 7b_1.7b --cap 64 --top-k 16 --micro-batch 4 --epochs 2"
    lines = [f"{base} --arm port --name a", f"{base} --arm sft --name b --lr 0.002", f"{base} --arm dpo --name c",
             f"{base} --arm port --name d --clip 1000 --pass-tokens 90", f"{base} --arm port --name r2 --rank 2"]
    f = tmp_path / "fits.txt"
    f.write_text("# comment\n" + "\n".join(lines[:2] + [f"{base} --arm sft --like missing"] + lines[2:]))
    monkeypatch.setattr(sys, "argv", ["compile_v2.py", "fit-many", str(f)])
    with pytest.raises(SystemExit, match="missing"):  # reported at the end; the others are still built
        cv.main()
    out, one = pair / "out" / "7b_1.7b", {}
    for n in "a b c d r2".split():
        one[n] = torch.load(out / f"{n}_s42.pt", weights_only=True)
        (out / f"{n}_s42.pt").unlink(), (out / f"{n}_s42.json").unlink()
    for n, ln in zip(one, lines):
        cv._FIT_MODEL.clear()
        monkeypatch.setattr(sys, "argv", ["compile_v2.py", "fit", *ln.split()])
        cv.main()
        two = torch.load(out / f"{n}_s42.pt", weights_only=True)
        for k in two:
            assert torch.equal(two[k]["lora_A"], one[n][k]["lora_A"]) and torch.equal(two[k]["lora_B"], one[n][k]["lora_B"])
