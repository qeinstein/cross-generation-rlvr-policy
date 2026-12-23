"""scripts/compile_v2.py on tiny random models: slicing, caching and all three fits."""

import json
import random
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
    whole = [{**q, "lp_m1_rl": torch.log_softmax(q["lp_m1_rl"] * 9, -1) - 0.1} for q in seqs]  # 10% outside the top tokens
    p, info = cv.control_targets(whole, real, "teacher", 3.0, 42)
    assert [len(x) for x in p] == [300, 41, 700] and abs(info["teacher_mass_in_top_k"] - 0.9048) < 1e-3
    assert torch.allclose(torch.cat(p), torch.cat([q["lp_m1_rl"] for q in whole]).add(0.1).exp(), atol=1e-5)  # no clip, no student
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


def test_loops_are_found_and_normal_text_is_kept():
    g = random.Random(0)
    text = [g.randrange(5000) for _ in range(900)]
    assert cv.loop_start(text) == 900 and cv.loop_start(text[:5]) == 5
    for period in (1, 7, 60, 300):
        gen = text[:500] + text[500:500 + period] * (1200 // period + 1)
        assert 500 <= cv.loop_start(gen) <= 500 + period + 64  # the first pass stays
    assert cv.loop_start(([5, 6, 7] * 700)[:2048]) <= 3  # nothing but a loop
    cases = [tok for i in range(30) for tok in [*range(6000, 6026), *g.sample(range(10), 4)]]  # a list of cases, each with new numbers
    for end in range(200, len(cases), 50):
        assert cv.loop_start(text[:300] + cases[:end]) == 300 + end
    assert cv.loop_start(text[:300] + cases, repeated=0.65) < 300 + len(cases)  # the first threshold cut such lists
    q = lambda gen: {"ids": torch.tensor([1, 2] + gen), "p_len": 2, "g_len": len(gen), "lp_m2": torch.zeros(len(gen), 4), "prompt_idx": 0}
    loop = (text[:100] + [5, 6, 7] * 400)[:1000]
    out, info = cv.clean([q(text[:1000]), q(text[:3]), q(loop), q(loop[:999])], 900 + 100)
    assert info["dropped_short"] == 1 and info["loops_cut"] == 1  # the last one ended by itself, so it is left alone
    assert [len(x["ids"]) - 2 for x in out] == [x["g_len"] for x in out] == [len(x["lp_m2"]) for x in out]
    assert 100 <= out[1]["g_len"] < 200


def test_second_round_uses_the_adapters_answers_and_the_plain_student(pair, monkeypatch):
    out = pair / "out" / "7b_1.7b"
    run(monkeypatch, "--arm", "port", "--name", "r1", "--epochs", "1", "--lr", "0.003", "--reshuffle")
    d = torch.load(cv.rollout_path("7b_1.7b", "teacher", 42, 64))  # any other answers do for the test
    new = cv.rollout_path("7b_1.7b", "after_r1", 42, 64)
    torch.save({**d, "adapter_sha": cv.audit.file_hash(out / "r1_s42.pt")}, new)
    args = ("--epochs", "2", "--lr", "0.003", "--reshuffle", "--clean")
    run(monkeypatch, "--arm", "port", "--name", "r2", "--answers", "student", "after_r1", *args)
    info = json.loads((out / "r2_s42.json").read_text())
    n = sum(q["g_len"] >= 8 for f in ("student", "after_r1") for q in torch.load(cv.rollout_path("7b_1.7b", f, 42, 64))["seqs"])
    assert info["fit"]["n_seqs"] == n and info["fit"]["last_kl"] < info["fit"]["kl_init"] and info["fit"]["lr_used"] == 0.003
    # "lp_m2" must be the plain student at the new places, although a model with an adapter was in use before
    q = torch.load(out / "cache_shift_after_r1_s42_m64_k16.pt", weights_only=False)[0]
    m = transformers.AutoModelForCausalLM.from_pretrained(str(pair / "student"), dtype=torch.bfloat16)
    with torch.inference_mode():
        lp = torch.log_softmax(m(q["ids"][None]).logits[0, q["p_len"] - 1:-1].float(), -1)
    assert torch.allclose(lp.gather(-1, q["top_idx"].long()), q["lp_m2"].float(), atol=0.02)
    run(monkeypatch, "--arm", "dpo", "--name", "d2", "--answers", "student", "after_r1", "--epochs", "1")
    assert json.loads((out / "d2_s42.json").read_text())["fit"]["n_pairs"] == 19 + 19  # one teacher answer is missing
    run(monkeypatch, "--arm", "port", "--name", "r2b", "--like", "r1", "--answers", "student", "after_r1")
    c = json.loads((out / "r2b_s42.json").read_text())["config"]
    assert c["answers"] == ["student", "after_r1"] and c["reshuffle"] and c["epochs"] == 1
    torch.save({**d, "adapter_sha": "other"}, new)
    with pytest.raises(SystemExit, match="another version"):
        run(monkeypatch, "--arm", "port", "--name", "r3", "--answers", "student", "after_r1", *args)
    with pytest.raises(SystemExit):
        run(monkeypatch, "--arm", "sft", "--name", "s2", "--answers", "student", "after_r1")


def test_adapters_from_before_the_new_options_still_count_as_done(pair, monkeypatch):
    run(monkeypatch, "--arm", "port", "--epochs", "1")
    j = pair / "out" / "7b_1.7b" / "port_s42.json"
    d = json.loads(j.read_text())
    for k in ("reshuffle", "clean", "answers"):
        del d["config"][k]
    j.write_text(json.dumps(d))
    run(monkeypatch, "--arm", "port", "--epochs", "1")
    run(monkeypatch, "--arm", "port", "--name", "again", "--like", "port")
    with pytest.raises(SystemExit, match="other settings"):
        run(monkeypatch, "--arm", "port", "--epochs", "1", "--reshuffle")


def test_kl_on_other_answers_and_scaled_copies(pair, monkeypatch, capsys):
    out = pair / "out" / "7b_1.7b"
    run(monkeypatch, "--arm", "port", "--name", "a", "--epochs", "4", "--lr", "0.003", "--reshuffle", "--clean", "--top-k", "32",
        "--teacher-dtype", "float32")
    fit = json.loads((out / "a_s42.json").read_text())["fit"]

    def call(*argv):
        monkeypatch.setattr(sys, "argv", ["compile_v2.py", *argv, "--pair", "7b_1.7b", "--cap", "64"])
        capsys.readouterr()
        cv.main()
        return capsys.readouterr().out

    call("scale", "--name", "a", "--factors", "0", "1", "1.5")
    a, b = (torch.load(out / f"{n}_s42.pt", weights_only=True) for n in ("a", "a_x1.5"))
    assert all(torch.equal(a[k]["lora_A"], b[k]["lora_A"]) and torch.allclose(1.5 * a[k]["lora_B"], b[k]["lora_B"]) for k in a)
    lines = [x for x in call("kl", "--names", "a_s42", "a_x0_s42", "a_x1_s42", "--on-seed", "42").splitlines() if "KL" in x]
    kls = [float(x.split(" without, ")[1].split()[0]) for x in lines]
    assert kls[0] == kls[2] == pytest.approx(fit["last_kl"], abs=2e-3)  # its own training answers: the number the fit reports
    assert kls[1] == pytest.approx(fit["kl_init"], abs=0.02)  # switched off, it is the plain student
