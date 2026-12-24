"""scripts/gadget_data.py with real tokenizers and tiny random models."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import gadget_data as D  # noqa: E402

TEXT = "First, 12 + 30 = 42.\nSo the answer is \\boxed{42}."


def tok(repo):
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(repo, local_files_only=True)
    except OSError:
        pytest.skip(f"{repo} is not here")


def tiny(folder, vocab, t, seed=0):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    m = Qwen2ForCausalLM(Qwen2Config(vocab_size=vocab, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, initializer_range=0.3))
    m.save_pretrained(folder); t.save_pretrained(folder); return str(folder)


@pytest.mark.parametrize("repo", ["HuggingFaceTB/SmolLM2-1.7B", "allenai/OLMo-2-0425-1B", "mistralai/Ministral-3-3B-Base-2512"])
def test_answers_to_shift(tmp_path, repo):
    """From answers to the folder gadget.py reads: places, candidates and the shift, checked against the teachers themselves."""
    t, q = tok(repo), tok("Qwen/Qwen2.5-7B"); out = tmp_path / "h"; out.mkdir(); P = ["What is 12 + 30?", "What is 2 + 2?"]; (tmp_path / "p.json").write_text(json.dumps(P))
    host = tiny(tmp_path / "host", len(t) + 8, t); rl, base = tiny(tmp_path / "rl", len(q) + 8, q, 1), tiny(tmp_path / "base", len(q) + 8, q, 2)
    rows = []
    for i, p in enumerate(P):
        rows.append({"prompt": i, "p": t(D.PROMPT.format(input=p))["input_ids"], "g": t(TEXT, add_special_tokens=False)["input_ids"] + [D.own_stop(t)], "end": "stop"})
    (out / "answers.json").write_text(json.dumps(rows))
    D.top(SimpleNamespace(repo=host, folder=str(out), pass_tokens=256))
    for role, m in (("rl", rl), ("base", base)):
        D.teach(SimpleNamespace(role=role, hosts=[f"{out}:{host}"], problems=str(tmp_path / "p.json"), teacher=m, dtype="float32", batch=2))
    with pytest.raises(SystemExit, match="GATE"):  # two answers are too few to train on
        D.join(SimpleNamespace(hosts=[f"{out}:{host}"], out=str(tmp_path / "join.json")))
    f = {k: np.load(out / f"{k}.npy") for k in ("top", "shift", "off", "ids", "idoff", "plen", "prompt", "mapped", "teacher_rl", "teacher_base")}
    n = len(rows[0]["g"]); assert f["off"].tolist() == [0, n, 2 * n] and f["prompt"].tolist() == [0, 1] and f["ids"][f["plen"][0]:f["idoff"][1]].tolist() == rows[0]["g"]
    assert f["mapped"].mean() > 0.5
    # by hand: place 0 of the first answer, a candidate with the same bytes in both vocabularies
    from transformers import AutoModelForCausalLM

    ids = q(D.TEACHER_PROMPT.format(input=P[0]))["input_ids"]; sb, tb = D.token_bytes(t), D.token_bytes(q)
    lp = {k: AutoModelForCausalLM.from_pretrained(m).float()(torch.tensor([ids])).logits[0, -1].log_softmax(-1) for k, m in (("rl", rl), ("base", base))}; seen = 0
    for k, c in enumerate(f["top"][0].tolist()):
        b = sb[c] if c < len(sb) else None
        if b and b in tb and not b.isdigit():
            want = (lp["rl"][tb.index(b)] - lp["base"][tb.index(b)]).item(); seen += 1
            assert abs(np.clip(want, -3, 3) - f["shift"][0, k] / 256) < 0.01
    assert seen > 3
    r = json.loads((tmp_path / "join.json").read_text())[host]; base = np.load(out / "host.npy").astype(np.float64); s = f["shift"] / 256.0; rest = 1 - np.exp(base).sum(-1)
    z = (np.exp(base + s)).sum(-1) + rest; kl = ((np.exp(base + s) / z[:, None]) * (s - np.log(z)[:, None])).sum(-1) + rest / z * -np.log(z)
    assert abs(r["plain_kl"] - kl.mean()) < 1e-3 and r["answers"] == 2 and r["places"] == 2 * n and not r["good"]


@pytest.mark.parametrize("repo", ["HuggingFaceTB/SmolLM2-1.7B", "allenai/OLMo-2-0425-1B", "stabilityai/stablelm-2-1_6b", "Qwen/Qwen3-1.7B-Base", "ibm-granite/granite-3.3-2b-base"])
def test_finish_keeps_the_whole_answer(repo):
    """The end of an answer and the start of the stop string often share a token: the text must survive, then comes the stop token."""
    t = tok(repo)
    for text in ("It is 4.", "So \\boxed{142}", "thus $x=2$.", "\\[\\boxed{7}\\]", "Done", ""):
        for stop in D.STOPS:
            g = t(text + stop, add_special_tokens=False)["input_ids"]; x = D.finish(g, text, stop, t)
            assert t.decode(x[:-1]) == text and x[-1] == D.own_stop(t), (text, stop, t.decode(x))
    assert D.finish(g, "", None, t) == g


def test_packed_numbers_that_a_host_never_writes():
    """StableLM lists "12" as a token but writes 1, 2. Such a candidate somewhere must not touch the shift of ordinary digits."""
    t, q = tok("stabilityai/stablelm-2-1_6b"), tok("Qwen/Qwen2.5-7B"); g = t("x = 130 + 7", add_special_tokens=False)["input_ids"]; p = t("Q:")["input_ids"]
    b = D.token_bytes(t); packed = next(i for i, x in enumerate(b) if x and len(x) == 3 and x.isdigit())
    for extra in (5, packed):
        top = torch.tensor([[x, extra] for x in g]); s = [{"ids": torch.tensor(p + g), "p_len": len(p), "top_idx": top, "lp_m2": torch.full(top.shape, -1.0)}]
        D.prepare(s, t, q, ["Q:"]); assert s[0]["tea_chain"] == [] and s[0]["mapped"][:, 0].all()


def test_newlines_that_are_added_tokens():
    """Falcon3 keeps newline and tab as added tokens; they are ordinary text."""
    t = tok("tiiuae/Falcon3-1B-Base"); b = D.token_bytes(t); assert {b[i] for i in t("a\nb\tc", add_special_tokens=False)["input_ids"]} == {b"a", b"\n", b"b", b"\t", b"c"}
