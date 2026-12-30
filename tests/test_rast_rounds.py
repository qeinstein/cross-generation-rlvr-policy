"""RAST at several temperatures shares one engine queue: every answer lands in its own file, and a crash keeps finished files."""
import gzip, json, re, types
import pytest
from test_eval_v2 import ITEMS, SamplingParams  # also puts scripts/ on the path
import run_rast as rr
from test_streamed_rounds import Engine


class LLM(Engine):
    def get_tokenizer(self): return types.SimpleNamespace(decode=lambda ids, **k: "")
    def generate(self, prompts, params, lora_request=None):
        return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text=f"{p}|{s.temperature}|", token_ids=[1, 9], finish_reason="stop", stop_reason=None)] * s.n) for p, s in zip(prompts, params)]


def test_files_get_their_own_answers_and_survive_a_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(rr, "load_suite", lambda s: ITEMS[s]); monkeypatch.setattr(rr.audit, "OUT_DIR", tmp_path)
    args = types.SimpleNamespace(name="r", student="s", teacher_rl="a", teacher_base="b", lam=1.0, limit=None, max_tokens=4096, seed=42, spec=None, prompt=["simplerl"], stage="dev", n=4)
    jobs = lambda: [j for j in (("dev", "simplerl", t, 4, rr.out_path(args, t)) for t in (0.7, 1.0, 0.5, 0.3, 0.0)) if not j[4].exists()]
    with pytest.raises(KeyboardInterrupt): rr.sample(args, LLM(1300), LLM().get_tokenizer(), 5, jobs(), SamplingParams)
    left = jobs(); assert 0 < len(left) < 4  # greedy and at least one more file were saved, and none is half done
    rr.sample(args, LLM(), LLM().get_tokenizer(), 5, left, SamplingParams); assert not jobs()
    for t in (0.7, 1.0, 0.5, 0.3, 0.0):
        d = json.load(gzip.open(rr.out_path(args, t), "rt")); n = 4 if t else 1
        assert (d["temperature"], d["n"], len(d["rows"])) == (t, n, 150)
        assert all(len(r["samples"]) == n and all(re.search(re.escape(r["problem"]) + r"(?!\d)", s["text"]) for s in r["samples"]) for r in d["rows"])
        assert all(f"|{t}|" in s["text"] for r in d["rows"] for s in r["samples"])


def test_reference_precision(monkeypatch):
    import psutil, torch
    for free, repo, want in ((100e9, "Qwen/Qwen2.5-7B", torch.float32), (100e9, "x/Qwen-2.5-14B-SimpleRL", torch.float32), (60e9, "x/Qwen-2.5-14B-SimpleRL", torch.bfloat16),
                             (100e9, "some/model", torch.bfloat16), (12e9, "Qwen/Qwen3-1.7B-Base", torch.float32)):
        monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(available=free))
        assert rr.audit.reference_model(repo, lambda r, d: (r, d)) == (repo, want)
    assert rr.audit.reference_model("a/7B", lambda r, d: d, torch.float32) == torch.float32
