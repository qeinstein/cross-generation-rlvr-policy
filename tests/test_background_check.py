"""The engine check runs beside the sampling. A right engine passes; a wrong one, or an ignored adapter, stops everything unsaved."""
import types
import pytest
torch = pytest.importorskip("torch")
from test_eval_v2 import ITEMS, SamplingParams  # also puts scripts/ on the path
import eval_v2 as ev
import run_rast as rr
from src.eval_harness.background_check import BackgroundCheck
from src.eval_harness.rast import rast_logits


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Three tiny Qwen3 models on disk and one adapter."""
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from src.compiler.rank_adapter import attach_rank_adapters
    d, repos = tmp_path_factory.mktemp("m"), []
    for s in range(3):
        torch.manual_seed(s)
        m = Qwen3ForCausalLM(Qwen3Config(vocab_size=300, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, head_dim=32, tie_word_embeddings=False))
        with torch.no_grad(): m.lm_head.weight.mul_(20)
        m.save_pretrained(d / f"m{s}-0.1B"); repos.append(str(d / f"m{s}-0.1B"))
    ads = attach_rank_adapters(m := Qwen3ForCausalLM.from_pretrained(repos[0], dtype=torch.float32), rank=1)
    state = {}
    for name, a in ads.items():
        with torch.no_grad(): a.lora_B.normal_(0, 0.3)
        state[name] = {"lora_A": a.lora_A.detach().clone(), "lora_B": a.lora_B.detach().clone()}
    torch.save(state, d / "x.pt")
    return repos, str(d / "x.pt"), m, ads


def greedy(logits, prompt, n):
    ids, lps = list(prompt), []
    for _ in range(n):
        lp = torch.log_softmax(logits(torch.tensor([ids]))[0, -1].float(), -1); ids.append(int(lp.argmax())); lps.append(float(lp.max()))
    return prompt, ids[len(prompt):], lps


def verdict(fn, *args):
    try: BackgroundCheck(fn, *args).wait()
    except SystemExit as e: return str(e)
    return "ok"


@torch.inference_mode()
def test_adapter_check(world):
    repos, pt, m, ads = world; prompts = [[1, 2, 3], [7, 8, 9, 10]]
    def answers(scale):
        for a in ads.values(): a.scale = scale
        return [greedy(lambda x: m(x).logits, p, 12) for p in prompts]
    on, off = answers(1.0), answers(0.0)
    assert verdict(ev.judge_adapters, {"x": on}, off, repos[0], {"x": pt}, "bfloat16") == "ok"
    assert "nothing was saved" in verdict(ev.judge_adapters, {"x": off}, off, repos[0], {"x": pt}, "bfloat16")  # the engine ignores the adapter


@torch.inference_mode()
def test_rast_check(world):
    from transformers import AutoModelForCausalLM
    repos = world[0]; ms = [AutoModelForCausalLM.from_pretrained(r, dtype=torch.float32) for r in repos]
    f = lambda lam: lambda x: rast_logits(*(m(x).logits for m in ms), lam=lam, shared_vocab=300)
    for lam, want in ((1.0, True), (0.5, False)):
        outs = [greedy(f(lam), p, 12) for p in ([1, 2, 3], [7, 8, 9, 10])]
        assert (verdict(rr.judge_vllm, outs, tuple(repos), 1.0, 300) == "ok") == want


def test_failed_check_saves_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(rr, "load_suite", lambda s: ITEMS[s]); monkeypatch.setattr(rr.audit, "OUT_DIR", tmp_path)
    args = types.SimpleNamespace(name="r", student="s", teacher_rl="a", teacher_base="b", lam=1.0, limit=None, max_tokens=4096, seed=42, spec=None, prompt=["simplerl"], stage="dev", n=4)
    llm = types.SimpleNamespace(generate=lambda prompts, params, lora_request=None: [types.SimpleNamespace(outputs=[types.SimpleNamespace(text="", token_ids=[1], finish_reason="stop", stop_reason=None)]) for _ in prompts])
    bad = BackgroundCheck(rr.judge_vllm, [], ("nowhere/x-1B",) * 3, 1.0, 5)
    with pytest.raises(SystemExit, match="nothing was saved"):
        rr.sample(args, llm, None, 5, [("dev", "simplerl", 0.0, 4, rr.out_path(args, 0.0))], SamplingParams, bad.wait)
    assert not list(tmp_path.rglob("*"))
