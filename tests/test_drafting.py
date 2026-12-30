"""The faster sampling path must return the same answers, in the same places, with the same seeds."""

import sys
from pathlib import Path
from types import SimpleNamespace as N

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parent.parent / "scripts")]

from src.eval_harness.drafting import generate, generate_waves, schedule, speculation  # noqa: E402


class SP:
    def __init__(self, **k):
        self.__dict__.update(k)


class LLM:
    """vLLM's seed rule: sample i of a request gets seed + i. The answer names everything it depends on."""

    def __init__(self):
        self.seen = []

    def generate(self, prompts, params, lora_request=None):
        self.seen += list(zip(prompts, [p.n for p in params]))
        return [N(prompt=p, outputs=[N(text=f"{p}|{s.seed + i if s.seed is not None else None}|{s.temperature}|"
                                            f"{lora_request[k] if lora_request else None}") for i in range(s.n)])
                for k, (p, s) in enumerate(zip(prompts, params))]


@pytest.mark.parametrize("lora", [False, True])
def test_waves_return_what_a_normal_call_returns(lora):
    prompts, params, reqs = [], [], []
    for arm, n, temp in (("a", 4, 1.0), ("b", 2, 0.7), ("b", 1, 0.0), (None, 8, 0.3)):
        for i in range(5):
            prompts.append(f"p{i}")
            params.append(SP(n=n, temperature=temp, seed=4200126 + 7 * len(arm or "")))
            reqs.append(arm)
    before = [vars(p).copy() for p in params]
    want = LLM().generate(prompts, params, reqs if lora else None)
    llm = LLM()
    got = generate_waves(llm, prompts, params, reqs if lora else None)
    assert [[o.text for o in r.outputs] for r in got] == [[o.text for o in r.outputs] for r in want]
    assert [vars(p) for p in params] == before
    assert all(n == 1 for _, n in llm.seen) and len(llm.seen) == 5 * (4 + 2 + 1 + 8)
    # every problem's first sample is asked for before any second sample
    assert [p for p, _ in llm.seen[:20]] == prompts and [p for p, _ in llm.seen[20:35]] == prompts[:10] + prompts[15:]


@pytest.mark.parametrize("waves", [False, True])
def test_greedy_requests_never_share_a_batch_with_sampled_ones(waves):
    prompts = [f"p{i}" for i in range(6)] * 3
    params = [SP(n=1 if t == 0 else 3, temperature=t, seed=None) for t in (0.7, 0, 1.0) for _ in range(6)]
    reqs = ["a", None] * 9
    want = LLM().generate(prompts, params, reqs)
    batches = []

    class Spy(LLM):
        def generate(self, p, s, lora_request=None):
            batches.append({x.temperature == 0 for x in s})
            return super().generate(p, s, lora_request)

    got = generate(Spy(), prompts, params, reqs, waves=waves)
    assert batches == [{True}, {False}]
    assert [[o.text for o in r.outputs] for r in got] == [[o.text for o in r.outputs] for r in want]
    batches.clear()
    generate(Spy(), prompts[:6], params[:6], waves=waves)
    assert batches == [{False}]


def test_a_mixed_up_engine_is_noticed():
    class Shuffled(LLM):
        def generate(self, *a, **k):
            return super().generate(*a, **k)[::-1]

    with pytest.raises(RuntimeError):
        generate_waves(Shuffled(), ["p0", "p1"], [SP(n=2, temperature=1.0, seed=1)] * 2)


@pytest.mark.parametrize("k,m", [(0, 112), (0, 512), (0, 3), (1, 112), (3, 40), (1, 512), (1, 8), (2, 1)])
def test_schedule_covers_every_batch_size_once(k, m):
    s = schedule(k, m)
    assert s[0][0] == 1 and s[-1][1:] == (m, k)
    assert all(a[1] + 1 == b[0] and a[2] >= b[2] for a, b in zip(s, s[1:]))
    assert speculation(None, m) == {} and speculation(k, m)["speculative_config"]["method"] == "suffix"


def test_moving_embeddings_to_host(monkeypatch):
    torch = pytest.importorskip("torch")
    from src.eval_harness.rast_vllm import embeddings_to_host

    monkeypatch.setitem(sys.modules, "vllm", N())
    monkeypatch.setitem(sys.modules, "vllm.utils", N())
    monkeypatch.setitem(sys.modules, "vllm.utils.torch_utils", N(get_accelerator_view_from_cpu_tensor=lambda t: t))
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda t: t)
    e, h = torch.nn.Embedding(50, 8), torch.nn.Linear(8, 50, bias=False)
    m, ids = N(model=N(embed_tokens=e), lm_head=h), torch.tensor([[3, 49, 0]])
    want = e(ids).clone()
    assert embeddings_to_host(m) == 50 * 8 * 4
    assert torch.equal(e(ids), want) and torch.equal(e.host_copy, e.weight.data)
    with pytest.raises(ValueError, match="ties"):
        embeddings_to_host(N(model=N(embed_tokens=e), lm_head=e))
