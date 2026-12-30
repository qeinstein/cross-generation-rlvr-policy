"""The fused built-in adapter must give what the training code's adapter gives."""

import sys
from pathlib import Path
from types import SimpleNamespace as N

import pytest

torch = pytest.importorskip("torch")
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]

from src.compiler.rank_adapter import RankKLinear  # noqa: E402
from src.eval_harness import native_adapter as na  # noqa: E402

D, Q, K, F = 32, 40, 16, 48
SIZES = {"self_attn.q_proj": (D, Q), "self_attn.k_proj": (D, K), "self_attn.v_proj": (D, K), "self_attn.o_proj": (Q, D),
         "mlp.gate_proj": (D, F), "mlp.up_proj": (D, F), "mlp.down_proj": (F, D)}


class Fused(torch.nn.Module):
    """Like a vLLM linear layer: one weight for several projections, returns (output, bias)."""

    def __init__(self, w):
        super().__init__()
        self.weight = torch.nn.Parameter(w, requires_grad=False)

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight), None


def build(rank, tmp_path, n_layers=2, file_rank=None):
    torch.manual_seed(0)
    layers, ref, state = [], {}, {}
    for i in range(n_layers):
        layer = torch.nn.Module()
        layer.self_attn, layer.mlp = torch.nn.Module(), torch.nn.Module()
        for p, (a, b) in SIZES.items():
            lin = torch.nn.Linear(a, b, bias=False).to(torch.bfloat16)
            ad = RankKLinear(lin, rank=file_rank or rank)
            with torch.no_grad():
                ad.lora_B.normal_(std=0.02)
            ref[i, p] = ad
            state[f"model.layers.{i}.{p}"] = {"lora_A": ad.lora_A.detach(), "lora_B": ad.lora_B.detach()}
        for name, parts in na.FUSED.items():
            top, leaf = name.split(".")
            setattr(getattr(layer, top), leaf, Fused(torch.cat([ref[i, p].base.weight.data for p in parts])))
        layers.append(layer)
    torch.save(state, tmp_path / "a.pt")
    return N(model=N(layers=torch.nn.ModuleList(layers))), ref, state


@pytest.mark.parametrize("rank,file_rank", [(1, 1), (4, 4), (4, 1)])
def test_same_output_as_the_training_code(tmp_path, rank, file_rank):
    m, ref, _ = build(rank, tmp_path, file_rank=file_rank)
    assert na.attach(m, rank) == 8
    x = {d: torch.randn(5, 7, d, dtype=torch.bfloat16) for d in (D, Q, F)}

    def both(i, name, scale):
        parts = [ref[i, p] for p in na.FUSED[name]]
        for p in parts:
            p.scale = scale
        inp = x[parts[0].in_features]
        return m.model.layers[i].get_submodule(name)(inp)[0], torch.cat([p(inp) for p in parts], -1)

    for path, scale in ((None, 0.0), (tmp_path / "a.pt", 1.0), (None, 0.0), (tmp_path / "a.pt", 1.0)):
        na.load(m, path, rank)
        for i in range(2):
            for name in na.FUSED:
                got, want = both(i, name, scale)
                assert torch.allclose(got.float(), want.float(), atol=2e-2, rtol=2e-2), (i, name)
                if file_rank == rank == 1:
                    assert torch.equal(got, want), (i, name)
    na.load(m, tmp_path / "a.pt", rank)
    assert not torch.equal(*[both(0, "mlp.down_proj", s)[k] for s, k in ((1.0, 0), (0.0, 1))])  # it does something


def test_wrong_files_are_refused(tmp_path):
    m, _, state = build(1, tmp_path)
    na.attach(m, 1)
    torch.save({**state, "model.layers.9.mlp.up_proj": state["model.layers.0.mlp.up_proj"]}, tmp_path / "b.pt")
    with pytest.raises(ValueError, match="do not belong"):
        na.load(m, tmp_path / "b.pt", 1)
    m2, _, _ = build(1, tmp_path, file_rank=2)
    na.attach(m2, 1)
    with pytest.raises(ValueError, match="has shape"):
        na.load(m2, tmp_path / "a.pt", 1)


def test_requests_run_grouped_by_adapter_and_come_back_in_order():
    log = []

    class LLM:
        def apply_model(self, f):
            log.append("swap")

        def reset_prefix_cache(self):
            log.append("clear")
            return True

        def generate(self, prompts, params):
            log.append(list(prompts))
            return [f"{p}/{s}" for p, s in zip(prompts, params)]

    e = na.OneAdapterAtATime(LLM(), {"a": "a.pt", "b": "b.pt"}, 1)
    assert e.generate(list("wxyz"), [1, 2, 3, 4], ["a", None, "b", "a"]) == ["w/1", "x/2", "y/3", "z/4"]
    assert log == ["swap", "clear", ["w", "z"], "swap", "clear", ["x"], "swap", "clear", ["y"]]
    e.llm.reset_prefix_cache = lambda: False
    with pytest.raises(RuntimeError, match="prompt cache"):
        e.generate(["q"], 5, "a")
