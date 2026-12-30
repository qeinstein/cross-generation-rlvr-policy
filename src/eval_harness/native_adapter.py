"""Qwen3 in vLLM with one low-rank adapter built into the model instead of vLLM's LoRA modules.

Why: vLLM refuses adaptive verification (choosing per step how many drafted tokens to check) together with LoRA. Here
the adapter is a few tensors that the model reads, so vLLM sees a plain model. One adapter is active at a time;
switching copies new values into the same tensors, so CUDA graphs stay valid, and clears the prompt cache.

vLLM fuses q/k/v and gate/up into one layer each, so their adapters become one adapter of rank 3r and 2r whose B matrix
is zero outside its own block. That is the same sum, computed the same way (bf16) as src/compiler/rank_adapter.py.
"""

from __future__ import annotations

import os

import torch

FUSED = {"self_attn.qkv_proj": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
         "self_attn.o_proj": ("self_attn.o_proj",),
         "mlp.gate_up_proj": ("mlp.gate_proj", "mlp.up_proj"),
         "mlp.down_proj": ("mlp.down_proj",)}


def fuse(parts: list[dict[str, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    """[(r, d_in), (d_out_i, r)] for each part -> one (sum r, d_in) and one (sum d_out_i, sum r)."""
    return (torch.cat([p["lora_A"] for p in parts]).float(), torch.block_diag(*[p["lora_B"].float() for p in parts]))


def _hook(module, args, output):
    x, (out, bias) = args[0], output
    h = x.reshape(-1, x.shape[-1]) @ module.adapter_A.t()
    return torch.addmm(out.reshape(-1, out.shape[-1]), h, module.adapter_B.t()).view_as(out), bias


def attach(model, rank: int) -> int:
    """Add an all-zero adapter to every layer of a loaded vLLM Qwen3 model."""
    n = 0
    for i, layer in enumerate(model.model.layers):
        for name, parts in FUSED.items():
            m = layer.get_submodule(name)
            w, r = m.weight, rank * len(parts)
            m.register_buffer("adapter_A", torch.zeros(r, w.shape[1], dtype=w.dtype, device=w.device), persistent=False)
            m.register_buffer("adapter_B", torch.zeros(w.shape[0], r, dtype=w.dtype, device=w.device), persistent=False)
            m.register_forward_hook(_hook)
            n += 1
    return n


def load(model, path: str | None, rank: int) -> int:
    """Copy an adapter file into the attached tensors (None: no adapter). Every tensor in the file must be used."""
    state = torch.load(path, map_location="cpu", weights_only=True) if path else {}
    used = 0
    for i, layer in enumerate(model.model.layers):
        for name, parts in FUSED.items():
            m = layer.get_submodule(name)
            if not path:
                m.adapter_B.zero_()
                continue
            a, b = fuse([state[f"model.layers.{i}.{p}"] for p in parts])
            r = a.shape[0]
            if r > m.adapter_A.shape[0] or a.shape[1] != m.adapter_A.shape[1] or b.shape[0] != m.adapter_B.shape[0]:
                raise ValueError(f"{path}: layer {i} {name} has shape {tuple(a.shape)} {tuple(b.shape)}")
            m.adapter_A.zero_()
            m.adapter_B.zero_()
            m.adapter_A[:r].copy_(a)
            m.adapter_B[:, :r].copy_(b)
            used += len(parts)
    if used != len(state):
        raise ValueError(f"{path}: {len(state) - used} adapter tensors do not belong to this model")
    return used


class OneAdapterAtATime:
    """Same generate() as vllm.LLM, except that lora_request is an adapter name (or None), or a list of them."""

    def __init__(self, llm, paths: dict[str, str], rank: int):
        self.llm, self.paths, self.rank, self.active = llm, paths, rank, None

    def __getattr__(self, name):
        return getattr(self.llm, name)

    def use(self, name: str | None) -> None:
        if name == self.active:
            return
        path, rank = self.paths[name] if name else None, self.rank
        self.llm.apply_model(lambda m: load(m, path, rank))
        self.active = name
        # Prompt states computed with the previous adapter must never be reused.
        if self.llm.reset_prefix_cache() is not True:
            raise RuntimeError("the prompt cache could not be cleared after switching adapters")

    def generate(self, prompts, params, lora_request=None):
        n = len(prompts)
        names = lora_request if isinstance(lora_request, list) else [lora_request] * n
        params = params if isinstance(params, list) else [params] * n
        out: list = [None] * n
        for name in dict.fromkeys(names):
            idx = [i for i, a in enumerate(names) if a == name]
            self.use(name)
            for i, o in zip(idx, self.llm.generate([prompts[i] for i in idx], [params[i] for i in idx])):
                out[i] = o
        return out


def build_llm(model: str, paths: dict[str, str], rank: int, *, host_embed: bool = False, llama: bool = False, qwen2: bool = False, **kw) -> OneAdapterAtATime:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # the class below exists in this process only
    from vllm import LLM, ModelRegistry
    if kw.get("tensor_parallel_size", 1) > 1:  # split over several cards, each with its own process, which would not know the class below
        if paths or host_embed:
            raise ValueError("an adapter cannot be added to a model that is split over several cards")
        # The engine's own all-reduce fails on Kaggle's T4s ("invalid argument"); NCCL does the same sum. SPLIT_ARCH names the engine's own Llama,
        # which a plug-in has to register in every process (scripts/kaggle_reads.py): "LlamaForCausalLM" alone means the Transformers code in 0.35.
        own = {"hf_overrides": {"architectures": [os.environ["SPLIT_ARCH"]]}} if os.environ.get("SPLIT_ARCH") else {}
        graphs = "NONE" if os.environ.get("SPLIT_EAGER") else "FULL_DECODE_ONLY"
        return OneAdapterAtATime(LLM(model=model, disable_custom_all_reduce=True, compilation_config={**kw.pop("compilation_config", {}), "mode": 0, "cudagraph_mode": graphs}, **own, **kw), paths, rank)
    if llama:  # the same layer names inside
        from vllm.model_executor.models.llama import LlamaForCausalLM as Base
    elif qwen2:  # Qwen2.5: vllm 0.35 has no class of its own for it any more; Qwen3's builds it when told so (as its qwen2_rm.py does). Same layer names.
        from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM, use_qwen2_attention

        class Base(Qwen3ForCausalLM):
            def __init__(self, *, vllm_config, prefix: str = ""):
                use_qwen2_attention(vllm_config.model_config.hf_config.get_text_config())
                super().__init__(vllm_config=vllm_config, prefix=prefix)
    else:
        from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM as Base

    class BuiltInAdapter(Base):
        def load_weights(self, weights):
            loaded = super().load_weights(weights)
            if paths:  # without files there is nothing to add
                attach(self, rank)
            if host_embed:
                from src.eval_harness.rast_vllm import embeddings_to_host

                embeddings_to_host(self)
            return loaded

    name = "LlamaBuiltInAdapter" if llama else "Qwen2BuiltInAdapter" if qwen2 else "Qwen3BuiltInAdapter"
    ModelRegistry.register_model(name, BuiltInAdapter)
    # Hooks and torch.compile do not mix; whole-step CUDA graphs do.
    comp = {**kw.pop("compilation_config", {}), "mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}
    return OneAdapterAtATime(LLM(model=model, hf_overrides={"architectures": [name]},
                                 compilation_config=comp, **kw), paths, rank)
