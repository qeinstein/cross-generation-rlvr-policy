"""Decode-time RAST as one vLLM model: student, teacher RL and teacher base run side by side in the same engine.

Same formula as src/eval_harness/rast.py, but with vLLM's paged KV cache and continuous batching. The three models'
hidden states are concatenated by forward() and split again in compute_logits(), where the shift is added.

One difference from rast.py: tokens only the student knows (Qwen3's <think> and similar) are fed to the teachers as
token 0 instead of being masked out, because vLLM has no per-token attention mask. They do not occur with our prompt;
run_rast.py counts them and says so if they do.
"""

from __future__ import annotations

import copy
import os
from itertools import groupby

import torch
from torch import nn

ROLES = ("student", "rl", "base")


def build_llm(student: str, teacher_rl: str, teacher_base: str, *, lam: float, shared_vocab: int, host_embed: bool = False,
              dtype: str = "bfloat16", clip: float = 0.0, top: int = 0, **kw):
    """A vLLM engine that samples from the RAST distribution."""
    # The model class is registered in this process only, so the engine has to live here too.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, ModelRegistry

    ModelRegistry.register_model("RastForCausalLM", RastForCausalLM)
    rast = {"rl": teacher_rl, "base": teacher_base, "lam": lam, "shared_vocab": shared_vocab,
            "host_embed": host_embed, "clip": clip, "top": top}
    return LLM(model=student, dtype=dtype, enable_prefix_caching=True,
               hf_overrides={"architectures": ["RastForCausalLM"], "rast": rast}, **kw)


class RastForCausalLM(nn.Module):
    def __init__(self, *, vllm_config, prefix: str = ""):
        super().__init__()
        from transformers import AutoConfig
        from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
        from vllm.model_executor.models.utils import init_vllm_registered_model

        cfg = vllm_config.model_config.hf_config
        self.config, self.rast = cfg, dict(cfg.rast)
        own = copy.deepcopy(cfg)
        own.architectures = [{"qwen3": "Qwen3ForCausalLM", "qwen2": "Qwen2ForCausalLM"}[cfg.model_type]]
        cfgs = {"student": own, "rl": AutoConfig.from_pretrained(self.rast["rl"]),
                "base": AutoConfig.from_pretrained(self.rast["base"])}
        for role in ROLES:
            setattr(self, role, init_vllm_registered_model(
                vllm_config, prefix=role, hf_config=cfgs[role], architectures=cfgs[role].architectures))
        self.sizes = [cfgs[r].hidden_size for r in ROLES]
        self.secondary_weights = [
            DefaultModelLoader.Source(model_or_path=self.rast[r], revision=None, prefix=f"{r}.") for r in ROLES[1:]]

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.student.embed_input_ids(input_ids)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        known = input_ids.masked_fill(input_ids >= self.rast["shared_vocab"], 0)
        return torch.cat([self.student(input_ids, positions), self.rl(known, positions),
                          self.base(known, positions)], -1)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        from src.eval_harness.rast import rast_logits

        lg = [getattr(self, r).compute_logits(h) for r, h in zip(ROLES, hidden_states.split(self.sizes, -1))]
        return rast_logits(*lg, lam=self.rast["lam"], shared_vocab=self.rast["shared_vocab"],
                           clip=self.rast["clip"], top=self.rast["top"])

    def load_weights(self, weights) -> set[str]:
        def role(item) -> str:
            head = item[0].split(".", 1)[0]
            return head if head in ROLES else "student"  # the main checkpoint's names carry no prefix

        loaded: set[str] = set()
        for r, part in groupby(weights, key=role):  # sources arrive one after another
            names = getattr(self, r).load_weights((n.removeprefix(f"{r}."), w) for n, w in part)
            loaded |= {f"{r}.{n}" for n in names}
        if self.rast.get("host_embed"):  # inside the loading window, so vLLM gives the freed memory to the KV cache
            for r in ROLES[1:]:
                embeddings_to_host(getattr(self, r))
        return loaded


def embeddings_to_host(model) -> int:
    """Move an input embedding table to pinned host memory; the GPU reads the few rows it needs over PCIe.

    Only for models whose output layer has its own weights: a tied table is read in full at every step.
    Returns the bytes freed on the GPU.
    """
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    emb, head = model.model.embed_tokens, model.lm_head
    w = emb.weight
    if head is emb or head.weight is w or head.weight.data_ptr() == w.data_ptr():
        raise ValueError("this model ties its output layer to the embedding table")
    host = w.data.cpu().pin_memory()
    view = get_accelerator_view_from_cpu_tensor(host)
    if view.shape != w.shape or view.dtype != w.dtype or view.device != w.device:
        raise RuntimeError(f"host view is {view.shape} {view.dtype} {view.device}")
    probe = torch.tensor([0, 1, w.shape[0] - 1], device=w.device)
    want = w.data[probe].clone()
    emb.host_copy = host  # keeps the pinned memory alive
    w.data = view
    if not torch.equal(w.data[probe], want):
        raise RuntimeError("the embedding table changed while moving to host memory")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return host.numel() * host.element_size()
