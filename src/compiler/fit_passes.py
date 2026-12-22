"""How one optimizer step is split into forward/backward passes. Changes speed and memory, never the summed gradient.

Every loss here is a sum over sequences divided by a total for the whole batch, so any split gives the same gradient
(up to floating-point order). Two choices follow:
  micro_batches()  group sequences of similar length, up to a number of padded tokens. A fixed count per pass wastes
                   1.5-1.8x on padding when batches are shuffled, and is sized for its longest sequence.
  PassMemory       checkpoint (recompute) only as many layers as this pass needs to fit in memory. Short passes: none.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch

PASS_COST = 150  # fixed cost of one pass, in tokens; only shifts the choice between a few near-equal splits


def micro_batches(lengths: Sequence[int], max_tokens: int) -> list[list[int]]:
    """Split range(len(lengths)) into groups of at most max_tokens padded tokens with the least total work.

    A sequence longer than max_tokens gets a group of its own.
    """
    idx = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    best, back = [0.0], [0]
    for j in range(1, len(idx) + 1):
        opts = []
        for i in range(j - 1, -1, -1):
            padded = (j - i) * lengths[idx[i]]
            if padded > max_tokens and j - i > 1:
                break
            opts.append((best[i] + padded + PASS_COST, i))
        c, i = min(opts)
        best.append(c)
        back.append(i)
    out, j = [], len(idx)
    while j:
        out.append(idx[back[j]:j])
        j = back[j]
    return out[::-1]


class PassMemory:
    """Sets, before each pass, how many decoder layers are checkpointed. Off (does nothing) when free_tokens is None."""

    def __init__(self, model, free_tokens: int | None):
        self.free_tokens = free_tokens
        self.layers = []
        if free_tokens is None:
            return
        if not getattr(model, "_rlvr_irg", False):
            model.enable_input_require_grads()
            model._rlvr_irg = True
        model.gradient_checkpointing_enable()
        self.layers = [m for m in model.modules() if type(m).__name__.endswith("DecoderLayer")]
        if not self.layers or not all(getattr(m, "gradient_checkpointing", False) for m in self.layers):
            raise ValueError("cannot checkpoint single layers of this model; use --grad-ckpt")

    def set(self, padded_tokens: int) -> int:
        n = 0
        if self.layers:
            n = math.ceil(len(self.layers) * max(0.0, 1.0 - self.free_tokens / max(1, padded_tokens)))
            for i, m in enumerate(self.layers):
                m.gradient_checkpointing = i < n
        return n


def measure_free_tokens(model, vocab: int, probe: int = 256, reserve: float = 0.85) -> int:
    """Padded tokens whose activations fit on the GPU without checkpointing, from the growth between two short passes."""
    was_training = model.training
    model.train()
    torch.cuda.empty_cache()
    used = []
    for n in (probe, 2 * probe):
        ids = torch.randint(0, vocab, (1, n), device="cuda")
        before = torch.cuda.memory_allocated()
        h = model.model(input_ids=ids, use_cache=False).last_hidden_state
        used.append(torch.cuda.memory_allocated() - before)
        h.float().pow(2).mean().backward()
        model.zero_grad(set_to_none=True)
        del h
    model.train(was_training)
    per_token = (used[1] - used[0]) / probe
    if per_token <= 0:
        raise RuntimeError(f"activation memory did not grow with length: {used}")
    free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    tokens = int(reserve * free / per_token)
    print(f"[fit] {per_token / 2**20:.2f} MiB of activations per token, {free / 2**30:.1f} GiB free: "
          f"{tokens} tokens fit without checkpointing", flush=True)
    return tokens
