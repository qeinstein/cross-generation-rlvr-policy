"""Faster sampling with unchanged output distributions: draft the next tokens from answers that are already finished.

Two parts that only work together:
  speculation()     vLLM's built-in suffix drafting. It proposes the next k tokens from this answer and from finished
                    ones, and the model accepts or rejects each by rejection sampling, so the distribution is unchanged.
                    (Seeded runs are no longer bitwise repeatable: which tokens were drafted depends on timing.)
  generate_waves()  sample 0 of every problem first, then sample 1, ... In the default order all samples of a problem
                    run side by side, so none is finished in time to be copied from.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

CORPUS_TOKENS = 1 << 22  # the latest ~7,000 answers; about 150 MB on the GPU


def schedule(k: int, max_seqs: int) -> list[tuple[int, int, int]]:
    """Draft k tokens when the engine is full and more as it empties: then the weights are read anyway.

    k = 0 drafts only while the last answers finish. That cannot slow down a full engine.
    """
    steps = ([(max_seqs // 16, 8), (max_seqs // 6, 5), (max_seqs // 2, 3), (max_seqs, k)] if k else
             [(max_seqs // 16, 8), (max_seqs // 4, 3), (max_seqs, 0)])
    out, start = [], 1
    for end, n in steps:
        if end >= start:
            out.append((start, end, max(n, k)))
            start = end + 1
    return out


def speculation(k: int | None, max_seqs: int, adaptive: bool = False) -> dict:
    """Extra arguments for vllm.LLM. k = None: no drafting. adaptive: vLLM picks the number to verify each step (no LoRA)."""
    if k is None:
        return {}
    spec = {"method": "suffix", "suffix_decoding_corpus_tokens": CORPUS_TOKENS}
    if adaptive:
        return {"speculative_config": {**spec, "num_speculative_tokens": max(8, k), "enable_adaptive_verification": True},
                "attention_backend": "TRITON_ATTN"}
    return {"speculative_config": {**spec, "num_speculative_tokens": max(8, k),
                                   "num_speculative_tokens_per_batch_size": schedule(k, max_seqs)}}


def graph_limits(k: int | None, max_seqs: int) -> dict:
    """Without this, an A100 has no CUDA graph above 512 tokens per step, i.e. 256 answers when one token is drafted."""
    return {"max_decode_cudagraph_capture_requests": max_seqs} if k is not None else {}


def generate(llm, prompts: list[str], params: list, lora_request: list | None = None, waves: bool = False) -> list:
    """llm.generate with greedy and sampled requests in separate calls, results in the order of `prompts`.

    vLLM 0.35 uses its fast top-p sampler only when no greedy request is in the batch (and none has its own seed). One
    T=0 answer still running makes every other answer sample at half speed.
    """
    out: list = [None] * len(prompts)
    for greedy in (True, False):
        idx = [i for i, p in enumerate(params) if (p.temperature == 0) == greedy]
        if not idx:
            continue
        reqs = [lora_request[i] for i in idx] if lora_request else None
        args = [prompts[i] for i in idx], [params[i] for i in idx]
        got = generate_waves(llm, *args, reqs) if waves and not greedy else llm.generate(*args, lora_request=reqs)
        if len(got) != len(idx):
            raise RuntimeError(f"{len(idx)} requests but {len(got)} answers")
        for i, o in zip(idx, got):
            out[i] = o
    return out


def generate_waves(llm, prompts: list[str], params: list, lora_request: list | None = None) -> list:
    """llm.generate(prompts, params, lora_request), run one sample per problem at a time.

    A request with a seed gives sample j the seed + j, exactly as vLLM does for n > 1. Returns objects with .outputs, in the order of `prompts`.
    """
    order = [(j, r) for j in range(max(p.n for p in params)) for r in range(len(prompts)) if j < params[r].n]
    subs = []
    for j, r in order:
        sp = copy.copy(params[r])
        sp.n = 1
        if getattr(sp, "seed", None) is not None:
            sp.seed += j
        subs.append(sp)
    outs = llm.generate([prompts[r] for _, r in order], subs,
                        lora_request=[lora_request[r] for _, r in order] if lora_request else None)
    if len(outs) != len(order):
        raise RuntimeError(f"{len(order)} requests but {len(outs)} answers")
    got: list[list] = [[None] * p.n for p in params]
    for (j, r), o in zip(order, outs):
        if len(o.outputs) != 1 or getattr(o, "prompt", prompts[r]) not in (None, prompts[r]):
            raise RuntimeError(f"answer {j} of request {r} came back for another prompt")
        got[r][j] = o.outputs[0]
    return [SimpleNamespace(outputs=g) for g in got]
