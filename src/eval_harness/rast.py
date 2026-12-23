"""Decode-time RAST (arXiv 2506.15710): student logits + lam * (teacher_RL logits - teacher_base logits).

This is the reference the compiled adapter is measured against, so it follows the paper: the shift covers the whole
shared vocabulary, unclipped, at every step, before temperature and top-p. Runs three models side by side in
transformers, each on its own device if needed.
"""

from __future__ import annotations

from typing import Callable, Sequence

import torch


def rast_logits(student: torch.Tensor, teacher_rl: torch.Tensor, teacher_base: torch.Tensor, *,
                lam: float, shared_vocab: int, clip: float = 0.0, top: int = 0) -> torch.Tensor:
    """Shifted next-token logits, shape (B, V_student). lam=0 returns the student's logits unchanged.

    The teachers' logits are normalised first. That is identical to the raw-logit formula when every token is
    shared, and keeps student-only tokens (which get no shift) on a comparable scale when some are not.
    """
    # clip and top (0 = off, the published method) give the compiler's training target instead: the shift limited to
    # +-clip, and only the student's `top` most likely shared tokens can be chosen.
    if lam == 0.0:
        return student.float()
    out = student.float().clone()
    n = shared_vocab
    rl = torch.log_softmax(teacher_rl[:, :n].float(), -1).to(out.device)
    base = torch.log_softmax(teacher_base[:, :n].float(), -1).to(out.device)
    shift = lam * (rl - base)
    out[:, :n] += shift.clamp(-clip, clip) if clip else shift
    if top:
        keep = student[:, :n].float().topk(top, dim=-1).indices.to(out.device)
        out = torch.full_like(out, float("-inf")).scatter(-1, keep, out.gather(-1, keep))
    return out


def sample_token(logits: torch.Tensor, *, temperature: float, top_p: float,
                 generator: torch.Generator | None = None) -> torch.Tensor:
    """Greedy at temperature 0, otherwise temperature then nucleus sampling (same order as vLLM)."""
    if temperature <= 0.0:
        return logits.argmax(-1)
    probs = torch.softmax(logits / temperature, -1)
    p, idx = probs.sort(-1, descending=True)
    p = p.masked_fill(p.cumsum(-1) - p >= top_p, 0.0)  # keeps the token that crosses top_p
    return idx.gather(-1, torch.multinomial(p, 1, generator=generator)).squeeze(-1)


class _Stepper:
    """One model with its own KV cache over a left-padded batch."""

    def __init__(self, model, vocab_limit: int | None):
        self.model, self.limit, self.cache = model, vocab_limit, None
        self.device = next(model.parameters()).device

    def step(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        ids, mask = ids.to(self.device), mask.to(self.device)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
        if self.limit is not None:
            ids = ids.masked_fill(ids >= self.limit, 0)  # position is also masked out by the caller
        out = self.model(input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=self.cache,
                         use_cache=True, logits_to_keep=1)
        self.cache = out.past_key_values
        return out.logits[:, -1]

    def keep(self, rows: torch.Tensor) -> None:
        self.cache.batch_select_indices(rows.to(self.device))


@torch.inference_mode()
def generate_rast(student, teacher_rl, teacher_base, prompts: Sequence[Sequence[int]], *, lam: float,
                  shared_vocab: int, stop_ids: Sequence[int], max_new_tokens: int, temperature: float,
                  top_p: float = 0.95, seed: int = 0, on_step: Callable[[int, int], None] | None = None,
                  ) -> list[tuple[list[int], str]]:
    """Generate one response per prompt. Returns (token ids without the stop token, 'stop' | 'length')."""
    steppers = [_Stepper(student, None)]
    if lam != 0.0:
        steppers += [_Stepper(teacher_rl, shared_vocab), _Stepper(teacher_base, shared_vocab)]
    dev = steppers[0].device
    gen = torch.Generator(device=dev).manual_seed(seed)
    stops = torch.tensor(sorted(stop_ids), device=dev)

    width = max(len(p) for p in prompts)
    ids = torch.zeros(len(prompts), width, dtype=torch.long, device=dev)
    mask = torch.zeros_like(ids)
    for i, p in enumerate(prompts):
        ids[i, width - len(p):] = torch.tensor(list(p), device=dev)
        mask[i, width - len(p):] = 1
    # Student-only tokens are invisible to the teachers, as in the offline compiler.
    tmask = mask * (ids < shared_vocab)

    out: list[list[int]] = [[] for _ in prompts]
    finish = ["length"] * len(prompts)
    alive = torch.arange(len(prompts), device=dev)
    for t in range(max_new_tokens):
        lg = [s.step(ids, mask if k == 0 else tmask) for k, s in enumerate(steppers)]
        logits = rast_logits(lg[0], lg[1], lg[2], lam=lam, shared_vocab=shared_vocab) if lam != 0.0 else lg[0].float()
        tok = sample_token(logits, temperature=temperature, top_p=top_p, generator=gen)
        done = torch.isin(tok, stops)
        for r, tk, d in zip(alive.tolist(), tok.tolist(), done.tolist()):
            if d:
                finish[r] = "stop"
            else:
                out[r].append(tk)
        if done.any():
            rows = (~done).nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                break
            alive, tok, mask, tmask = alive[rows], tok[rows], mask[rows], tmask[rows]
            for s in steppers:
                s.keep(rows)
        ids = tok[:, None]
        mask = torch.cat([mask, torch.ones_like(ids)], 1)
        tmask = torch.cat([tmask, (ids < shared_vocab).long()], 1)
        if on_step is not None:
            on_step(t, len(alive))
    return list(zip(out, finish))
