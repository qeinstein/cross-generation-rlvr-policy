"""The teacher's shift at a student's candidate tokens when the two use different tokenizers or different prompts.

Student and teacher read the same answer text, each after its own prompt and in its own tokens. Both must be byte-level
BPE (Qwen, Llama 3, OLMo), so every ordinary token stands for a known string of bytes and positions can be matched
exactly:

  position   student token t is scored where the teacher has read exactly the bytes before t. If no teacher token ends
             there, the position gets no shift.
  candidate  a student token is scored as the teacher token with the same bytes, or else as the first teacher token of
             its text ("123" as "1" for a digit-by-digit teacher). A single digit means "a number starting with it"
             when the teacher packs several digits into one token. All stop tokens count as one event: "stop here".
  unmapped   the few candidates with neither (parts of one character) get the average shift of the others, which leaves
             their share of the student's probability unchanged (Proposition 2). See `fill_unmapped`.
"""

from __future__ import annotations

import torch

STOP_TOKENS = ("<|im_end|>", "<|endoftext|>", "<|end_of_text|>", "<|eot_id|>")
STOP, UNMAPPED = -2, -1
DIGIT = -10  # DIGIT - d: any teacher token made of digits that starts with d


def stop_ids(tok) -> list[int]:
    vocab = tok.get_vocab()
    return [vocab[s] for s in STOP_TOKENS if s in vocab]


def _byte_decoder() -> dict[str, int]:
    """Inverse of GPT-2's byte-to-character table, which every byte-level BPE vocabulary uses."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in set(keep)]
    return {chr(b): b for b in keep} | {chr(256 + i): b for i, b in enumerate(rest)}


def token_bytes(tok) -> list[bytes | None]:
    """The bytes of every token id; None for special and added tokens."""
    dec, added = _byte_decoder(), set(tok.added_tokens_decoder)
    out: list[bytes | None] = [None] * (max(tok.get_vocab().values()) + 1)
    for s, i in tok.get_vocab().items():
        if i not in added:
            if any(c not in dec for c in s):
                raise ValueError(f"not a byte-level vocabulary: token {i} is {s!r}")
            out[i] = bytes(dec[c] for c in s)
    return out


def candidate_map(stu_tok, tea_tok) -> torch.Tensor:
    """Student id -> teacher id, STOP, UNMAPPED or DIGIT - d."""
    stu, tea = token_bytes(stu_tok), token_bytes(tea_tok)
    same = {b: i for i, b in reversed(list(enumerate(tea))) if b}
    out = torch.full((len(stu),), UNMAPPED, dtype=torch.long)
    todo: list[tuple[int, str, bytes]] = []
    for i, b in enumerate(stu):
        if not b:
            continue
        if b in same:
            out[i] = same[b]
            continue
        try:
            todo.append((i, b.decode("utf-8"), b))
        except UnicodeDecodeError:
            pass
    if todo:
        for (i, _, b), ids in zip(todo, tea_tok([t for _, t, _ in todo], add_special_tokens=False)["input_ids"]):
            if ids and tea[ids[0]] and b.startswith(tea[ids[0]]):
                out[i] = ids[0]
    if any(b and len(b) > 1 and b.isdigit() for b in tea):
        for i, b in enumerate(stu):
            if b and len(b) == 1 and b.isdigit():
                out[i] = DIGIT - int(b)
    out[stop_ids(stu_tok)] = STOP
    return out


def align(ids: list[int], stu_bytes: list, tea_bytes: list, tea_tok) -> tuple[list[int], list[int]]:
    """Teacher tokens of an answer, and for each student token how many of them come before it (-1: no such point)."""
    ends, text = [0], b""
    for t in ids:  # the bytes before each token; a special token ends the shared text
        b = stu_bytes[t] if t < len(stu_bytes) else None
        if b is None:
            break
        text += b
        ends.append(len(text))
    # an answer cut inside a character would be re-encoded with a replacement mark
    s = text.decode("utf-8", errors="ignore")
    tea = tea_tok(s, add_special_tokens=False)["input_ids"]
    at, pos, good = {0: 0}, 0, 0
    for n, t in enumerate(tea, 1):
        b = tea_bytes[t]
        if b is None or text[pos:pos + len(b)] != b:  # the tokenizer changed the text (Unicode normalisation)
            break
        pos, good = pos + len(b), n
        at[pos] = n
    where = [at.get(e, -1) for e in ends[:len(ids)]]
    return tea[:good], where + [-1] * (len(ids) - len(where))


@torch.inference_mode()
def score_teacher(model, seqs: list[dict], key: str, tea_tok, *, batch_size: int, device: str) -> None:
    """seqs[i][key]: the teacher's log-probs at `tea_cand` (T, K), read at positions `tea_pos` (T,)."""
    from .offline_compiler import resolve_text_backbone_and_lm_head

    backbone, head = resolve_text_backbone_and_lm_head(model)
    stops, numbers = stop_ids(tea_tok), {}
    for t, b in enumerate(token_bytes(tea_tok)):
        if b and b.isdigit():
            numbers.setdefault(DIGIT - int(b[:1]), []).append(t)
    # events that several teacher tokens can express: their probabilities add up
    events = {code: torch.tensor(ids, device=device) for code, ids in {STOP: stops, **numbers}.items()}
    for i in range(len(seqs)):
        seqs[i][key] = torch.zeros(seqs[i]["tea_cand"].shape)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]["tea_ids"]))
    for st in range(0, len(order), batch_size):
        idx = order[st:st + batch_size]
        inp = torch.full((len(idx), max(len(seqs[i]["tea_ids"]) for i in idx)), stops[0], dtype=torch.long)
        for b, i in enumerate(idx):
            inp[b, :len(seqs[i]["tea_ids"])] = seqs[i]["tea_ids"]
        # right padding cannot influence earlier positions of a causal model, so no mask is needed
        h = backbone(input_ids=inp.to(device), use_cache=False).last_hidden_state
        for b, i in enumerate(idx):
            t = (seqs[i]["tea_pos"] >= 0).nonzero()[:, 0]
            for c in t.split(1024):
                lp = torch.log_softmax(head(h[b, seqs[i]["tea_pos"][c].to(device)]).float(), -1)
                cand = seqs[i]["tea_cand"][c].to(device)
                got = lp.gather(-1, cand.clamp_min(0))
                for code, ids in events.items():
                    got = torch.where(cand == code, lp[:, ids].logsumexp(-1, keepdim=True), got)
                seqs[i][key][c] = torch.where(cand == UNMAPPED, 0.0, got).cpu()


def prepare(seqs: list[dict], stu_tok, tea_tok, tea_prompts: list[str]) -> dict:
    """Add the teacher's tokens, positions and candidates to answers that already have `top_idx`."""
    stu_b, tea_b, table = token_bytes(stu_tok), token_bytes(tea_tok), candidate_map(stu_tok, tea_tok)
    n = lost = 0
    for q, prompt in zip(seqs, tea_prompts):
        p = tea_tok(prompt)["input_ids"]
        tea, where = align(q["ids"][q["p_len"]:].tolist(), stu_b, tea_b, tea_tok)
        w = torch.tensor(where)
        q["tea_ids"] = torch.tensor(p + tea)
        q["tea_pos"] = torch.where(w >= 0, w + len(p) - 1, -1)
        top = q["top_idx"].long()
        q["tea_cand"] = torch.where(top < len(table), table[top.clamp_max(len(table) - 1)], UNMAPPED)
        q["tea_cand"][w < 0] = UNMAPPED
        q["mapped"] = q["tea_cand"] != UNMAPPED
        n, lost = n + len(w), lost + int((w < 0).sum())
    mass = torch.cat([(q["lp_m2"].float().exp() * q["mapped"]).sum(-1)[q["tea_pos"] >= 0] for q in seqs])
    return {"positions_without_a_shift": round(lost / n, 4), "student_mass_mapped": round(float(mass.mean()), 4)}


def fill_unmapped(seqs: list[dict], clip: float) -> list[dict]:
    """Give unmapped candidates the shift that keeps their total probability unchanged after clipping."""
    out = []
    for q in seqs:
        d = (q["lp_m1_rl"] - q["lp_m1_base"]).float().clamp(-clip, clip)
        lp = q["lp_m2"].float().masked_fill(~q["mapped"], -1e9)
        c = (lp + d).logsumexp(-1, keepdim=True) - lp.logsumexp(-1, keepdim=True)
        c = torch.where(q["mapped"].any(-1, keepdim=True), c, 0.0)
        out.append({**q, "lp_m1_rl": torch.where(q["mapped"], q["lp_m1_rl"], q["lp_m1_base"] + c)})
    return out
