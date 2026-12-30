"""The teacher's shift at a student's candidate tokens when the two use different tokenizers or different prompts.

Student and teacher read the same answer text, each after its own prompt and in its own tokens. Both must be byte-level
BPE (Qwen, Llama 3, OLMo), so every ordinary token stands for a known string of bytes and positions can be matched
exactly:

  position   student token t is scored where the teacher has read exactly the bytes before t. If no teacher token ends
             there, the position gets no shift.
  candidate  a student token is scored as the teacher token with the same bytes, or else as the first teacher token of
             its text ("123" as "1" for a digit-by-digit teacher). A single digit means "a number starting with it"
             when the teacher packs several digits into one token. All stop tokens count as one event: "stop here".
  numbers    a teacher that reads "123" as one token still says how likely "2" is after "1": the share of "12..." among
             the numbers that start with "1", at the place where the number begins. See `number_places`.
             A digit-by-digit teacher that reads "123" has said how likely every next digit was after "1" and "12", so the
             student's "12" and "15" get their own scores as far as they agree with the text. See `number_chain`.
  unmapped   the few candidates with neither (parts of one character) get the average shift of the others, which leaves
             their share of the student's probability unchanged (Proposition 2). See `fill_unmapped`.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Callable, Sequence

import torch

STOP_TOKENS = ("<|im_end|>", "<|endoftext|>", "<|end_of_text|>", "<|eot_id|>")
STOP, UNMAPPED = -2, -1
DIGIT = -10  # DIGIT - d: any teacher token made of digits that starts with d


def stop_ids(tok) -> list[int]:
    vocab = tok.get_vocab()
    return [vocab[s] for s in STOP_TOKENS if s in vocab] or [tok.eos_token_id]  # Mistral ends with </s>, which is ordinary text elsewhere


def own_stop(tok) -> int:
    """The stop token a base model writes by itself: Qwen's ends 229 of 229 finished answers with <|endoftext|>, none with
    <|im_end|>. A teacher's answer rewritten for it must end the same way, or DPO only learns to tell the two apart."""
    stops = stop_ids(tok)
    return tok.eos_token_id if tok.eos_token_id in stops else stops[0]


def _byte_decoder() -> dict[str, int]:
    """Inverse of GPT-2's byte-to-character table, which every byte-level BPE vocabulary uses."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in set(keep)]
    return {chr(b): b for b in keep} | {chr(256 + i): b for i, b in enumerate(rest)}


@lru_cache(maxsize=8)
def token_bytes(tok) -> list[bytes | None]:
    """The bytes of every token id; None for special and added tokens (Falcon3 adds newline and tab, which are ordinary text).
    Kept per tokenizer, because reading a vocabulary takes half a second and this is asked for every answer: do not change the list."""
    dec, added = _byte_decoder(), set(tok.added_tokens_decoder)
    out: list[bytes | None] = [None] * (max(tok.get_vocab().values()) + 1)
    if "<0x0A>" in tok.get_vocab():  # SentencePiece (Mistral 7B): a space is written as U+2581, a lone byte as <0xNN>
        for s, i in tok.get_vocab().items():
            if i not in added:
                out[i] = bytes([int(s[3:5], 16)]) if len(s) == 6 and s.startswith("<0x") else s.replace("\u2581", " ").encode()
        return out
    for s, i in tok.get_vocab().items():
        if i not in added or s in ("Ċ", "ĉ"):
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
    tea, rest = [], text
    while rest:
        try:
            good, bad = rest.decode("utf-8"), b""
        except UnicodeDecodeError as e:  # a stray byte: the teacher reads it as the token for that byte
            good, bad = rest[:e.start].decode("utf-8"), rest[e.start:e.end]
            if e.end == len(rest) and e.reason == "unexpected end of data":  # cut inside a character: leave the piece out
                rest, bad = rest[:e.start], b""
        tea += tea_tok(good, add_special_tokens=False, split_special_tokens=True)["input_ids"]  # a written "<|im_end|>" is text
        tea += [tea_bytes.index(bytes([x])) for x in bad]
        rest = rest[len(good.encode()) + len(bad):]
    at, pos, good = {0: 0}, 0, 0
    for n, t in enumerate(tea, 1):
        b = tea_bytes[t]
        if b is None or text[pos:pos + len(b)] != b:  # the tokenizer changed the text (Unicode normalisation)
            break
        pos, good = pos + len(b), n
        at[pos] = n
    where = [at.get(e, -1) for e in ends[:len(ids)]]
    return tea[:good], where + [-1] * (len(ids) - len(where))


def number_tokens(tok_bytes: list) -> dict[bytes, list[int]]:
    """Every start of a number -> the tokens made of digits that begin with it."""
    out: dict[bytes, list[int]] = {}
    for t, b in enumerate(tok_bytes):
        if b and b.isdigit():
            for k in range(1, len(b) + 1):
                out.setdefault(b[:k], []).append(t)
    return out


def number_chain(lp_at: Callable[[int], torch.Tensor], digit_ids: Sequence[int], text: bytes, cands: list[bytes], longest: int) -> list[float]:
    """Log-prob of packed numbers for a teacher that writes digit by digit.

    text: the digits that really follow; lp_at(j): the teacher's log-probs after the first j of them. A candidate is
    scored digit by digit while it agrees with the text, one digit beyond. One that the text spells out in full and that
    could have been longer also gets the probability that no further digit follows.
    """
    out = []
    for c in cands:
        total, j = 0.0, 0
        while j < len(c) and j <= len(text):
            total += float(lp_at(j)[digit_ids[c[j] - 48]])
            j += 1
            if text[:j] != c[:j]:
                break
        if j == len(c) < longest and text[:j] == c:
            more = float(lp_at(j)[list(digit_ids)].logsumexp(-1))
            total += float(torch.log1p(-torch.tensor(min(more, -1e-6)).exp()))
        out.append(total)
    return out


def number_places(ids: list[int], tea: list[int], stu_bytes: list, tea_bytes: list) -> list[tuple[int, bytes] | None]:
    """For a student that writes digit by digit and a teacher that packs up to three digits into one token.

    For each student token inside or right after an unfinished pack: how many teacher tokens come before the pack, and
    its digits so far. After "12" the teacher never writes "3" as the next token, so there too the pack must be asked.
    """
    longest = max(len(b) for b in tea_bytes if b and b.isdigit())
    inside, pos = {}, 0
    for n, t in enumerate(tea):
        b = tea_bytes[t]
        if b.isdigit():
            for k in range(1, len(b) + 1):
                if k < longest:
                    inside[pos + k] = (n, b[:k])
        pos += len(b)
    out, at = [], 0
    for t in ids:
        out.append(inside.get(at) if at <= pos else None)
        b = stu_bytes[t] if t < len(stu_bytes) else None
        if b is None:  # a special token ends the shared text; its own position still counts
            return out + [None] * (len(ids) - len(out))
        at += len(b)
    return out


@torch.inference_mode()
def score_teacher(model, seqs: list[dict], key: str, tea_tok, *, batch_size: int, device: str) -> None:
    """seqs[i][key]: the teacher's log-probs at `tea_cand` (T, K), read at positions `tea_pos` (T,)."""
    from .offline_compiler import resolve_text_backbone_and_lm_head

    backbone, head = resolve_text_backbone_and_lm_head(model)
    stops, numbers, tea_b = stop_ids(tea_tok), {}, token_bytes(tea_tok)
    packs = number_tokens(tea_b)
    digit_ids = [packs[str(d).encode()][0] for d in range(10)]
    longest = max((len(c) for q in seqs for *_, cs in q.get("tea_chain", []) for c in cs), default=0)
    for t, b in enumerate(tea_b):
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
            chain = seqs[i].get("tea_chain", [])
            starts = [int(seqs[i]["tea_pos"][t]) for t, *_ in chain]
            need = sorted({s + j for s, (_, text, *_) in zip(starts, chain) for j in range(min(len(text), longest) + 1)})
            if need:  # every place at once, and only the ten digits leave the GPU
                digits10 = torch.cat([torch.log_softmax(head(h[b, torch.tensor(c, device=device)]).float(), -1)[:, digit_ids]
                                      for c in (need[x:x + 1024] for x in range(0, len(need), 1024))]).cpu()
                row = {p: n for n, p in enumerate(need)}
                for s, (t, text, col, cands) in zip(starts, chain):
                    seqs[i][key][t, col] = torch.tensor(number_chain(lambda j: digits10[row[s + j]], range(10), text, cands, longest))
            places: dict[bytes, list[int]] = {}
            for t, place in enumerate(seqs[i].get("tea_num", [])):
                if place:
                    places.setdefault(place[1], []).append(t)
            for digits, rows in places.items():
                at = torch.tensor([seqs[i]["tea_num"][t][0] for t in rows], device=device)
                lp = torch.log_softmax(head(h[b, at]).float(), -1)
                begun = lp[:, packs[digits]].logsumexp(-1, keepdim=True)
                # the number ends here, and then the ordinary score, which is 0 inside a pack: the teacher never stood there
                ends = lp[:, packs[digits][:1]] - begun
                cand, old = seqs[i]["tea_cand"][rows].to(device), seqs[i][key][rows].to(device)
                got = torch.where(cand == UNMAPPED, 0.0, ends + old)
                for d in range(10):
                    more = lp[:, packs[digits + str(d).encode()]].logsumexp(-1, keepdim=True) - begun
                    got = torch.where(cand == DIGIT - d, more, got)
                seqs[i][key][rows] = got.cpu()


@torch.inference_mode()
def teacher_top(model, seqs: list[dict], k: int, stu_tok, tea_tok, *, batch_size: int, device: str) -> tuple[list, float]:
    """The RL teacher's k most likely tokens at every matched position, as student tokens with the same bytes.

    Where there is none (other bytes, a stop token, no matched position) the student's own first choice is repeated;
    repeats are dropped later. Also returns the teacher's mean probability on found tokens the student's list leaves out.
    """
    from .offline_compiler import resolve_text_backbone_and_lm_head

    backbone, head = resolve_text_backbone_and_lm_head(model)
    stu_b, tea_b, fill = token_bytes(stu_tok), token_bytes(tea_tok), stop_ids(tea_tok)[0]
    same = {b: i for i, b in reversed(list(enumerate(stu_b))) if b}
    back = torch.tensor([same.get(b, -1) if b else -1 for b in tea_b])
    out, missed, total = [q["top_idx"][:, :1].long().repeat(1, k) for q in seqs], 0.0, 0
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]["tea_ids"]))
    for st in range(0, len(order), batch_size):
        idx = order[st:st + batch_size]
        inp = torch.full((len(idx), max(len(seqs[i]["tea_ids"]) for i in idx)), fill, dtype=torch.long)
        for b, i in enumerate(idx):
            inp[b, :len(seqs[i]["tea_ids"])] = seqs[i]["tea_ids"]
        h = backbone(input_ids=inp.to(device), use_cache=False).last_hidden_state
        for b, i in enumerate(idx):
            for c in (seqs[i]["tea_pos"] >= 0).nonzero()[:, 0].split(1024):
                lp = torch.log_softmax(head(h[b, seqs[i]["tea_pos"][c].to(device)])[:, :len(tea_b)].float(), -1)
                p, t = (x.cpu() for x in lp.topk(k, dim=-1))
                got = back[t]
                new = (got[:, :, None] != seqs[i]["top_idx"][c].long()[:, None, :]).all(-1) & (got >= 0)
                missed, total = missed + float((p.exp() * new).sum()), total + len(c)
                out[i][c] = torch.where(got >= 0, got, out[i][c])
    return out, missed / max(1, total)


def prepare(seqs: list[dict], stu_tok, tea_tok, tea_prompts: list[str]) -> dict:
    """Add the teacher's tokens, positions and candidates to answers that already have `top_idx`."""
    stu_b, tea_b, table = token_bytes(stu_tok), token_bytes(tea_tok), candidate_map(stu_tok, tea_tok)
    pack = [any(b and len(b) > 1 and b.isdigit() for b in x) for x in (stu_b, tea_b)] == [False, True]
    # StableLM lists packed numbers but never writes them: one of them as a candidate would charge every digit for "no further digit"
    chain = [any(b and len(b) > 1 and b.isdigit() for b in x) for x in (stu_b, tea_b)] == [True, False] and len(stu_tok("1234", add_special_tokens=False)["input_ids"]) < 4
    n = lost = 0
    for q, prompt in zip(seqs, tea_prompts):
        p = tea_tok(prompt)["input_ids"]
        tea, where = align(q["ids"][q["p_len"]:].tolist(), stu_b, tea_b, tea_tok)
        w = torch.tensor(where)
        num = number_places(q["ids"][q["p_len"]:].tolist(), tea, stu_b, tea_b) if pack else [None] * len(where)
        q["tea_num"] = [(m[0] + len(p) - 1, m[1]) if m else None for m in num]
        gone = (w < 0) & ~torch.tensor([m is not None for m in num])
        q["tea_ids"] = torch.tensor(p + tea)
        q["tea_pos"] = torch.where(w >= 0, w + len(p) - 1, -1)
        top = q["top_idx"].long()
        q["tea_cand"] = torch.where(top < len(table), table[top.clamp_max(len(table) - 1)], UNMAPPED)
        q["tea_cand"][gone] = UNMAPPED
        q["mapped"] = q["tea_cand"] != UNMAPPED
        q["tea_chain"] = []
        for t in (w >= 0).nonzero()[:, 0].tolist() if chain else ():
            got = [(k, stu_b[c]) for k, c in enumerate(top[t].tolist()) if c < len(stu_b) and stu_b[c] and stu_b[c].isdigit()]
            if got:
                text = b""  # the digits that follow in the answer, at most as many as one student token can hold
                for x in tea[where[t]:where[t] + 3]:
                    if not tea_b[x].isdigit():
                        break
                    text += tea_b[x]
                q["tea_chain"].append((t, text, [k for k, _ in got], [b for _, b in got]))
        n, lost = n + len(w), lost + int(gone.sum())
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
        out.append({**q, "no_target": ~q["mapped"].any(-1), "lp_m1_rl": torch.where(q["mapped"], q["lp_m1_rl"], q["lp_m1_base"] + c)})
    return out
