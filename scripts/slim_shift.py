"""Slim copy of a cached shift for scripts/universal_probe.py: python scripts/slim_shift.py PAIR CACHE.pt OUT_FOLDER"""
import sys, json, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]
import compile_v2 as cv
from src.compiler.cross_shift import token_bytes
pair, f, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]); out.mkdir(exist_ok=True); t = time.time()
tok = cv.tokenizer(pair, "student")
seqs = torch.load(ROOT/f, weights_only=False, mmap=True)
print(len(seqs), {k: (tuple(v.shape), str(v.dtype)) if hasattr(v, "shape") else v for k, v in seqs[0].items()}, flush=True)
seqs, a = cv.clean(seqs, 2048); seqs, b = cv.cut_after_box(seqs, tok); print(a, b, time.time()-t, flush=True)
T = sum(len(q["lp_m2"]) for q in seqs); K = seqs[0]["lp_m2"].shape[1]
mm = {k: np.lib.format.open_memmap(out/f"{k}.npy", "w+", dt, (T, K)) for k, dt in (("top", np.int32), ("host", np.float16), ("tbase", np.float16), ("trl", np.float16))}
ent, off, prompt, plen, ids, idoff, i = np.zeros(T, np.float32), [0], [], [], [], [0], 0
for q in seqs:
    n = len(q["lp_m2"]); s = slice(i, i+n); i += n
    for k, src in (("top", "top_idx"), ("host", "lp_m2"), ("tbase", "lp_m1_base"), ("trl", "lp_m1_rl")): mm[k][s] = q[src].float().numpy() if k != "top" else q[src].numpy()
    ent[s] = q["ent_m2"].float().numpy(); off.append(i); prompt.append(int(q["prompt_idx"])); plen.append(int(q["p_len"])); ids.append(q["ids"].numpy().astype(np.int32)); idoff.append(idoff[-1]+len(ids[-1]))
for m in mm.values(): m.flush()
np.save(out/"shift.npy", np.round(np.clip(mm["trl"].astype(np.float32) - mm["tbase"].astype(np.float32), -3, 3) * 256).astype(np.int16))
np.save(out/"ent.npy", ent); np.save(out/"off.npy", np.array(off)); np.save(out/"prompt.npy", np.array(prompt)); np.save(out/"plen.npy", np.array(plen)); np.save(out/"ids.npy", np.concatenate(ids)); np.save(out/"idoff.npy", np.array(idoff))
names = token_bytes(tok)
(out.parent/"student_token_bytes_hex.json").write_text(json.dumps([None if n is None else n.hex() for n in names]))
print("done", len(seqs), "answers", T, "tokens", round(time.time()-t), "s; ids - plen == steps:", all(len(x)-p == n for x, p, n in zip(ids, plen, np.diff(off))))
