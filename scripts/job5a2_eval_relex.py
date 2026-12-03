# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.4.0",
#   "transformers>=4.51.0",
#   "datasets>=3.0.0",
#   "accelerate>=1.0.0",
#   "huggingface_hub>=0.30.0",
#   "numpy>=1.26.0",
# ]
# ///
"""Standalone eval for already-uploaded ckpt:qwen3_4b_relex_25_s42/final on MATH-500, AMC23, AIME 25/26 (2048 tok)."""
import json, math, re, shutil, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

def extract_boxed(text):
    idx = text.rfind("\\boxed{")
    if idx == -1: return None
    d, st = 0, idx + 7
    for i in range(st, len(text)):
        if text[i] == "{": d += 1
        elif text[i] == "}":
            if d == 0: return text[st:i].strip()
            d -= 1
    return None

def norm(ans):
    if not ans: return ""
    s = str(ans).strip().replace("\\left","").replace("\\right","").replace("\\$","").replace("$","").replace(",","").replace(" ","")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    return s.replace("\\dfrac","\\frac").replace("\\tfrac","\\frac").strip(".")

def match(p, g):
    p, g = norm(p), norm(g)
    if not p or not g: return False
    if p == g: return True
    try:
        def tf(x):
            m = re.fullmatch(r"-?\\frac\{(-?\d+)\}\{(-?\d+)\}", x)
            if m: v = float(m.group(1))/float(m.group(2)); return -v if x.startswith("-") else v
            return float(x)
        pf, gf = tf(p), tf(g)
        if pf is not None and gf is not None: return math.isclose(pf, gf, rel_tol=1e-4, abs_tol=1e-4)
    except Exception: pass
    return False

def fmt(p):
    return f"Solve the following math problem step by step. Put your final answer within \\boxed{{}}.\n\nProblem: {p}\n\nSolution:"

def p_at_k(n, c, k):
    return 1.0 if n - c < k else 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))

@torch.inference_mode()
def eval_bench(model, tok, prompts, golds, levels, n_samples, max_new_tokens, batch_size, device, measure_entropy=False):
    tok.padding_side = "left"
    flat_p = [p for p in prompts for _ in range(n_samples)]
    flat_out, ent_sum, ent_toks = [], 0.0, 0
    for st in range(0, len(flat_p), batch_size):
        enc = tok(flat_p[st:st+batch_size], return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
        in_len = enc["input_ids"].shape[1]
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7, top_p=0.95, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        gen_ids = out[:, in_len:]
        flat_out.extend(tok.batch_decode(gen_ids, skip_special_tokens=True))
        if measure_entropy:
            n_sub, max_g = min(4, out.shape[0]), min(256, gen_ids.shape[1])
            if max_g > 1:
                sub_ids = out[:n_sub, :in_len+max_g]
                sub_gen = sub_ids[:, in_len:]
                valid_gen = torch.zeros_like(sub_gen, dtype=torch.bool)
                for r in range(n_sub):
                    ep = (sub_gen[r] == tok.eos_token_id).nonzero(as_tuple=True)[0]
                    valid_gen[r, :(int(ep[0].item())+1 if len(ep)>0 else max_g)] = True
                sub_mask = torch.cat([enc["attention_mask"][:n_sub], valid_gen.long()], dim=1)
                lp = F.log_softmax(model(input_ids=sub_ids, attention_mask=sub_mask).logits[:, in_len-1:-1, :].float(), dim=-1)
                ent = -(lp.exp()*lp).sum(dim=-1)
                ent_sum += float((ent * valid_gen.float()).sum().item())
                ent_toks += int(valid_gen.sum().item())
    grouped = [flat_out[i*n_samples:(i+1)*n_samples] for i in range(len(prompts))]
    counts = [sum(match(extract_boxed(r), g) for r in resps) for resps, g in zip(grouped, golds)]
    res = {"n_problems": len(prompts), "n_samples": n_samples, "avg_at_k": round(float(np.mean([c/n_samples for c in counts])), 4), "pass_at_1": round(float(np.mean([p_at_k(n_samples,c,1) for c in counts])), 4), "pass_at_4": round(float(np.mean([p_at_k(n_samples,c,min(4,n_samples)) for c in counts])), 4), "pass_at_k": round(float(np.mean([p_at_k(n_samples,c,n_samples) for c in counts])), 4)}
    if levels is not None:
        hard = [c for c, l in zip(counts, levels) if l >= 4]
        res["hard_L4_5_avg_at_k"] = round(float(np.mean([c/n_samples for c in hard])), 4)
        res["hard_L4_5_pass_at_k"] = round(float(np.mean([p_at_k(n_samples,c,n_samples) for c in hard])), 4)
    if ent_toks > 0:
        res["sample_mean_entropy"] = round(ent_sum/ent_toks, 4)
        res["entropy_valid_tokens"] = ent_toks
    return res

def main():
    hf_repo = "Fluxx08/res-opd-artifacts"
    device = "cuda"
    t0 = time.time()
    prev = json.load(open(hf_hub_download(hf_repo, "evals/phase5a_4b_baselines_eval.json", repo_type="dataset")))

    m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    by_lvl = defaultdict(list)
    for row in m500: by_lvl[int(row["level"])].append(row)
    m500_sel = [r for lvl in sorted(by_lvl) for r in by_lvl[lvl][:30]]
    amc = list(load_dataset("math-ai/amc23", split="test"))
    aime = list(load_dataset("MathArena/aime_2025", split="train")) + list(load_dataset("MathArena/aime_2026", split="train"))

    ckpt_rel = "checkpoints/qwen3_4b_relex_25_s42/final"
    dl = snapshot_download(repo_id=hf_repo, repo_type="dataset", allow_patterns=[f"{ckpt_rel}/*"], local_dir="/tmp/eval_4b_relex")
    ckpt_path = str(Path(dl) / ckpt_rel)
    tok = AutoTokenizer.from_pretrained(ckpt_path, trust_remote_code=True)
    if tok.pad_token_id is None: tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(ckpt_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device)
    model.eval()
    torch.manual_seed(42); np.random.seed(42)

    ev = {
        "math500": eval_bench(model, tok, [fmt(r["problem"]) for r in m500_sel], [str(r["answer"]) for r in m500_sel], [int(r["level"]) for r in m500_sel], 8, 768, 160, device, True),
        "amc23": eval_bench(model, tok, [fmt(r["question"]) for r in amc], [str(r["answer"]) for r in amc], None, 16, 768, 160, device, False),
        "aime_25_26": eval_bench(model, tok, [fmt(r["problem"]) for r in aime], [str(r["answer"]) for r in aime], None, 8, 2048, 80, device, False),
        "eval_sec": round(time.time() - t0, 1),
    }
    prev["results"]["qwen3_4b_relex_25_s42"] = ev
    prev["meta"]["relex_rank1_explained_variance"] = 0.976
    with open("/tmp/phase5a_4b_baselines_eval.json", "w") as f:
        json.dump(prev, f, indent=2)
    HfApi().upload_file(path_or_fileobj="/tmp/phase5a_4b_baselines_eval.json", path_in_repo="evals/phase5a_4b_baselines_eval.json", repo_id=hf_repo, repo_type="dataset")
    print(f"-> 4B RELEX 25%: MATH={ev['math500']['avg_at_k']:.3f}/{ev['math500']['pass_at_k']:.3f} (Hard {ev['math500']['hard_L4_5_avg_at_k']:.3f}/{ev['math500']['hard_L4_5_pass_at_k']:.3f}) | AMC={ev['amc23']['avg_at_k']:.3f}/{ev['amc23']['pass_at_k']:.3f} | AIME={ev['aime_25_26']['avg_at_k']:.3f}/{ev['aime_25_26']['pass_at_k']:.3f} | H={ev['math500']['sample_mean_entropy']}", flush=True)

if __name__ == "__main__":
    main()
