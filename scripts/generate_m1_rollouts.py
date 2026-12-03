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
"""
Generate verified rejection-sampled rollouts from M1_RL (hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo)
on deduplicated MATH-lighteval train prompts and upload to Fluxx08/res-opd-artifacts.
Used by Off-Policy Rollout-SFT baseline (logged-rollout & fresh-rollout accounting).
"""

import argparse
import json
import math
import random
import re
import time

import torch
from datasets import load_dataset
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer


def extract_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    depth = 0
    start = idx + len("\\boxed{")
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            if depth == 0:
                return text[start:i].strip()
            depth -= 1
    return None


def normalize_answer(ans: str | None) -> str:
    if not ans:
        return ""
    s = ans.strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\$", "").replace("$", "").replace(",", "").replace(" ", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    return s.strip(".")


def answers_match(pred: str | None, gold: str) -> bool:
    p = normalize_answer(pred)
    g = normalize_answer(gold)
    if not p or not g:
        return False
    if p == g:
        return True
    try:
        def to_float(x: str) -> float | None:
            m = re.fullmatch(r"-?\\frac\{(-?\d+)\}\{(-?\d+)\}", x)
            if m:
                val = float(m.group(1)) / float(m.group(2))
                return -val if x.startswith("-") else val
            return float(x)

        pf, gf = to_float(p), to_float(g)
        if pf is not None and gf is not None:
            return math.isclose(pf, gf, rel_tol=1e-4, abs_tol=1e-4)
    except Exception:
        pass
    return False


def format_math_prompt(problem: str) -> str:
    return (
        "Solve the following math problem step by step. "
        "Put your final answer within \\boxed{}.\n\n"
        f"Problem: {problem}\n\nSolution:"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--m1-rl", default="hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo")
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--num-prompts", type=int, default=400)
    parser.add_argument("--samples-per-prompt", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    test_ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    test_problems = {re.sub(r"\s+", " ", r["problem"].strip()) for r in test_ds}
    train_ds = load_dataset("SevenAIGmbH/MATH-lighteval", "default", split="train")

    items = []
    for row in train_ds:
        prob_norm = re.sub(r"\s+", " ", row["problem"].strip())
        if prob_norm in test_problems:
            continue
        m = re.search(r"(\d+)", str(row.get("level", "Level 3")))
        lvl = int(m.group(1)) if m else 3
        if lvl < 2:
            continue
        gold = extract_boxed(row["solution"])
        if not gold:
            continue
        items.append({"prompt": format_math_prompt(row["problem"]), "gold": gold, "level": lvl})

    rng = random.Random(args.seed)
    rng.shuffle(items)
    items = items[: args.num_prompts]

    tok = AutoTokenizer.from_pretrained(args.m1_rl, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.m1_rl, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to("cuda")
    model.eval()

    flat_items = [x for x in items for _ in range(args.samples_per_prompt)]
    verified = []
    with torch.inference_mode():
        for start in range(0, len(flat_items), args.batch_size):
            batch = flat_items[start : start + args.batch_size]
            enc = tok([x["prompt"] for x in batch], return_tensors="pt", padding=True, truncation=True, max_length=768).to("cuda")
            in_len = enc["input_ids"].shape[1]
            out = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.95,
                pad_token_id=tok.pad_token_id,
            )
            texts = tok.batch_decode(out[:, in_len:], skip_special_tokens=True)
            for item, resp in zip(batch, texts):
                if answers_match(extract_boxed(resp), item["gold"]):
                    verified.append({"prompt": item["prompt"], "response": resp, "gold": item["gold"], "level": item["level"]})

    out_path = "/tmp/m1_rl_verified.jsonl"
    with open(out_path, "w") as f:
        for r in verified:
            f.write(json.dumps(r) + "\n")

    dt = time.time() - t0
    meta = {
        "m1_rl": args.m1_rl,
        "total_generated": len(flat_items),
        "total_verified": len(verified),
        "acceptance_rate": round(len(verified) / max(1, len(flat_items)), 4),
        "wall_sec": round(dt, 1),
        "estimated_a100_cost_usd": round((dt / 3600.0) * 2.50, 3),
    }
    meta_path = "/tmp/m1_rl_verified_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    api = HfApi()
    api.upload_file(path_or_fileobj=out_path, path_in_repo="rollouts/m1_rl_verified.jsonl", repo_id=args.hf_repo, repo_type="dataset")
    api.upload_file(path_or_fileobj=meta_path, path_in_repo="rollouts/m1_rl_verified_meta.json", repo_id=args.hf_repo, repo_type="dataset")
    print("[Done] Verified rollouts uploaded:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
