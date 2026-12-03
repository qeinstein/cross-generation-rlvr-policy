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
Job 6D — Phase 6 HumanEval+ Pass@32/64 Support Check (AceCoder-7B-Rule -> Qwen3-1.7B-Base):
Runs deterministic sandboxed unit-test verification on all 164 HumanEval+ problems (k=64 ->
Pass@{1,2,4,8,16,32,64}) + fixed stratified pad-masked entropy on:
  1. qwen3_17b_base
  2. code_relex_25_s42 (ckpt:qwen3_17b_code_relex_25_s42/final)
  3. online_code_direct_opd_25_s42 (ckpt:online_code_direct_opd_25_s42/final)
  4. r1_code_alltok_direct_opd_a1.0 (adapters/r1_code_alltok_direct_opd_s42.pt)
  5. top_fork_compiler (CLI-specified adapter & scale)
Incremental upload + resume to Fluxx08/res-opd-artifacts/evals/phase6_code_pass64.json.
"""

import argparse
import concurrent.futures
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGET_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def format_humaneval_prompt(prompt: str) -> str:
    return f"Complete the following Python function. Return only valid Python code.\n\n```python\n{prompt}"


def extract_code(raw: str, prompt_prefix: str, entry_point: str) -> str:
    text = raw
    if "```" in text:
        m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
        if m:
            text = m.group(1)
        else:
            text = text.split("```")[0]
    if re.search(rf"\bdef\s+{re.escape(entry_point)}\s*\(", text):
        imports = "\n".join(line for line in prompt_prefix.splitlines() if line.startswith(("import ", "from ")))
        return (imports + "\n\n" + text) if imports else text
    return prompt_prefix + text


def _run_test(script: str) -> bool:
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True) as f:
            f.write(script)
            f.flush()
            res = subprocess.run([sys.executable, f.name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3.0)
            return res.returncode == 0
    except Exception:
        return False


def verify_scripts(scripts: list[str]) -> list[bool]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        return list(ex.map(_run_test, scripts))


def pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


class Rank1Linear(nn.Module):
    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.lora_A = nn.Parameter(torch.empty(1, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, 1, dtype=torch.float32, device=base.weight.device))
        self.scale = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.scale == 0.0:
            return out
        return out + (F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale).to(out.dtype)


def attach_rank1_adapters(model: nn.Module) -> dict[str, Rank1Linear]:
    adapters = {}
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in TARGET_SUFFIXES:
                wrapped = Rank1Linear(child)
                setattr(module, child_name, wrapped)
                adapters[f"{name}.{child_name}" if name else child_name] = wrapped
    return adapters


@torch.inference_mode()
def eval_he_pass64(model, tok, he_items: list[dict], n_samples: int, batch_size: int, device: str):
    ts = time.time()
    tok.padding_side = "left"
    prompts = [format_humaneval_prompt(r["prompt"]) for r in he_items]
    flat_p = [p for p in prompts for _ in range(n_samples)]
    flat_out = []
    ent_sum, ent_toks = 0.0, 0

    for st in range(0, len(flat_p), batch_size):
        enc = tok(flat_p[st : st + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
        in_len = enc["input_ids"].shape[1]
        out = model.generate(
            **enc, max_new_tokens=512, do_sample=True, temperature=0.7, top_p=0.95,
            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
        )
        gen_ids = out[:, in_len:]
        flat_out.extend(tok.batch_decode(gen_ids, skip_special_tokens=True))

        n_sub = min(4, out.shape[0])
        max_g = min(256, gen_ids.shape[1])
        if max_g > 1:
            sub_ids = out[:n_sub, : in_len + max_g]
            sub_gen = sub_ids[:, in_len:]
            valid_gen = torch.zeros_like(sub_gen, dtype=torch.bool)
            for r in range(n_sub):
                eos_pos = (sub_gen[r] == tok.eos_token_id).nonzero(as_tuple=True)[0]
                end_idx = int(eos_pos[0].item()) + 1 if len(eos_pos) > 0 else max_g
                valid_gen[r, :end_idx] = True
            sub_mask = torch.cat([enc["attention_mask"][:n_sub], valid_gen.long()], dim=1)
            logits = model(input_ids=sub_ids, attention_mask=sub_mask).logits[:, in_len - 1 : -1, :].float()
            lp = F.log_softmax(logits, dim=-1)
            ent = -(lp.exp() * lp).sum(dim=-1)
            ent_sum += float((ent * valid_gen.float()).sum().item())
            ent_toks += int(valid_gen.sum().item())

    scripts = [
        f"{extract_code(txt, he_items[i // n_samples]['prompt'], he_items[i // n_samples]['entry_point'])}\n\n"
        f"{he_items[i // n_samples]['test']}\n\ncheck({he_items[i // n_samples]['entry_point']})\n"
        for i, txt in enumerate(flat_out)
    ]
    passed = verify_scripts(scripts)
    counts = [sum(passed[i * n_samples : (i + 1) * n_samples]) for i in range(len(he_items))]
    ks = [1, 2, 4, 8, 16, 32, 64]
    curve = {f"pass@{k}": round(float(np.mean([pass_at_k_unbiased(n_samples, c, k) for c in counts])), 4) for k in ks if k <= n_samples}
    return {
        "n_problems": len(he_items),
        "n_samples": n_samples,
        "avg": round(float(np.mean([c / n_samples for c in counts])), 4),
        "curve": curve,
        "zero_solve_count": int(sum(1 for c in counts if c == 0)),
        "sample_mean_entropy": round(ent_sum / max(1, ent_toks), 4),
        "entropy_valid_tokens": ent_toks,
        "eval_sec": round(time.time() - ts, 1),
    }


def upload_report(results: dict, t0: float, hf_repo: str):
    sec = time.time() - t0
    rep = {
        "eval_name": "phase6_code_pass64",
        "total_wall_sec": round(sec, 1),
        "estimated_a100_cost_usd": round((sec / 3600.0) * 2.50, 3),
        "results": results,
    }
    with open("/tmp/phase6_code_pass64.json", "w") as f:
        json.dump(rep, f, indent=2)
    HfApi().upload_file(
        path_or_fileobj="/tmp/phase6_code_pass64.json",
        path_in_repo="evals/phase6_code_pass64.json",
        repo_id=hf_repo,
        repo_type="dataset",
    )
    return rep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--top-fork-label", default="r1_code_fork_2round_moving_a1.0")
    parser.add_argument("--top-fork-adapter", default="adapters/r1_code_fork_2round_moving_s42.pt")
    parser.add_argument("--top-fork-scale", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = "cuda"
    t0 = time.time()
    m2_id = "Qwen/Qwen3-1.7B-Base"
    he_items = list(load_dataset("evalplus/humanevalplus", split="test"))

    results = {}
    try:
        prev = hf_hub_download(args.hf_repo, "evals/phase6_code_pass64.json", repo_type="dataset")
        results = json.load(open(prev)).get("results", {})
        print(f"[Resume] Loaded {len(results)} models: {list(results.keys())}", flush=True)
    except Exception:
        pass

    tok = AutoTokenizer.from_pretrained(m2_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    # Base & Rank-1 adapters
    adapter_specs = [
        ("qwen3_17b_base", None, 0.0),
        ("r1_code_alltok_direct_opd_a1.0", "adapters/r1_code_alltok_direct_opd_s42.pt", 1.0),
        (args.top_fork_label, args.top_fork_adapter, args.top_fork_scale),
    ]
    if any(lbl not in results for lbl, _, _ in adapter_specs):
        base_model = AutoModelForCausalLM.from_pretrained(m2_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device)
        adapters = attach_rank1_adapters(base_model)
        base_model.eval()
        for lbl, repo_path, scale in adapter_specs:
            if lbl in results:
                continue
            print(f"[Code Pass@64] Evaluating {lbl}...", flush=True)
            if repo_path is None:
                for m in adapters.values():
                    m.scale = 0.0
                torch.manual_seed(args.seed); np.random.seed(args.seed)
                results[lbl] = eval_he_pass64(base_model, tok, he_items, 64, args.batch_size, device)
            else:
                pt = hf_hub_download(args.hf_repo, repo_path, repo_type="dataset")
                state = torch.load(pt, map_location=device)
                with torch.no_grad():
                    for name, mod in adapters.items():
                        mod.lora_A.data.copy_(state[name]["lora_A"].to(device))
                        mod.lora_B.data.copy_(state[name]["lora_B"].to(device))
                        mod.base.weight.data.add_((scale * (mod.lora_B @ mod.lora_A)).to(mod.base.weight.dtype))
                        mod.scale = 0.0
                try:
                    torch.manual_seed(args.seed); np.random.seed(args.seed)
                    results[lbl] = eval_he_pass64(base_model, tok, he_items, 64, args.batch_size, device)
                finally:
                    with torch.no_grad():
                        for mod in adapters.values():
                            mod.base.weight.data.sub_((scale * (mod.lora_B @ mod.lora_A)).to(mod.base.weight.dtype))
            print(f"  -> {lbl}: {results[lbl]['curve']} | H={results[lbl]['sample_mean_entropy']}", flush=True)
            upload_report(results, t0, args.hf_repo)
        del base_model
        torch.cuda.empty_cache()

    # Full-param checkpoints
    for lbl, ckpt_rel in [
        ("code_relex_25_s42", "checkpoints/qwen3_17b_code_relex_25_s42/final"),
        ("online_code_direct_opd_25_s42", "checkpoints/online_code_direct_opd_25_s42/final"),
    ]:
        if lbl in results:
            continue
        print(f"[Code Pass@64] Evaluating {lbl}...", flush=True)
        dl = snapshot_download(repo_id=args.hf_repo, repo_type="dataset", allow_patterns=[f"{ckpt_rel}/*"], local_dir="/tmp/eval_code_p64")
        ckpt_path = str(Path(dl) / ckpt_rel)
        m = AutoModelForCausalLM.from_pretrained(ckpt_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device)
        m.eval()
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        results[lbl] = eval_he_pass64(m, tok, he_items, 64, args.batch_size, device)
        print(f"  -> {lbl}: {results[lbl]['curve']} | H={results[lbl]['sample_mean_entropy']}", flush=True)
        del m
        torch.cuda.empty_cache()
        shutil.rmtree(ckpt_path, ignore_errors=True)
        upload_report(results, t0, args.hf_repo)

    rep = upload_report(results, t0, args.hf_repo)
    print("\n=== PHASE6_CODE_PASS64_JSON_BEGIN ===")
    print(json.dumps(rep, indent=2))
    print("=== PHASE6_CODE_PASS64_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
