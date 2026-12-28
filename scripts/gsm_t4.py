"""GSM8K on Kaggle's two T4s in float16 (PREREGISTERED_FAMILIES.md, "RL's home ground"), one family per job.

  python scripts/gsm_t4.py add MODEL_DIR ADAPTER.pt OUT_DIR              # writes the model with the adapter added into its weights
  python scripts/gsm_t4.py judge P.json OUT ARM MODEL_DIR --host FAMILY  # one arm: check, greedy, then the makers' settings

A T4 is too small for these models, so each is split over both cards. The engine's built-in adapter cannot be split; a file is therefore
added into the weights (W + B A, computed in float32, stored in float16). The check compares with what the L4 measured for the same arm.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from other_family import HOSTS, number_right, rows  # noqa: E402
from votes import CAP, load, save, there  # noqa: E402

# cost per token of the Qwen model's answers in P.json's "check", measured on the L4 (engine_lines.txt of both families)
SEEN = {"mistral": {"A": 0.482, "S": 0.102, "B": 0.353, "R": 0.707}, "llama": {"A": 0.555, "S": 0.144, "B": 0.352, "R": 0.764}}


def add(a: argparse.Namespace) -> None:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    src, out = Path(a.model), Path(a.out); out.mkdir(parents=True); state = torch.load(a.adapter, map_location="cpu", weights_only=True); used = set()
    for f in src.iterdir():
        if f.suffix != ".safetensors":
            shutil.copy(f, out / f.name) if f.is_file() else None
    for f in sorted(src.glob("model*.safetensors")):
        new = {}
        with safe_open(f, framework="pt") as t:
            for k in t.keys():
                w = t.get_tensor(k); name = k.removesuffix(".weight")
                if name in state:
                    w = w.float().addmm_(state[name]["lora_B"].float(), state[name]["lora_A"].float()); used.add(name)
                w = w.to(torch.float16); assert torch.isfinite(w).all(), k; new[k] = w.contiguous()
        save_file(new, out / f.name, metadata={"format": "pt"}); del new
    c = json.loads((out / "config.json").read_text()); c.pop("dtype", None); c["torch_dtype"] = "float16"; (out / "config.json").write_text(json.dumps(c))
    assert used == set(state) and len(used) == 7 * c["num_hidden_layers"], f"{len(used)} of {len(state)} parts of the file were used"; print("ADDED", len(used), "parts of", a.adapter, flush=True)


def judge(a: argparse.Namespace) -> None:
    from step1_teacher_eval_audit import stop_rules
    from vllm import LLM, SamplingParams

    D = load(Path(a.problems)); ps, k = D["problems"][:a.first], a.arm; rule = stop_rules("abel", HOSTS[a.host][k == "R"])
    todo = [(kind, Path(a.out) / f"{a.host}_{kind}" / f"judged_{k}.json.gz") for kind in ("gsm", "gsm_t1")]
    if all([there(f, ps) for _, f in todo]):
        return print("JUDGED BEFORE")
    e = LLM(model=a.model, dtype=a.dtype, tensor_parallel_size=a.cards, gpu_memory_utilization=a.memory, max_num_seqs=a.max_seqs, max_model_len=CAP + 2048, enable_prefix_caching=True, seed=0, compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"})
    o = e.generate([{"prompt_token_ids": q["ids"]} for q in D["check"]], SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0))
    now = -float(np.mean([np.mean([x[t].logprob for x, t in zip(r.prompt_logprobs[q["p_len"]:], q["ids"][q["p_len"]:], strict=True)]) for q, r in zip(D["check"], o, strict=True)])); want = SEEN[a.host][k]
    print(f"CHECK {a.host} {k}: the Qwen model's answers cost {now:.3f} a token, {want:.3f} on the L4", flush=True)
    if abs(now - want) > 0.01:
        raise SystemExit(f"{k}: not the model the L4 ran")
    for kind, f in todo:
        if not there(f, ps):
            r = e.generate([p["prompt"] for p in ps], SamplingParams(**({"temperature": 1.0, "top_p": 0.95} if kind == "gsm_t1" else {"temperature": 0}), max_tokens=CAP, **rule)); start = D["check"][0]["ids"][0]; assert all(x.prompt_token_ids[0] == start != x.prompt_token_ids[1] for x in r)  # one start token, as in training
            f.parent.mkdir(parents=True, exist_ok=True); save(f, rows(ps, r))
        s = [x["samples"][0] for x in load(f)]; print(f"JUDGED {a.host} {kind} {k}: {100 * np.mean([number_right(x['text'], p['gold'], x['finish']) for x, p in zip(s, ps, strict=True)]):.1f}% right, {np.mean([x['n_tokens'] for x in s]):.0f} tokens, cut off {100 * np.mean([x['finish'] == 'length' for x in s]):.1f}%", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(required=True)
    p = sub.add_parser("add"); p.set_defaults(run=add); p.add_argument("model"); p.add_argument("adapter"); p.add_argument("out")
    p = sub.add_parser("judge"); p.set_defaults(run=judge); p.add_argument("problems"); p.add_argument("out"); p.add_argument("arm", choices=list("ASBR")); p.add_argument("model"); p.add_argument("--host", choices=HOSTS, required=True); p.add_argument("--dtype", default="float16"); p.add_argument("--cards", type=int, default=2); p.add_argument("--memory", type=float, default=0.9); p.add_argument("--max-seqs", type=int, default=48); p.add_argument("--first", type=int)
    x = ap.parse_args(); x.run(x)
