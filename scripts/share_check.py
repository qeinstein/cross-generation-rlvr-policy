"""Does the shared folder give the same model as our own adapter file, when somebody loads it with the usual tools? On a GPU:

  python scripts/share_check.py peft FOLDER ADAPTER.pt GSM.json JUDGED.json.gz OUT.json    # the README's way, and the cost of our stored answers
  python scripts/share_check.py vllm FOLDER ADAPTER.pt GSM.json JUDGED.json.gz OUT.json    # vLLM's own LoRA, all problems of GSM.json

JUDGED holds the greedy answers our own engine gave with ADAPTER.pt."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import other_family as of  # noqa: E402


def cost(model, rows: list[tuple[list[int], int]]) -> float:
    """Mean over the answers of -log p per token."""
    import torch

    out = []
    with torch.no_grad():
        for ids, p in rows:
            x = torch.tensor([ids], device=model.device); lp = torch.log_softmax(model(x).logits[0, p - 1:-1].float(), -1); out.append(-float(lp.gather(1, x[0, p:, None]).mean()))
    return float(np.mean(out))


def with_peft(a: argparse.Namespace, base: str, ps: list[dict], old: dict) -> dict:
    import peft
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base); model = AutoModelForCausalLM.from_pretrained(base, dtype="bfloat16", device_map=a.device).eval(); some = ps[:a.answers]; rows = []
    for p in some:
        ids = tok(p["prompt"]).input_ids; rows.append((ids + tok(old[p["id"]]["text"], add_special_tokens=False).input_ids[:512], len(ids)))
    res = {"plain": cost(model, rows)}; m = peft.PeftModel.from_pretrained(model, a.folder).eval(); res["folder with PEFT"] = cost(m, rows); same = right = 0
    for p in ps[:a.written]:
        x = tok(p["prompt"], return_tensors="pt").to(m.device); text = tok.decode(m.generate(**x, max_new_tokens=a.cap, do_sample=False)[0, x["input_ids"].shape[1]:], skip_special_tokens=True); same += text.strip()[:200] == old[p["id"]]["text"].strip()[:200]; right += of.number_right(text, p["gold"], "stop")
    model = m.unload(); state = torch.load(a.adapter, map_location="cpu", weights_only=True)
    with torch.no_grad():
        for n, t in state.items():
            w = model.get_submodule(n).weight; w.copy_((w.float() + (t["lora_B"].float() @ t["lora_A"].float()).to(w.device)).to(w.dtype))
    res["our file, added to the weights"] = cost(model, rows)
    return {"cost of our answers, per token": res, "written with PEFT": a.written, "right": right, "right in our engine": sum(of.number_right(old[p["id"]]["text"], p["gold"], old[p["id"]]["finish"]) for p in ps[:a.written]), "same first 200 characters": same, "fits": abs(res["folder with PEFT"] - res["our file, added to the weights"]) < 0.01 < res["plain"] - res["folder with PEFT"]}


def with_vllm(a: argparse.Namespace, base: str, ps: list[dict], old: dict) -> dict:
    from step1_teacher_eval_audit import stop_rules
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    e = LLM(model=base, dtype="bfloat16", enable_lora=True, max_lora_rank=8, max_loras=1, max_model_len=4096, gpu_memory_utilization=0.9, max_num_seqs=128, seed=0)
    outs = e.generate([p["prompt"] for p in ps], SamplingParams(temperature=0, max_tokens=of.CAP, **stop_rules("abel", of.HOSTS[a.host][0])), lora_request=LoRARequest("shared", 1, a.folder))
    v = 100 * np.array([[of.number_right(o.outputs[0].text, p["gold"], o.outputs[0].finish_reason), of.number_right(old[p["id"]]["text"], p["gold"], old[p["id"]]["finish"])] for p, o in zip(ps, outs, strict=True)], float); z = v[:, 0] - v[:, 1]
    d = np.random.default_rng(0).integers(len(z), size=(10000, len(z))); lo, hi = np.quantile(z[d].mean(1), (0.0125, 0.9875))
    return {"problems": len(ps), "right": {"folder with vLLM": round(float(v[:, 0].mean()), 2), "our engine": round(float(v[:, 1].mean()), 2)}, "minus": [round(float(z.mean()), 2), round(float(lo), 2), round(float(hi), 2)], "same text": round(100 * float(np.mean([o.outputs[0].text == old[p["id"]]["text"] for p, o in zip(ps, outs)])), 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("how", choices=("peft", "vllm")); ap.add_argument("folder"); ap.add_argument("adapter"); ap.add_argument("problems", type=Path); ap.add_argument("judged", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--host", choices=of.HOSTS, default="llama"); ap.add_argument("--answers", type=int, default=64); ap.add_argument("--written", type=int, default=12); ap.add_argument("--cap", type=int, default=2048); ap.add_argument("--device", default="cuda"); a = ap.parse_args()
    base = json.loads((Path(a.folder) / "adapter_config.json").read_text())["base_model_name_or_path"]; ps = of.load(a.problems)["problems"]; old = {x["id"]: x["samples"][0] for x in of.load(a.judged)}; assert {p["id"] for p in ps} == set(old)
    res = {"folder": Path(a.folder).name, "base": base} | {"peft": with_peft, "vllm": with_vllm}[a.how](a, base, ps, old); of.save(a.out, res); print(json.dumps(res, indent=1))
