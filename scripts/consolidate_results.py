#!/usr/bin/env python3
"""
Consolidate all evaluation results (from HF Hub eval JSONs and stdout task logs)
and training logs into a single canonical results/all_results.json.
"""
import glob
import json
import os
import re

TASK_LOG_DIR = "/home/fluxx/.gemini/antigravity-cli/brain/e284e89c-3946-4c00-8a5e-e64ef7a94b90/.system_generated/tasks"
TASK_IDS = [383, 384, 393, 394, 414, 419, 509]

LINE_RE = re.compile(
    r"^\s*->\s+(\S+):\s+"
    r"MATH500 avg@8=([\d.]+)\s+Pass@8=([\d.]+)\s+"
    r"\(Hard L4-5: avg=([\d.]+),\s*Pass@k=([\d.]+)\)\s*\|\s*"
    r"AMC23 avg@16=([\d.]+)\s+Pass@16=([\d.]+)\s*\|\s*"
    r"GSM8K avg@4=([\d.]+)\s*\|\s*H=([\d.]+)"
)


def main():
    consolidated = {}

    # 1. Harvest from stdout task logs first
    for tid in TASK_IDS:
        p = os.path.join(TASK_LOG_DIR, f"task-{tid}.log")
        if not os.path.exists(p):
            continue
        with open(p, errors="replace") as f:
            for line in f:
                m = LINE_RE.match(line.strip())
                if m:
                    spec = m.group(1)
                    consolidated[spec] = {
                        "source": f"task-{tid}.log",
                        "math500_avg8": float(m.group(2)),
                        "math500_pass8": float(m.group(3)),
                        "math500_hard_avg8": float(m.group(4)),
                        "math500_hard_pass8": float(m.group(5)),
                        "amc23_avg16": float(m.group(6)),
                        "amc23_pass16": float(m.group(7)),
                        "gsm8k_avg4": float(m.group(8)),
                        "eval_entropy": float(m.group(9)),
                    }

    # 2. Overlay exact full-precision JSON reports from results/evals/*.json
    for ep in sorted(glob.glob("results/evals/*.json")):
        with open(ep) as f:
            d = json.load(f)
        for spec, res in d.get("results", {}).items():
            rm = res["math500"]
            ra = res["amc23"]
            rg = res["gsm8k"]
            consolidated[spec] = {
                "source": os.path.basename(ep),
                "math500_avg8": rm["avg_at_k"],
                "math500_pass8": rm["pass_at_k"],
                "math500_pass4": rm.get("pass_at_4"),
                "math500_hard_avg8": rm["hard_L4_5_avg_at_k"],
                "math500_hard_pass8": rm["hard_L4_5_pass_at_k"],
                "amc23_avg16": ra["avg_at_k"],
                "amc23_pass16": ra["pass_at_k"],
                "amc23_pass4": ra.get("pass_at_4"),
                "gsm8k_avg4": rg["avg_at_k"],
                "gsm8k_pass4": rg.get("pass_at_k"),
                "eval_entropy": rm.get("sample_mean_entropy"),
                "eval_sec": res.get("eval_sec"),
            }

    # 3. Attach training-log summary where available
    train_summary = {}
    for lp in sorted(glob.glob("results/logs/*.json")):
        run = os.path.basename(lp).replace(".json", "")
        with open(lp) as f:
            d = json.load(f)
        logs = d.get("logs", [])
        if logs:
            opd = [x for x in logs if x.get("stage") == "opd"]
            grpo = [x for x in logs if x.get("stage") == "grpo"]
            train_summary[run] = {
                "method": d.get("method"),
                "m2_base": d.get("m2_base"),
                "seed": d.get("seed"),
                "opd_steps": d.get("opd_steps", 0),
                "grpo_steps": d.get("grpo_steps", 0),
                "wall_sec": d.get("total_wall_sec"),
                "cost_usd": d.get("estimated_a100_cost_usd"),
                "opd_end_H": opd[-1]["entropy"] if opd else None,
                "opd_end_kl": opd[-1]["kl_to_base"] if opd else None,
                "opd_mean_zeroed_frac": round(sum(x.get("zeroed_frac", 0) for x in opd) / len(opd), 4) if opd else None,
                "grpo_end_H": grpo[-1]["entropy"] if grpo else None,
                "grpo_last3_H": round(sum(x["entropy"] for x in grpo[-3:]) / len(grpo[-3:]), 4) if grpo else None,
                "grpo_end_kl": grpo[-1]["kl_to_base"] if grpo else None,
                "grpo_last3_rew": round(sum(x["mean_reward"] for x in grpo[-3:]) / len(grpo[-3:]), 4) if grpo else None,
            }
        else:
            train_summary[run] = d

    out = {
        "n_evaluated_checkpoints": len(consolidated),
        "evals": dict(sorted(consolidated.items())),
        "training": train_summary,
    }
    os.makedirs("results", exist_ok=True)
    with open("results/all_results.json", "w") as f:
        json.dump(out, f, indent=2)

    print(f"Consolidated {len(consolidated)} evaluated checkpoints -> results/all_results.json")
    for k, v in sorted(consolidated.items()):
        print(
            f"  {k:44s} | M500={v['math500_avg8']:.3f}/{v['math500_pass8']:.3f} "
            f"(H45={v['math500_hard_avg8']:.3f}/{v['math500_hard_pass8']:.3f}) | "
            f"AMC={v['amc23_avg16']:.3f}/{v['amc23_pass16']:.3f} | "
            f"GSM={v['gsm8k_avg4']:.3f} | H={v['eval_entropy']:.3f}"
        )


if __name__ == "__main__":
    main()
