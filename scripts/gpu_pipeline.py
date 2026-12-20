#!/usr/bin/env python3
"""Unattended single-GPU pipeline for plan.md Step 13 (remainder) -> Step 21.

Keeps the GPU busy end to end:
  * Jobs run back to back as separate processes (clean CUDA state per job), in plan order.
  * A background thread prefetches the next jobs' model weights while the current job computes,
    downloading ONLY the shards a model's safetensors index references (some repos ship two full
    shard sets; vLLM would otherwise download both).
  * Disk is managed against the future job queue: HF-cache models no remaining job needs are evicted
    first, then those needed furthest in the future (never the running or next job's models).
  * Resumable: a job whose completion marker is already on disk is skipped; per-seed scripts also
    resume internally. Failures are recorded and the queue moves on (dependents are skipped).
  * Finished results/adapters are backed up to the private HF artifacts repo in the background, and
    bulky merged checkpoints of finished online runs are deleted (the LoRA .pt files are kept).
  * A watchdog kills a job whose log has been silent for --stall-minutes.

Usage on the pod:
  python3 -u scripts/gpu_pipeline.py                # run everything still missing
  python3 -u scripts/gpu_pipeline.py --list         # show the queue and done/pending status
  python3 -u scripts/gpu_pipeline.py --steps 13 14  # restrict to some plan steps
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
EVALS = "results/evals"
ADAPTERS = "results/adapters/default_v1"
CKPT_ONLINE = "artifacts/checkpoints/online"
STATE_FILE = REPO / "results" / "pipeline_state.json"
LOG_DIR = REPO / "logs" / "pipeline"
LOCAL_MODELS = REPO / "models_local"
ARTIFACT_REPO = "Fluxx08/cross-generation-rlvr-artifacts"
SEEDS = [42, 123, 456]
# Published RELEX observes EVERY step of the prefix (steps 1..T_cut); T_cut = 20 of 80 (25%) keeps the
# Step 10 observation budget while matching the algorithm of Wei et al. (2026).
RELEX_OBS_STEPS = [str(t) for t in range(1, 21)]
MIN_FREE_GB = 110.0  # headroom for merged checkpoints, vLLM merge dirs, logit caches

# Repos that ship duplicate shard sets: served from an index-only local snapshot (same weights).
LOCAL_SNAPSHOT_REPOS = {
    "TIGER-Lab/AceCoder-Qwen2.5-Coder-7B-Ins-Rule",
}

# ---- Models ---------------------------------------------------------------------------------
Q25_15, Q25_15_RL = "Qwen/Qwen2.5-1.5B", "hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo"
Q25_7, Q25_7_RL = "Qwen/Qwen2.5-7B", "hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo"
Q25_14, Q25_14_RL = "Qwen/Qwen2.5-14B", "hkust-nlp/Qwen-2.5-14B-SimpleRL-Zoo"
CODER_7, ACECODER = "Qwen/Qwen2.5-Coder-7B-Instruct", "TIGER-Lab/AceCoder-Qwen2.5-Coder-7B-Ins-Rule"
Q3_06, Q3_17, Q3_17_INST = "Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-1.7B"
Q3_4, Q3_8, Q3_14 = "Qwen/Qwen3-4B-Base", "Qwen/Qwen3-8B-Base", "Qwen/Qwen3-14B-Base"
Q35_9 = "Qwen/Qwen3.5-9B-Base"
LLAMA_8 = "NousResearch/Meta-Llama-3.1-8B"
OLMO = "allenai/Olmo-3-1025-7B"
OLMO_S1, OLMO_S2 = "stage1-step1413814", "stage2-step47684"
OLMO_RLZ_MATH, OLMO_RLZ_CODE = "allenai/Olmo-3-7B-RL-Zero-Math", "allenai/Olmo-3-7B-RL-Zero-Code"
OLMO_TEACHER = "results/adapters/olmo3_s1_rl_teacher_s42.pt"

MATH_SUITES = ["math500", "gsm8k", "amc23", "aime_24_26"]
MATH_SUITES_HARD = MATH_SUITES + ["olympiadbench"]
CT_SUITES = ["math500", "amc23", "aime_24_26"]
CODE_SUITES = ["humaneval_plus", "mbpp_plus", "livecodebench"]

Argv = list[str] | Callable[[], list[str]]


@dataclass
class Job:
    name: str
    step: int
    argv: Argv
    done: Callable[[], bool]
    models: list[tuple[str, str | None]]
    requires: list[str] = field(default_factory=list)  # files that must exist before starting
    cleanup_dirs: list[str] = field(default_factory=list)  # deleted after success (bulky merged ckpts)
    outputs: list[str] = field(default_factory=list)  # result files; jobs requiring them never overlap


# ---- Helpers --------------------------------------------------------------------------------
def model_arg(repo: str) -> str:
    """CLI value for a model: local index-only snapshot for duplicate-shard repos, else the repo id."""
    if repo in LOCAL_SNAPSHOT_REPOS:
        return str(LOCAL_MODELS / repo.replace("/", "--"))
    return repo


def _py(script: str, *args: str) -> list[str]:
    return [sys.executable, "-u", f"scripts/{script}", *args]


def _load_json(rel: str) -> dict | None:
    try:
        return json.loads((REPO / rel).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def done_eval_keys(paths: list[str], suites: list[str], key: str = "eval") -> Callable[[], bool]:
    def _f() -> bool:
        for p in paths:
            d = _load_json(p)
            if d is None or not set(suites) <= set((d.get(key) or {}).keys()):
                return False
        return True

    return _f


def done_has_key(path: str, *keys: str) -> Callable[[], bool]:
    def _f() -> bool:
        d = _load_json(path)
        return d is not None and all(d.get(k) for k in keys)

    return _f


def done_diag_keys(path: str, keys: list[str]) -> Callable[[], bool]:
    def _f() -> bool:
        d = _load_json(path)
        return d is not None and all(k in d for k in keys)

    return _f


def step5_outputs(prefix: str, scale: str, seeds: list[int]) -> list[str]:
    return [f"{EVALS}/{prefix}_{scale.lower()}_s{s}.json" for s in seeds]


def adapter_path(scale: str, seed: int) -> str:
    return f"{ADAPTERS}/fork_default_{scale.lower()}_s{seed}.pt"


def alltok_adapter_path(scale: str, seed: int) -> str:
    return f"{ADAPTERS}/alltok_raw_{scale.lower()}_s{seed}.pt"


def compile_job(
    name: str,
    step: int,
    *,
    m1b: str,
    m1rl: str,
    m2: str,
    scale: str,
    prefix: str,
    suites: list[str],
    extra: list[str],
    m1_rev: str | None = None,
    m2_rev: str | None = None,
    m1rl_adapter: str | None = None,
    alltok_arm: bool = True,
    requires: list[str] | None = None,
) -> Job:
    """ForkCompile-Default compile + eval for 3 seeds, plus (by default) the AllTok-raw comparison arm."""
    argv = _py(
        "run_step5_verify_default.py",
        "--m1-base", model_arg(m1b), "--m1-rl", model_arg(m1rl), "--m2-base", model_arg(m2),
        "--scale", scale, "--seeds", *map(str, SEEDS), "--benchmarks", *suites, "--out-prefix", prefix, *extra,
    )
    if m1_rev:
        argv += ["--m1-revision", m1_rev]
    if m2_rev:
        argv += ["--m2-revision", m2_rev]
    if m1rl_adapter:
        argv += ["--m1-rl-adapter", m1rl_adapter]
    if alltok_arm:
        argv += ["--alltok-raw-arm"]
    models = [(m1b, m1_rev), (m1rl, m1_rev if m1rl_adapter else None), (m2, m2_rev)]
    json_outs = step5_outputs(prefix, scale, SEEDS)
    adapter_outs = [adapter_path(scale, s) for s in SEEDS] + ([alltok_adapter_path(scale, s) for s in SEEDS] if alltok_arm else [])
    outs = json_outs + adapter_outs
    done_default = done_eval_keys(json_outs, suites)
    done_arm = done_eval_keys(json_outs, suites, key="alltok_raw_eval")
    return Job(
        name, step, argv, (lambda: done_default() and done_arm()) if alltok_arm else done_default, models,
        requires=([m1rl_adapter] if m1rl_adapter else []) + (requires or []), outputs=outs,
    )


def online_job(
    name: str,
    step: int,
    method: str,
    *,
    m2: str,
    scale: str,
    seed: int,
    suites: list[str],
    domain: str = "math",
    prompt_mode: str = "base",
    m2_rev: str | None = None,
    m1b: str | None = None,
    m1rl: str | None = None,
    m1_rev: str | None = None,
    m1rl_adapter: str | None = None,
    init_adapter: str | None = None,
    compile_json: str | None = None,
    big: bool = False,
    max_model_len: int | None = None,
    eval_max_new_tokens: int | None = None,
    curve_steps: list[int] | None = None,
) -> Job:
    """Online baseline with the tuned Step 9 (OPD) / Step 10 (GRPO, Compile->RELEX) protocols."""
    out = f"{EVALS}/step{step}_{method}_{scale.lower()}_s{seed}.json"
    tag = f"step{step}"
    base = [
        "--method", method, "--m2-base", model_arg(m2), "--scale", scale, "--seed", str(seed),
        "--domain", domain, "--prompt-mode", prompt_mode, "--lora-rank", "64", "--run-tag", tag,
        "--suites", *suites, "--output", out, "--ckpt-dir", CKPT_ONLINE,
    ]
    if m2_rev:
        base += ["--m2-revision", m2_rev]
    if max_model_len:
        base += ["--max-model-len", str(max_model_len)]
    if eval_max_new_tokens:
        base += ["--eval-max-new-tokens", str(eval_max_new_tokens)]
    if big:
        base += ["--grad-checkpointing"]
    if method in ("grpo", "compile_relex"):
        # Step 10 protocol (Gate C): 80 steps x 4 prompts x G=8, KL 0.01 to pi_ref, RELEX from steps 1..20 -> 80
        base += [
            "--steps", "80", "--prompts-per-step", "4", "--group-size", "8", "--max-new-tokens", "768",
            "--lr", "3e-5", "--kl-coef", "0.01", "--relex-steps", *RELEX_OBS_STEPS, "--relex-target-step", "80",
            "--train-micro-batch-size", "2" if big else "4",
        ]
        if curve_steps:
            base += ["--curve-steps", *[str(c) for c in curve_steps], "--eval-curve"]
        else:
            base += ["--curve-steps"]
    else:
        # Step 9 tuned 100%-budget protocol: 20 steps x 16 prompts, lr 1e-4 cosine, KL 0, 512 tokens
        base += [
            "--m1-base", model_arg(m1b or ""), "--m1-rl", model_arg(m1rl or ""),
            "--steps", "20", "--prompts-per-step", "16", "--max-new-tokens", "512", "--lr", "1e-4",
            "--cosine-lr", "--kl-coef", "0.0", "--train-micro-batch-size", "2" if big else "4",
            "--offload-teachers", "--curve-steps",
        ]
        if m1_rev:
            base += ["--m1-revision", m1_rev]
        if m1rl_adapter:
            base += ["--m1-rl-adapter", m1rl_adapter]
        if method == "s2d_opd":
            base += ["--s2d-keep-frac", "0.2"]

    requires: list[str] = []
    if method == "compile_relex":
        assert init_adapter and compile_json
        requires = [init_adapter, compile_json]

        def _argv() -> list[str]:
            comp = (_load_json(compile_json) or {}).get("compile", {}).get("compute", {})
            prior = float(comp.get("offline_e2e_sec", 0.0))
            return _py("run_online_baselines.py", *base, "--init-adapter", f"{init_adapter}:1.0",
                       "--prior-compile-sec", f"{prior:.2f}")

        argv: Argv = _argv
    else:
        argv = _py("run_online_baselines.py", *base)
    if m1rl_adapter:
        requires.append(m1rl_adapter)

    models: list[tuple[str, str | None]] = [(m2, m2_rev)]
    if m1b:
        models.append((m1b, m1_rev))
    if m1rl:
        models.append((m1rl, m1_rev if m1rl_adapter else None))
    relex = method in ("grpo", "compile_relex")
    keys = ("final_eval", "relex_eval") if relex else ("final_eval",)
    ck = f"{CKPT_ONLINE}/{scale}_{method}_{tag}_s{seed}"
    return Job(name, step, argv, done_has_key(out, *keys), models, requires=requires,
               cleanup_dirs=[f"{ck}/final", f"{ck}/relex_t80", f"{ck}/warmstart_base"], outputs=[out])


def fused_grpo_job(
    name: str,
    step: int,
    *,
    m2: str,
    scale: str,
    suites: list[str],
    domain: str = "math",
    prompt_mode: str = "base",
    m2_rev: str | None = None,
    big: bool = False,
    max_model_len: int | None = None,
    eval_max_new_tokens: int | None = None,
    curve_steps: list[int] | None = None,
    curve_seed: int | None = 42,
) -> Job:
    """Fused 3-seed GRPO + RELEX job (1 student load + 1 colocated vLLM rollout boot across all 3 seeds!)."""
    tag = f"step{step}"
    outs = [f"{EVALS}/{tag}_grpo_{scale.lower()}_s{s}.json" for s in SEEDS]
    argv = _py(
        "run_online_baselines.py",
        "--method", "grpo", "--seeds", *map(str, SEEDS),
        "--m2-base", model_arg(m2), "--scale", scale, "--domain", domain, "--prompt-mode", prompt_mode,
        "--lora-rank", "64", "--run-tag", tag, "--suites", *suites, "--out-dir", EVALS, "--ckpt-dir", CKPT_ONLINE,
        "--steps", "80", "--prompts-per-step", "4", "--group-size", "8", "--max-new-tokens", "768",
        "--lr", "3e-5", "--kl-coef", "0.01", "--relex-steps", *RELEX_OBS_STEPS, "--relex-target-step", "80",
        "--train-micro-batch-size", "2" if big else "4",
    )
    if m2_rev:
        argv += ["--m2-revision", m2_rev]
    if max_model_len:
        argv += ["--max-model-len", str(max_model_len)]
    if eval_max_new_tokens:
        argv += ["--eval-max-new-tokens", str(eval_max_new_tokens)]
    if big:
        argv += ["--grad-checkpointing"]
    if curve_steps:
        argv += ["--curve-steps", *[str(c) for c in curve_steps], "--eval-curve"]
        if curve_seed is not None:
            argv += ["--curve-seed", str(curve_seed)]
    else:
        argv += ["--curve-steps"]
    cleanup = [
        d
        for s in SEEDS
        for d in (
            f"{CKPT_ONLINE}/{scale}_grpo_{tag}_s{s}/final",
            f"{CKPT_ONLINE}/{scale}_grpo_{tag}_s{s}/relex_t80",
        )
    ]
    return Job(
        name, step, argv,
        lambda ps=outs: all(done_has_key(p, "final_eval", "relex_eval")() for p in ps),
        [(m2, m2_rev)], cleanup_dirs=cleanup, outputs=outs,
    )


# ---- The queue ------------------------------------------------------------------------------
def build_jobs() -> list[Job]:
    jobs: list[Job] = []

    # Step 13 (remainder): 1.7B Code, Base and Instruct targets
    # Step 13 (code, v1 legacy Instruct->Base archived): kept so existing done files stay green, while v2
    # below runs the matched-format Base->Base pair (AceCoder-Base) + fixed <think> / leak-free Instruct pair.
    for nm, m2, pm, scale, prefix in (
        ("13d_code_base", Q3_17, "base", "1.7B_code_base", "step13_code_base"),
        ("13e_code_inst", Q3_17_INST, "instruct", "1.7B_code_inst", "step13_code_inst"),
    ):
        jobs.append(compile_job(nm, 13, m1b=CODER_7, m1rl=ACECODER, m2=m2, scale=scale, prefix=prefix,
                                suites=CODE_SUITES,
                                extra=["--domain", "code", "--prompt-mode", pm, "--max-model-len", "3072",
                                       "--micro-batch-size", "8", "--cache-batch-size", "16"]))
    # Step 13 (code, v2 clean): leak-free balanced MBPP+HumanEval calibration prompts (zero MBPP+ task_id leakage);
    # Instruct->Instruct re-runs after the Qwen3 <think>->EOS masking fix + harder Alpaca coding prompts.
    # (TIGER-Lab removed AceCoder-Qwen2.5-Coder-7B-Base-Rule from HF; AceCoder-Ins-Rule is the verified HF repo.)
    for nm, m1b, m1rl, m2, pm, scale, prefix in (
        ("13d_code_base_v2", CODER_7, ACECODER, Q3_17, "base", "1.7B_code_base_v2", "step13_code_base_v2"),
        ("13e_code_inst_v2", CODER_7, ACECODER, Q3_17_INST, "instruct", "1.7B_code_inst_v2", "step13_code_inst_v2"),
    ):
        extra_v2 = ["--domain", "code", "--prompt-mode", pm, "--max-model-len", "3072",
                    "--micro-batch-size", "8", "--cache-batch-size", "16"]
        if nm == "13e_code_inst_v2":
            extra_v2 += ["--reuse-base-eval-json", f"{EVALS}/step13_code_inst_1.7b_code_inst_s42.json"]
        jobs.append(compile_job(nm, 13, m1b=m1b, m1rl=m1rl, m2=m2, scale=scale, prefix=prefix,
                                suites=CODE_SUITES, extra=extra_v2))
    # Step 13 (diagnostic): is a low MATH-500 score real or an evaluation-format artifact? Feeds the
    # Gate B (Llama 0-shot) withdrawal and the OLMo pre-registered gamma audit. One job per model so each
    # vLLM engine is torn down by process exit.
    diag_out = f"{EVALS}/diag_math_eval_format.json"
    # The RL-Zero-Math run answered the prompt-format question (768 tokens: 9.0%, 96.8% truncated; 4096: 50.4%),
    # so the other OLMo models keep only the 768-vs-4096 comparison that corrects the pre-registered gamma inputs.
    olmo_settings = ["base:768", "base:4096"]
    for dname, spec, settings in (
        ("olmo_rlzero_math", OLMO_RLZ_MATH, olmo_settings + ["instruct:4096"]),
        ("olmo_main_base", f"{OLMO}@main", olmo_settings),
        ("olmo_s1_base", f"{OLMO}@stage1-step1413814", olmo_settings),
        ("olmo_s1_teacher", f"{OLMO}@stage1-step1413814+{OLMO_TEACHER}:1.0", olmo_settings),
        ("olmo_s2_base", f"{OLMO}@{OLMO_S2}", olmo_settings),
    ):
        repo, _, rest = spec.partition("@")
        rev = rest.split("+")[0] if rest else None
        jobs.append(Job(
            f"13_diag_{dname}", 13,
            _py("diag_math_eval_format.py", "--model", f"{dname}={spec}", "--settings", *settings,
                "--output", diag_out),
            done_diag_keys(diag_out, [f"{dname}|{x}" for x in settings]),
            [(repo, rev)], requires=[OLMO_TEACHER] if "+" in spec else [],
        ))

    # Step 13 (code Step-0): re-measure code gamma_CSH under the fixed sandbox (supersedes the legacy
    # phase6_step0_code_rlvr audit). Symmetric prompt mode per pair; M2 arrays come from 13d/13e.
    s13_base = step5_outputs("step13_code_base", "1.7B_code_base", SEEDS)[0]
    s13_inst = step5_outputs("step13_code_inst", "1.7B_code_inst", SEEDS)[0]
    s0_out = f"{EVALS}/step13_code_step0_audit.json"
    jobs.append(Job(
        "13f_code_step0", 13,
        _py("run_step13_code_step0.py", "--m1-rl", model_arg(ACECODER),
            "--pair", f"code_base={s13_base}:base", "--pair", f"code_inst={s13_inst}:instruct",
            "--suites", *CODE_SUITES, "--max-model-len", "3072", "--output", s0_out),
        done_has_key(s0_out, "complete"), [(ACECODER, None)], requires=[s13_base, s13_inst], outputs=[s0_out],
    ))
    s13_base_v2 = step5_outputs("step13_code_base_v2", "1.7B_code_base_v2", SEEDS)[0]
    s0_base_v2_out = f"{EVALS}/step13_code_step0_base_v2.json"
    jobs.append(Job(
        "13f_code_step0_base_v2", 13,
        _py("run_step13_code_step0.py", "--m1-rl", model_arg(ACECODER),
            "--pair", f"code_base_v2={s13_base_v2}:base",
            "--suites", *CODE_SUITES, "--max-model-len", "3072", "--output", s0_base_v2_out),
        done_has_key(s0_base_v2_out, "complete"), [(ACECODER, None)],
        requires=[s13_base_v2], outputs=[s0_base_v2_out],
    ))

    # Step 13 (AllTok-raw arm on the completed math pairs): fork adapters + evals already exist in
    # step5_default_*; only the comparison arm is fit (Round-1 caches regenerated, same prompts/seeds) and
    # evaluated on the same five suites. Placed after the rest of Step 13 so the core finishes first.
    step13_math_suites = ["math500", "math500_hard_p32", "amc23", "gsm8k", "aime_24_26"]
    for scale, m1b, m1rl, m2 in (("0.6B", Q25_7, Q25_7_RL, Q3_06), ("1.7B", Q25_15, Q25_15_RL, Q3_17),
                                 ("4B", Q25_14, Q25_14_RL, Q3_4)):
        jobs.append(compile_job(f"13g_alltok_{scale}", 13, m1b=m1b, m1rl=m1rl, m2=m2, scale=scale,
                                prefix="step5_default", suites=step13_math_suites, extra=[],
                                requires=step5_outputs("step5_default", scale, SEEDS)))

    # Step 14: forward same-size 8B and 14B, full + hard math + teacher hard-math gamma_CSH evals
    jobs.append(compile_job("14a_8b", 14, m1b=Q25_7, m1rl=Q25_7_RL, m2=Q3_8, scale="8B", prefix="step14_default",
                            suites=MATH_SUITES_HARD,
                            extra=["--micro-batch-size", "8", "--cache-batch-size", "16", "--grad-checkpointing"]))
    jobs.append(compile_job("14b_14b", 14, m1b=Q25_14, m1rl=Q25_14_RL, m2=Q3_14, scale="14B", prefix="step14_default",
                            suites=MATH_SUITES_HARD,
                            extra=["--micro-batch-size", "4", "--cache-batch-size", "8", "--grad-checkpointing"]))
    hard_only = ["aime_24_26", "olympiadbench"]
    for tag, m1rl in (("7b", Q25_7_RL), ("14b", Q25_14_RL)):
        t_out = f"{EVALS}/step14_teacher_hard_math_{tag}.json"
        jobs.append(Job(
            f"14c_teacher_hard_math_{tag}", 14,
            _py("run_eval.py", "--model", model_arg(m1rl), "--suites", *hard_only, "--seed", "42", "--output", t_out),
            done_eval_keys([t_out], hard_only, key="benchmarks"), [(m1rl, None)], outputs=[t_out],
        ))

    # Step 15: Pillar 1 offline (Rank-1 SFT / DPO) + 100%-budget online baselines, 3 seeds each.
    p1 = [
        # scale, m1b, m1rl, m2, domain, prompt_mode, suites, compile json prefix, big, max_model_len
        ("0.6B", Q25_7, Q25_7_RL, Q3_06, "math", "base", MATH_SUITES, "step5_default", False, None),
        ("1.7B", Q25_15, Q25_15_RL, Q3_17, "math", "base", MATH_SUITES, "step5_default", False, None),
        ("1.7B_code_inst_v2", CODER_7, ACECODER, Q3_17_INST, "code", "instruct", CODE_SUITES, "step13_code_inst_v2", False, 3072),
        ("4B", Q25_14, Q25_14_RL, Q3_4, "math", "base", MATH_SUITES, "step5_default", False, None),
        ("8B", Q25_7, Q25_7_RL, Q3_8, "math", "base", MATH_SUITES_HARD, "step14_default", True, None),
    ]
    curve_scales = {"1.7B", "8B"}
    for scale, m1b, m1rl, m2, dom, pm, suites, cprefix, big, mml in p1:
        # Fused 3-seed offline baselines (1 M1_RL vLLM boot + 1 M2 vLLM boot + 1 M2 HF load + 1 multi-LoRA eval!)
        off_prefix = f"{EVALS}/step15_offline_{scale.lower()}"
        off_outs = [f"{off_prefix}_s{s}.json" for s in SEEDS]
        off_argv = _py("run_offline_baselines.py", "--m1-rl", model_arg(m1rl), "--m2-base", model_arg(m2),
                       "--scale", scale, "--seeds", *map(str, SEEDS), "--domain", dom, "--prompt-mode", pm,
                       "--suites", *suites, "--out-prefix", off_prefix)
        if big:
            off_argv += ["--grad-checkpointing"]
        if mml:
            off_argv += ["--max-model-len", str(mml)]
        jobs.append(Job(
            f"15_offline_{scale}", 15, off_argv,
            lambda outs=off_outs: all(done_has_key(p, "variants")() for p in outs),
            [(m1rl, None), (m2, None)], outputs=off_outs,
        ))
        # Fused OPD job (direct_opd + s2d_opd x 3 seeds = 6 runs in ONE student/teacher/vLLM boot!)
        opd_outs = [f"{EVALS}/step15_{meth}_{scale.lower()}_s{s}.json" for meth in ("direct_opd", "s2d_opd") for s in SEEDS]
        opd_argv = _py(
            "run_online_baselines.py",
            "--methods", "direct_opd", "s2d_opd", "--seeds", *map(str, SEEDS),
            "--m2-base", model_arg(m2), "--m1-base", model_arg(m1b), "--m1-rl", model_arg(m1rl),
            "--scale", scale, "--domain", dom, "--prompt-mode", pm, "--lora-rank", "64", "--run-tag", "step15",
            "--steps", "20", "--prompts-per-step", "16", "--max-new-tokens", "512", "--lr", "1e-4",
            "--cosine-lr", "--kl-coef", "0.0", "--s2d-keep-frac", "0.2",
            "--train-micro-batch-size", "2" if big else "4", "--offload-teachers", "--curve-steps",
            "--suites", *suites, "--out-dir", EVALS, "--ckpt-dir", CKPT_ONLINE,
        )
        if big:
            opd_argv += ["--grad-checkpointing"]
        if mml:
            opd_argv += ["--max-model-len", str(mml)]
        jobs.append(Job(
            f"15_opd_{scale}", 15, opd_argv,
            lambda outs=opd_outs: all(done_has_key(p, "final_eval")() for p in outs),
            [(m2, None), (m1b, None), (m1rl, None)], outputs=opd_outs,
        ))
        # Fused 3-seed GRPO + RELEX (1 student load + 1 colocated vLLM rollout boot across all 3 seeds!)
        jobs.append(fused_grpo_job(
            f"15_grpo_{scale}", 15, m2=m2, scale=scale, suites=suites, domain=dom, prompt_mode=pm,
            big=big, max_model_len=mml, curve_steps=[10, 20, 40] if scale in curve_scales else None,
            curve_seed=42,
        ))
        for s in SEEDS:
            c_steps = [10, 20, 40] if (scale in curve_scales and s == 42) else None
            common = dict(m2=m2, scale=scale, seed=s, suites=suites, domain=dom, prompt_mode=pm, big=big,
                          max_model_len=mml)
            cj = step5_outputs(cprefix, scale, [s])[0]
            jobs.append(online_job(f"15_compile_relex_{scale}_s{s}", 15, "compile_relex",
                                   init_adapter=adapter_path(scale, s), compile_json=cj,
                                   curve_steps=c_steps, **common))
    # 14B Standalone RELEX (fused 3 seeds, pre-registered pair) + s42 Compile->RELEX curve (forward-upgrade warm-start)
    jobs.append(fused_grpo_job("15_grpo_14B", 15, m2=Q3_14, scale="14B", suites=MATH_SUITES_HARD,
                               big=True, curve_steps=[10, 20, 40], curve_seed=42))
    jobs.append(online_job("15_compile_relex_14B_s42", 15, "compile_relex", m2=Q3_14, scale="14B", seed=42,
                           suites=MATH_SUITES_HARD, big=True, init_adapter=adapter_path("14B", 42),
                           compile_json=step5_outputs("step14_default", "14B", [42])[0], curve_steps=[10, 20, 40]))

    # Step 16: OLMo-3 7B Stage 1 -> Stage 2 (pre-registered relex_dominant test: compile + RELEX only).
    # OLMo-3 Stage-2 is a long-CoT model (>60% truncated at 768 tokens per diag_math_eval_format.json);
    # evaluate its math suites at 4096 tokens. Direct-OPD/S2D-OPD are omitted here because the Stage-1
    # teacher is 6.4% vs 42.2% Stage-2 base; strong OLMo-3 RLVR transfer is evaluated in Steps 17 and 18.
    jobs.append(compile_job("16_olmo_compile", 16, m1b=OLMO, m1rl=OLMO, m2=OLMO, scale="olmo3_7b_s1s2",
                            prefix="step16_default", suites=MATH_SUITES, m1_rev=OLMO_S1, m2_rev=OLMO_S2,
                            m1rl_adapter=OLMO_TEACHER,
                            extra=["--micro-batch-size", "8", "--cache-batch-size", "16", "--grad-checkpointing",
                                   "--eval-max-new-tokens", "4096"]))
    jobs.append(fused_grpo_job("16_grpo_olmo", 16, m2=OLMO, m2_rev=OLMO_S2, scale="olmo3_7b_s1s2",
                               suites=MATH_SUITES, big=True, eval_max_new_tokens=4096))

    # Step 17: same-format multi-domain composition (+ MMLU-500 / ARC-C retention for Step 21)
    # Both OLMo-3 and Qwen3-8B now use strictly Base->Base RLVR teachers (zero Instruct->Base mismatch).
    # Fused 3-seed jobs: 1 Base eval + 18 LoRAs in a single vLLM session (saves 4 redundant full Base evals!).
    comp_suites = ["math500", "humaneval_plus", "mbpp_plus", "mmlu_500", "arc_challenge"]
    for scale, m2, mmb, mmr, mcb, mcr in (
        ("olmo3_7b", OLMO, OLMO, OLMO_RLZ_MATH, OLMO, OLMO_RLZ_CODE),
        ("qwen3_8b", Q3_8, Q25_7, Q25_7_RL, CODER_7, ACECODER),
    ):
        comp_prefix = f"{EVALS}/step17_composition_{scale}"
        comp_outs = [f"{comp_prefix}_s{s}.json" for s in SEEDS]
        argv = _py("run_step17_composition.py", "--m2-base", model_arg(m2), "--m1-math-base", model_arg(mmb),
                   "--m1-math-rl", model_arg(mmr), "--m1-code-base", model_arg(mcb), "--m1-code-rl",
                   model_arg(mcr), "--scale", scale, "--seeds", *map(str, SEEDS), "--grad-checkpointing",
                   "--suites", *comp_suites, "--out-prefix", comp_prefix)
        req_17: list[str] = []
        if scale == "olmo3_7b":
            argv += ["--eval-math-max-new-tokens", "4096"]
        elif scale == "qwen3_8b":
            argv += [
                "--reuse-base-eval-json", f"{EVALS}/step14_default_8b_s42.json",
                "--reuse-math-from", f"results/adapters/default_v1:8B:{EVALS}/step14_default_8b",
            ]
            req_17 = step5_outputs("step14_default", "8B", SEEDS)
        jobs.append(Job(
            f"17_{scale}", 17, argv,
            lambda outs=comp_outs: all(done_has_key(p, "variants")() for p in outs),
            [(m2, None), (mmb, None), (mmr, None), (mcb, None), (mcr, None)],
            requires=req_17, outputs=comp_outs,
        ))

    # Steps 18 / 19: cross-tokenizer (+ cross-architecture) offline compile, RELEX, online CT-OPD
    ct_pairs = [
        (18, "llama31_8b", Q25_14, Q25_14_RL, None, LLAMA_8, "math_4shot"),
        (18, "olmo_to_qwen3_8b", OLMO, OLMO_RLZ_MATH, "main", Q3_8, "base"),
        (19, "qwen35_9b", Q25_14, Q25_14_RL, None, Q35_9, "base"),
    ]
    for step, scale, m1b, m1rl, m1rev, m2, pm in ct_pairs:
        prefix = f"step{step}_ct_{scale}"
        argv = _py("run_pillar34_cross_tokenizer_multiseed.py", "--m1-base", m1b, "--m1-rl", m1rl,
                   "--m2-base", m2, "--scale", scale, "--prompt-mode", pm, "--seeds", *map(str, SEEDS),
                   "--suites", *CT_SUITES, "--out-prefix", prefix, "--grad-checkpointing")
        if m1rev:
            argv += ["--m1-revision", m1rev]
        ct_req: list[str] = []
        if scale == "olmo_to_qwen3_8b":
            argv += ["--reuse-base-eval-json", f"{EVALS}/step14_default_8b_s42.json"]
            ct_req = [f"{EVALS}/step14_default_8b_s42.json"]
        jobs.append(Job(f"{step}_ct_compile_{scale}", step, argv,
                        done_eval_keys([f"{EVALS}/{prefix}_s{s}.json" for s in SEEDS], CT_SUITES),
                        [(m1b, m1rev), (m1rl, None), (m2, None)],
                        requires=ct_req,
                        outputs=[f"{EVALS}/{prefix}_s{s}.json" for s in SEEDS]))
        # 1-seed AllTok cross-tokenizer ablation (fork_frac=1.0, 1R) on Llama-3.1-8B & Qwen3.5-9B.
        # Placed right after ct_compile so it reuses s42 R1 prefixes, lp_m2, 20% teacher logits & base_eval!
        if scale in ("llama31_8b", "qwen35_9b"):
            at_prefix = f"step{step}_ct_alltok_{scale}"
            s42_ct_json = f"{EVALS}/{prefix}_s42.json"
            s42_r1_cache = f"results/adapters/pillar34/ct_r1_{scale}_shared_support_s42.pt"
            at_argv = _py("run_pillar34_cross_tokenizer_multiseed.py", "--m1-base", m1b, "--m1-rl", m1rl,
                          "--m2-base", m2, "--scale", scale, "--prompt-mode", pm, "--seeds", "42",
                          "--fork-frac", "1.0", "--no-round2",
                          "--reuse-r1-cache", s42_r1_cache, "--reuse-base-eval-json", s42_ct_json,
                          "--suites", *CT_SUITES, "--out-prefix", at_prefix, "--grad-checkpointing")
            if m1rev:
                at_argv += ["--m1-revision", m1rev]
            at_outs = [f"{EVALS}/{at_prefix}_s42.json"]
            jobs.append(Job(f"{step}_ct_alltok_{scale}_s42", step, at_argv,
                            done_eval_keys(at_outs, CT_SUITES),
                            [(m1b, m1rev), (m1rl, None), (m2, None)],
                            requires=[s42_ct_json], outputs=at_outs))
        # Fused 3-seed Online CT-OPD (1 pinned 14B/7B teacher load + 1 student load + 1 vLLM boot across all 3 seeds!)
        ct_opd_prefix = f"{EVALS}/step{step}_ct_opd_{scale}"
        ct_opd_outs = [f"{ct_opd_prefix}_s{s}.json" for s in SEEDS]
        c_argv = _py("run_online_ct_opd.py", "--m1-base", m1b, "--m1-rl", m1rl, "--m2-base", m2,
                     "--scale", scale, "--prompt-mode", pm, "--seeds", *map(str, SEEDS), "--suites", *CT_SUITES,
                     "--out-prefix", ct_opd_prefix)
        if m1rev:
            c_argv += ["--m1-revision", m1rev]
        jobs.append(Job(
            f"{step}_ct_opd_{scale}", step, c_argv,
            lambda outs=ct_opd_outs: all(done_has_key(p, "variants")() for p in outs),
            [(m1b, m1rev), (m1rl, None), (m2, None)], outputs=ct_opd_outs,
        ))
        if m2 != Q3_8:  # Qwen3-8B-Base Standalone RELEX is the Step 15 8B GRPO run (same protocol)
            jobs.append(fused_grpo_job(f"{step}_grpo_{scale}", step, m2=m2, scale=scale,
                                       suites=CT_SUITES, prompt_mode=pm, big=True))

    # Step 20: rank + prefix-budget mechanism sweeps (4B, 8B) — reuse existing Step 5/14/17 Base evals!
    for scale, m1b, m1rl, m2, base_refs, s20_req in (
        ("4B", Q25_14, Q25_14_RL, Q3_4, [f"{EVALS}/step5_default_4b_s42.json"], []),
        (
            "8B",
            Q25_7,
            Q25_7_RL,
            Q3_8,
            [f"{EVALS}/step14_default_8b_s42.json", f"{EVALS}/step17_composition_qwen3_8b_s42.json"],
            [f"{EVALS}/step14_default_8b_s42.json"],
        ),
    ):
        out = f"{EVALS}/step20_sweeps_{scale.lower()}.json"
        argv = _py("run_step20_mechanism_sweeps.py", "--m1-base", m1b, "--m1-rl", m1rl, "--m2-base", m2,
                   "--scale", scale, "--run-rank-sweep", "--run-prefix-sweep", "--grad-checkpointing",
                   "--reuse-base-eval-json", *base_refs, "--output", out)
        jobs.append(Job(f"20_sweeps_{scale}", 20, argv, done_has_key(out, "variants"),
                        [(m1b, None), (m1rl, None), (m2, None)], requires=s20_req, outputs=[out]))

    # Step 21: non-domain forgetting (ForkCompile-Default + AllTok-raw in one vLLM session;
    # composed adapters are covered by Step 17's MMLU/ARC suites)
    for scale, m2, rev in (("1.7B", Q3_17, None), ("8B", Q3_8, None), ("14B", Q3_14, None),
                           ("olmo3_7b_s1s2", OLMO, OLMO_S2)):
        out = f"{EVALS}/step21_forgetting_{scale.lower()}.json"
        ads = [adapter_path(scale, s) for s in SEEDS]
        at_ads = [alltok_adapter_path(scale, s) for s in SEEDS]
        argv = _py("run_step21_forgetting.py", "--base", m2, "--scale", scale,
                   "--adapters", *[f"{s}={a}" for s, a in zip(SEEDS, ads)],
                   "--alltok-adapters", *[f"{s}={a}" for s, a in zip(SEEDS, at_ads)],
                   "--output", out)
        if rev:
            argv += ["--revision", rev]
        jobs.append(Job(f"21_forgetting_{scale}", 21, argv, done_has_key(out, "complete"), [(m2, rev)],
                        requires=ads + at_ads, outputs=[out]))
    return jobs


# ---- Disk / cache management ----------------------------------------------------------------
def free_gb(path: Path = REPO) -> float:
    return shutil.disk_usage(path).free / 1024**3


def _min_storage_free_gb() -> float:
    """Minimum free GB across REPO (models_local/results) and HF_HOME (HF cache) mounts."""
    vals = [free_gb(REPO)]
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    probe = hf_home if hf_home.exists() else hf_home.parent
    if probe.exists():
        vals.append(free_gb(probe))
    return min(vals)


def _local_snapshot_dir(repo: str) -> Path:
    return LOCAL_MODELS / repo.replace("/", "--")


def _local_snapshot_ready(repo: str) -> bool:
    ldir = _local_snapshot_dir(repo)
    return (ldir / ".snapshot_complete").exists() or (
        ldir.exists() and (ldir / "config.json").exists() and any(ldir.glob("*.safetensors"))
    )


def _needed_files(repo: str, revision: str | None) -> list[str]:
    """Config/tokenizer files plus exactly the weight shards the safetensors index references."""
    from huggingface_hub import HfApi, hf_hub_download

    files = HfApi().list_repo_files(repo, revision=revision)
    weights: set[str] = set()
    if "model.safetensors.index.json" in files:
        idx = hf_hub_download(repo, "model.safetensors.index.json", revision=revision)
        weights = set(json.loads(Path(idx).read_text())["weight_map"].values()) | {"model.safetensors.index.json"}
    elif "model.safetensors" in files:
        weights = {"model.safetensors"}
    small_ext = (".json", ".txt", ".model", ".py", ".tiktoken", ".jinja")
    small = {f for f in files if "/" not in f and f.endswith(small_ext) and not f.endswith(".safetensors")}
    return sorted(weights | small)


def fetch_model(repo: str, revision: str | None) -> None:
    from huggingface_hub import snapshot_download

    allow = _needed_files(repo, revision)
    if repo in LOCAL_SNAPSHOT_REPOS:
        ldir = _local_snapshot_dir(repo)
        sentinel = ldir / ".snapshot_complete"
        sentinel.unlink(missing_ok=True)
        snapshot_download(repo, revision=revision, allow_patterns=allow, local_dir=str(ldir))
        sentinel.write_text(f"{repo}@{revision or 'main'}\n", encoding="utf-8")
    else:
        snapshot_download(repo, revision=revision, allow_patterns=allow)


def evict_for(future_models: list[list[str]], protect: set[str], need_gb: float) -> set[str]:
    """Free HF-cache and models_local/ space: drop models no future job needs, then those needed furthest away.
    Returns the set of evicted repo_ids so callers can invalidate in-memory fetch caches."""
    evicted: set[str] = set()
    if _min_storage_free_gb() >= need_gb:
        return evicted
    next_use: dict[str, int] = {}
    for i, ms in enumerate(future_models):
        for m in ms:
            next_use.setdefault(m, i)

    # Collect eviction candidates from both HF cache and LOCAL_MODELS (duplicate-shard snapshots).
    evict_items: list[tuple[int, str, Callable[[], None], str]] = []
    if LOCAL_MODELS.exists():
        for repo in sorted(LOCAL_SNAPSHOT_REPOS):
            if repo in protect:
                continue
            ldir = _local_snapshot_dir(repo)
            if ldir.exists():
                sz_gb = sum(f.stat().st_size for f in ldir.rglob("*") if f.is_file()) / 1e9
                evict_items.append((
                    -next_use.get(repo, 10**9),
                    repo,
                    lambda p=ldir: shutil.rmtree(p, ignore_errors=True),
                    f"{sz_gb:.1f} GB local snapshot",
                ))
    try:
        from huggingface_hub import scan_cache_dir

        info = scan_cache_dir()
        for r in info.repos:
            if r.repo_type == "model" and r.repo_id not in protect:
                revs = [rev.commit_hash for rev in r.revisions]
                evict_items.append((
                    -next_use.get(r.repo_id, 10**9),
                    r.repo_id,
                    lambda inf=info, rvs=revs: inf.delete_revisions(*rvs).execute(),
                    f"{r.size_on_disk / 1e9:.1f} GB HF cache",
                ))
    except Exception as e:
        print(f"[pipeline] scan_cache_dir skipped during eviction: {e}", flush=True)

    evict_items.sort(key=lambda x: x[0])  # never-needed first, then furthest
    for _, repo_id, fn, desc in evict_items:
        if _min_storage_free_gb() >= need_gb:
            break
        print(f"[pipeline] evicting {repo_id} ({desc}, next use: {next_use.get(repo_id, 'never')})", flush=True)
        fn()
        evicted.add(repo_id)
    return evicted


# ---- Runner ---------------------------------------------------------------------------------
class Pipeline:
    def __init__(self, jobs: list[Job], stall_minutes: float, backup: bool, *, gpu_ids: list[str] | None = None):
        self.jobs = jobs
        self.gpu_ids = list(gpu_ids) if gpu_ids else []
        self.active: dict | None = None
        self.active_by_gpu: dict[str, list[dict]] = {}
        self.pending_multi_idxs: list[int] | None = None
        self.finisher: dict | None = None
        self.poll_sec = 15.0
        self.stall_sec = stall_minutes * 60.0
        self.backup = backup
        self.state = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {"jobs": {}}
        self.fetched: set[tuple[str, str | None]] = set()
        self.in_flight: set[str] = set()
        self.evict_lock = threading.Lock()
        self.model_locks: dict[tuple[str, str | None], threading.Lock] = {}
        self.locks_guard = threading.Lock()
        self.backup_lock = threading.Lock()
        self.backup_thread: threading.Thread | None = None
        self.cur = 0

    def _model_lock(self, key: tuple[str, str | None]) -> threading.Lock:
        with self.locks_guard:
            return self.model_locks.setdefault(key, threading.Lock())

    def _save(self) -> None:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2))
        tmp.replace(STATE_FILE)

    def _future_models(self, start: int) -> list[list[str]]:
        if self.pending_multi_idxs is not None:
            return [[m for m, _ in self.jobs[i].models] for i in list(self.pending_multi_idxs)]
        return [[m for m, _ in j.models] for j in self.jobs[start:]]

    def _live_protect(self, idx: int, extra_repo: str) -> set[str]:
        """Compute live protected repos right before eviction (never stale across slow downloads!)."""
        protect = {m for m, _ in self.jobs[idx].models} | {extra_repo} | set(self.in_flight)
        if self.pending_multi_idxs is not None:
            for p_idx in list(self.pending_multi_idxs)[:2]:
                protect |= {m for m, _ in self.jobs[p_idx].models}
        else:
            if idx + 1 < len(self.jobs):
                protect |= {m for m, _ in self.jobs[idx + 1].models}
            for c_idx in range(self.cur, min(len(self.jobs), self.cur + 2)):
                protect |= {m for m, _ in self.jobs[c_idx].models}
        for hs in list(self.active_by_gpu.values()):
            for h in hs:
                protect |= {m for m, _ in h["job"].models}
        if self.finisher is not None:
            protect |= {m for m, _ in self.finisher["job"].models}
        return protect

    def _ensure_models(self, idx: int, *, required_for_launch: bool = False) -> bool:
        job = self.jobs[idx]
        all_local_ok = True
        total_disk_gb = shutil.disk_usage(REPO).total / 1024**3
        evict_target_gb = 50.0 if total_disk_gb < 300.0 else (MIN_FREE_GB + 35.0)
        for repo, rev in job.models:
            with self.evict_lock:
                already_fetched = (repo, rev) in self.fetched
            local_ok = (repo not in LOCAL_SNAPSHOT_REPOS) or _local_snapshot_ready(repo)
            if already_fetched and local_ok:
                continue
            # Per-model lock: the main thread only ever waits for a model its own job needs
            with self._model_lock((repo, rev)):
                with self.evict_lock:
                    already_fetched = (repo, rev) in self.fetched
                local_ok = (repo not in LOCAL_SNAPSHOT_REPOS) or _local_snapshot_ready(repo)
                if already_fetched and local_ok:
                    continue
                with self.evict_lock:
                    eff_protect = self._live_protect(idx, repo)
                    evicted = evict_for(self._future_models(self.cur), eff_protect, evict_target_gb)
                    if evicted:
                        self.fetched = {(r, rv) for (r, rv) in self.fetched if r not in evicted}
                    self.in_flight.add(repo)
                t0 = time.time()
                max_tries = 2 if (required_for_launch and repo in LOCAL_SNAPSHOT_REPOS) else 1
                ok_fetch = False
                try:
                    for attempt in range(max_tries):
                        try:
                            fetch_model(repo, rev)
                            with self.evict_lock:
                                self.fetched.add((repo, rev))
                            print(f"[pipeline] cached {repo}@{rev or 'main'} in {time.time() - t0:.0f}s", flush=True)
                            ok_fetch = True
                            break
                        except Exception as e:
                            print(f"[pipeline] prefetch {repo} failed (attempt {attempt + 1}/{max_tries}): {e}", flush=True)
                            if attempt + 1 < max_tries:
                                time.sleep(5.0)
                finally:
                    with self.evict_lock:
                        self.in_flight.discard(repo)
                if not ok_fetch and repo in LOCAL_SNAPSHOT_REPOS and not _local_snapshot_ready(repo):
                    all_local_ok = False
        return all_local_ok

    def _prefetch_loop(self, stop: threading.Event) -> None:
        while not stop.is_set():
            if self.pending_multi_idxs is not None:
                cand_idxs = list(self.pending_multi_idxs)[:2]
            else:
                cand_idxs = list(range(self.cur + 1, min(len(self.jobs), self.cur + 3)))
            for k in cand_idxs:
                if stop.is_set():
                    return
                j = self.jobs[k]
                st = self.state["jobs"].get(j.name, {})
                if st.get("status") == "failed" or j.done():
                    continue
                self._ensure_models(k, required_for_launch=False)
            stop.wait(30.0)

    def _backup_async(self) -> None:
        if not self.backup or not os.environ.get("HF_TOKEN"):
            return

        def _up() -> None:
            if not self.backup_lock.acquire(blocking=False):
                return  # a backup is already uploading; the next finished job triggers another
            try:
                from huggingface_hub import HfApi

                HfApi().upload_folder(
                    repo_id=ARTIFACT_REPO, folder_path=str(REPO / "results"), path_in_repo="pod_results",
                    allow_patterns=["evals/*.json", "compute_ledger.jsonl", "pipeline_state.json", "adapters/**/*.pt",
                                    "adapters/*.pt"],
                    ignore_patterns=["**/cache_*", "**/ct_r1_*", "**/ct_r2_*", "**/pool_*"],
                    commit_message="pod pipeline backup",
                )
            except Exception as e:
                print(f"[pipeline] backup failed (will retry after next job): {e}", flush=True)
            finally:
                self.backup_lock.release()

        self.backup_thread = threading.Thread(target=_up, daemon=True)
        self.backup_thread.start()

    # ---- Job execution ------------------------------------------------------------------------
    # A job that evaluates with `release_gpu_when_generated=True` writes RLVR_GPU_RELEASE_FILE once its
    # generation is done and vLLM is shut down. The pipeline then starts the next GPU job while the first
    # finishes CPU verification ("finisher"). At most one finisher exists; a job whose `requires` touch
    # the finisher's outputs waits for it. The sandbox CPU cap is machine-wide (flock slots), and
    # RLVR_SANDBOX_SLOTS leaves CPUs for the concurrent GPU job so wall-clock test timeouts stay fair.
    def _launch(
        self,
        job: Job,
        *,
        cuda_visible_devices: str | None = None,
        extra_env: dict[str, str] | None = None,
        extra_argv: list[str] | None = None,
        log_suffix: str = "",
    ) -> dict:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_path = LOG_DIR / f"{job.name}{log_suffix}.log"
        release = LOG_DIR / f"{job.name}{log_suffix}.gpu_released"
        release.unlink(missing_ok=True)
        argv = list(job.argv() if callable(job.argv) else job.argv)
        if extra_argv:
            argv.extend(extra_argv)
        env = dict(os.environ)
        if cuda_visible_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)
        if extra_env:
            env.update(extra_env)
        env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        env["PYTHONPATH"] = str(REPO)
        env["RLVR_GPU_RELEASE_FILE"] = str(release)
        env["RLVR_GENERATIONS_DIR"] = str(REPO / "results" / "generations" / job.name)
        env.setdefault("RLVR_SANDBOX_SLOTS", str(sandbox_slots()))
        lf = open(log_path, "a", encoding="utf-8")
        lf.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(argv)}\n")
        lf.flush()
        proc = subprocess.Popen(argv, cwd=str(REPO), stdout=lf, stderr=subprocess.STDOUT, env=env,
                                start_new_session=True)
        return {"job": job, "proc": proc, "lf": lf, "log": log_path, "release": release, "t0": time.time()}

    def _watchdog(self, h: dict) -> bool:
        """Kill a silent job; returns True if it was killed."""
        if time.time() - h["log"].stat().st_mtime > self.stall_sec:
            h["lf"].write(f"\n[pipeline] watchdog: no output for {self.stall_sec / 60:.0f} min, killing\n")
            h["lf"].flush()
            try:
                os.killpg(h["proc"].pid, 9)
            except ProcessLookupError:
                pass
            h["proc"].wait()
            h["killed"] = True
            return True
        return False

    def _finalize(self, h: dict) -> None:
        job, proc = h["job"], h["proc"]
        rc = -9 if h.get("killed") else int(proc.returncode)
        h["lf"].close()
        ok = rc == 0 and job.done()
        wall = round(time.time() - h["t0"], 1)
        self.state["jobs"][job.name] = {"status": "done" if ok else "failed", "rc": rc, "wall_sec": wall}
        self._save()
        print(f"[pipeline] {'DONE' if ok else 'FAILED'} {job.name} rc={rc} wall={wall / 60:.1f}min", flush=True)
        # Always reclaim bulky temporary checkpoint dirs even on failure so a crashed run cannot exhaust disk!
        for d in job.cleanup_dirs:
            shutil.rmtree(REPO / d, ignore_errors=True)
        if ok:
            self._backup_async()

    def _poll_finisher(self) -> None:
        h = self.finisher
        if h is None:
            return
        if h["proc"].poll() is not None or self._watchdog(h):
            self._finalize(h)
            self.finisher = None

    def _join_finisher(self, why: str) -> None:
        if self.finisher is None:
            return
        print(f"[pipeline] waiting for {self.finisher['job'].name} to finish CPU verification ({why})", flush=True)
        while self.finisher is not None:
            self._poll_finisher()
            if self.finisher is not None:
                time.sleep(self.poll_sec)

    def _conflicts_with_finisher(self, job: Job) -> bool:
        if self.finisher is None:
            return False
        outs = set(self.finisher["job"].outputs)
        if not outs:  # unknown outputs: never let a dependent job overlap
            return bool(job.requires)
        return bool(outs & (set(job.requires) | set(job.outputs)))

    def _kill_handle(self, h: dict | None) -> None:
        if h is None:
            return
        proc = h["proc"]
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=5.0)
            except Exception:
                pass
        try:
            h["lf"].close()
        except Exception:
            pass

    def _run_job(self, job: Job) -> str:
        """Run `job` until it exits or releases the GPU. Returns 'exited' or 'released'."""
        h = self._launch(job)
        self.active = h
        try:
            while True:
                time.sleep(self.poll_sec)
                self._poll_finisher()
                if h["proc"].poll() is not None or self._watchdog(h):
                    self.active = None
                    self._finalize(h)
                    return "exited"
                if h["release"].exists():
                    self._join_finisher("only one background finisher at a time")
                    self.state["jobs"][job.name] = {"status": "finishing", "start": h["t0"]}
                    self._save()
                    print(f"[pipeline] GPU released by {job.name}; it finishes CPU verification in the background",
                          flush=True)
                    self.active = None
                    self.finisher = h
                    return "released"
        except BaseException:
            if self.active is h:
                self._kill_handle(h)
                self.active = None
            raise

    def _run_multi_gpu(self, retry_failed: bool) -> None:
        """Dependency-aware multi-GPU scheduler: dispatches ready jobs across `self.gpu_ids` concurrently."""
        stop = threading.Event()
        prev_sigterm = signal.getsignal(signal.SIGTERM)

        def _on_sigterm(_signum, _frame):
            raise SystemExit(143)

        signal.signal(signal.SIGTERM, _on_sigterm)
        threading.Thread(target=self._prefetch_loop, args=(stop,), daemon=True).start()
        pending_idxs: list[int] = []
        for i, job in enumerate(self.jobs):
            st = self.state["jobs"].get(job.name, {})
            if job.done():
                if st.get("status") != "done":
                    self.state["jobs"][job.name] = {**st, "status": "done"}
                    self._save()
                continue
            if st.get("status") == "failed" and not retry_failed:
                continue
            pending_idxs.append(i)

        def _job_vram_weight(job: Job) -> float:
            """Weighted H100 80GB VRAM fraction for 3-way (0.28) and 2-way (0.42) small-job co-packing!"""
            if not job.models:
                return 1.0
            nm = job.name.lower()
            has_14b = any(any(t in m.lower() for t in ("14b", "32b", "70b")) for m, _ in job.models)
            has_mid = any(any(t in m.lower() for t in ("7b", "8b", "9b", "olmo", "llama", "qwen3.5", "qwen35", "acecoder")) for m, _ in job.models)
            has_4b = any(any(t in m.lower() for t in ("4b", "3b")) for m, _ in job.models)
            if has_14b:
                return 1.0
            if has_mid:
                # 0.6B/1.7B student with a 7B teacher (13e_code_inst_v2, 13g_alltok_0.6B, 15_offline/opd 0.6B & 1.7B_code)
                if ("0.6b" in nm or "1.7b" in nm) and not any(t in nm for t in ("7b", "8b", "9b", "olmo", "llama")):
                    return 0.42
                return 1.0
            if has_4b:
                return 0.42
            # Strictly 0.6B / 1.5B / 1.7B models: <=18GB peak VRAM -> 3 concurrent per 80GB H100!
            return 0.28

        def _is_pure_eval_shardable(job: Job) -> bool:
            """True when a heavy multi-variant job already has all adapters saved on disk & supports --variant-shard."""
            nm = job.name
            if nm == "16_olmo_compile":
                ad_d = REPO / "results/adapters/default_v1"
                return all((ad_d / f"{p}_olmo3_7b_s1s2_s{s}.pt").exists() for p in ("fork_default", "alltok_raw") for s in SEEDS)
            if nm in ("17_olmo3_7b", "17_qwen3_8b"):
                sc = nm.split("_", 1)[1]
                ad_d = REPO / "results/adapters/step17_comp"
                p3_ok = (ad_d / f".{sc}_prop3_cache.json").exists()
                ads_ok = all(
                    (ad_d / f"{sc}_s{s}" / f"{k}.pt").exists()
                    for s in SEEDS
                    for k in ("fork_math", "fork_code", "alltok_math", "alltok_code")
                )
                return p3_ok and ads_ok
            if nm == "15_grpo_14B":
                return all(
                    (REPO / CKPT_ONLINE / f"14B_grpo_step15_s{s}/final_lora.pt").exists()
                    and (REPO / CKPT_ONLINE / f"14B_grpo_step15_s{s}/_relex_snaps.pt").exists()
                    for s in SEEDS
                )
            return False

        def _cached_repos_on_disk() -> set[str]:
            cached = set()
            with self.evict_lock:
                cached |= {r for (r, _) in self.fetched}
            for repo in LOCAL_SNAPSHOT_REPOS:
                if _local_snapshot_ready(repo):
                    cached.add(repo)
            try:
                from huggingface_hub import scan_cache_dir

                for r in scan_cache_dir().repos:
                    if r.repo_type == "model" and r.size_on_disk > 500_000_000:
                        cached.add(r.repo_id)
            except Exception:
                pass
            return cached

        def _multi_gpu_priority(job_idx: int) -> tuple[int, int]:
            """Longest-job-first priority so heavy jobs & prerequisite Step-14 jobs start early (zero idle tail)."""
            nm = self.jobs[job_idx].name.lower()
            score = 10
            if nm == "14a_8b":
                score += 75  # Unlocks exact reuse for 17_qwen3_8b, 18_ct_compile_olmo_to_qwen3_8b, and 20_sweeps_8B!
            elif "14b" in nm:
                score += 65
            elif "olmo" in nm or "qwen35" in nm:
                score += 55
            elif "8b" in nm or "llama" in nm:
                score += 35
            elif "4b" in nm:
                score += 20
            if "grpo" in nm or "17_" in nm or "16_olmo_compile" in nm:
                score += 25
            elif "compile_relex" in nm or "ct_opd" in nm or "opd" in nm:
                score += 15
            # Tie-break by earlier plan order
            return (-score, job_idx)

        pending_idxs.sort(key=_multi_gpu_priority)
        self.pending_multi_idxs = pending_idxs
        multi_finishers: list[dict] = []
        shard_groups: dict[str, dict[str, Any]] = {}  # job_name -> {"job": Job, "total": N, "done_handles": list[dict]}
        print(
            f"[pipeline] Multi-GPU mode ACTIVE on GPUs {self.gpu_ids} "
            f"({len(pending_idxs)} pending jobs, LJF + cache-affinity + 3x weighted co-packing + 2-GPU eval sharding)",
            flush=True,
        )

        def _complete_handle(h: dict) -> None:
            sg_key = h.get("shard_group")
            if not sg_key:
                self._finalize(h)
                return
            h["lf"].close()
            sg = shard_groups[sg_key]
            sg["done_handles"].append(h)
            if len(sg["done_handles"]) < sg["total"]:
                rc_part = -9 if h.get("killed") else int(h["proc"].returncode)
                print(
                    f"[pipeline] SHARD DONE {sg_key} ({len(sg['done_handles'])}/{sg['total']}) rc={rc_part} "
                    f"wall={(time.time() - h['t0']) / 60:.1f}min",
                    flush=True,
                )
                return
            job = sg["job"]
            rcs = [-9 if x.get("killed") else int(x["proc"].returncode) for x in sg["done_handles"]]
            rc = 0 if all(r == 0 for r in rcs) else next(r for r in rcs if r != 0)
            ok = rc == 0 and job.done()
            wall = round(time.time() - min(x["t0"] for x in sg["done_handles"]), 1)
            self.state["jobs"][job.name] = {"status": "done" if ok else "failed", "rc": rc, "wall_sec": wall}
            self._save()
            print(f"[pipeline] {'DONE' if ok else 'FAILED'} {job.name} (2-GPU sharded) rc={rc} wall={wall / 60:.1f}min", flush=True)
            for d in job.cleanup_dirs:
                shutil.rmtree(REPO / d, ignore_errors=True)
            if ok:
                self._backup_async()
            del shard_groups[sg_key]

        try:
            while pending_idxs or any(self.active_by_gpu.values()) or multi_finishers:
                # 1. Poll background CPU finishers (released GPU early!)
                still_fin: list[dict] = []
                for fh in multi_finishers:
                    if fh["proc"].poll() is not None or self._watchdog(fh):
                        _complete_handle(fh)
                    else:
                        still_fin.append(fh)
                multi_finishers = still_fin

                # 2. Poll running GPU jobs across all slots (including GPU-release early handoff!)
                for g_id in list(self.active_by_gpu.keys()):
                    still_running: list[dict] = []
                    for h in self.active_by_gpu[g_id]:
                        if h["proc"].poll() is not None or self._watchdog(h):
                            _complete_handle(h)
                        elif h["release"].exists():
                            print(
                                f"[pipeline] GPU {g_id} released by {h['job'].name}; finishing CPU verify in background",
                                flush=True,
                            )
                            multi_finishers.append(h)
                        else:
                            still_running.append(h)
                    if still_running:
                        self.active_by_gpu[g_id] = still_running
                    else:
                        del self.active_by_gpu[g_id]

                # 3. Fill idle GPUs (2-GPU pure-eval sharding when all GPUs idle, else weighted 3x co-packing + cache-affinity!)
                active_outs: set[str] = set()
                for hs in self.active_by_gpu.values():
                    for h in hs:
                        active_outs.update(h["job"].outputs)
                for fh in multi_finishers:
                    active_outs.update(fh["job"].outputs)

                cached_repos = _cached_repos_on_disk()
                launched_any = False

                # 3a. If ALL GPUs (>=2) are completely idle, check for a heavy pure-eval-ready job to 2-GPU shard!
                if len(self.gpu_ids) >= 2 and not any(self.active_by_gpu.values()):
                    shard_pos: int | None = None
                    for pos, idx in enumerate(pending_idxs):
                        job = self.jobs[idx]
                        if not _is_pure_eval_shardable(job):
                            continue
                        if active_outs & (set(job.requires) | set(job.outputs)):
                            continue
                        if any(not (REPO / r).exists() for r in job.requires):
                            continue
                        shard_pos = pos
                        break
                    if shard_pos is not None:
                        idx = pending_idxs.pop(shard_pos)
                        self.cur = idx
                        job = self.jobs[idx]
                        if self._ensure_models(idx, required_for_launch=True):
                            n_sh = len(self.gpu_ids)
                            shard_groups[job.name] = {"job": job, "total": n_sh, "done_handles": []}
                            self.state["jobs"][job.name] = {"status": "running", "start": time.time(), "gpu": ",".join(self.gpu_ids)}
                            self._save()
                            for s_i, g_id in enumerate(self.gpu_ids, 1):
                                print(
                                    f"[pipeline] START {job.name} (step {job.step}) shard {s_i}/{n_sh} on GPU {g_id} "
                                    f"free={_min_storage_free_gb():.0f}GB",
                                    flush=True,
                                )
                                h = self._launch(
                                    job,
                                    cuda_visible_devices=g_id,
                                    extra_argv=["--variant-shard", f"{s_i}/{n_sh}"],
                                    log_suffix=f"_shard{s_i}",
                                )
                                h["vram_weight"] = 1.0
                                h["shard_group"] = job.name
                                self.active_by_gpu.setdefault(g_id, []).append(h)
                            active_outs.update(job.outputs)
                            cached_repos.update(m for m, _ in job.models)
                            launched_any = True
                        else:
                            self.state["jobs"][job.name] = {"status": "blocked", "missing": ["local_snapshot_fetch_failed"]}
                            self._save()
                            print(f"[pipeline] SKIP {job.name}: required local snapshot unavailable after retry", flush=True)

                # 3b. Fill every GPU with weighted co-packing (up to 0.90 total weight -> 3x small / 2x medium / 1x large)
                for g_id in self.gpu_ids:
                    while True:
                        running_on_g = self.active_by_gpu.get(g_id, [])
                        used_w = sum(float(h.get("vram_weight", 1.0)) for h in running_on_g)
                        if used_w >= 0.72:
                            break
                        rem_w = 0.90 - used_w if running_on_g else 1.0

                        pick_pos: int | None = None
                        pick_cached: int | None = None
                        for pos, idx in enumerate(pending_idxs):
                            job = self.jobs[idx]
                            jw = _job_vram_weight(job)
                            if jw > rem_w + 1e-6:
                                continue
                            if active_outs & (set(job.requires) | set(job.outputs)):
                                continue
                            if any(not (REPO / r).exists() for r in job.requires):
                                continue
                            if pick_pos is None:
                                pick_pos = pos
                            if job.models and all(m in cached_repos for m, _ in job.models):
                                pick_cached = pos
                                break
                        chosen_pos = pick_cached if pick_cached is not None else pick_pos
                        if chosen_pos is None:
                            break
                        idx = pending_idxs.pop(chosen_pos)
                        self.cur = idx
                        job = self.jobs[idx]
                        if not self._ensure_models(idx, required_for_launch=True):
                            self.state["jobs"][job.name] = {"status": "blocked", "missing": ["local_snapshot_fetch_failed"]}
                            self._save()
                            print(f"[pipeline] SKIP {job.name}: required local snapshot unavailable after retry", flush=True)
                            continue
                        jw = _job_vram_weight(job)
                        if jw <= 0.30:
                            extra_env = {"RLVR_VLLM_GPU_UTIL_CAP": "0.27"}
                            slot_tag = f"GPU {g_id} (3-way slot w={jw:.2f}, used={used_w + jw:.2f})"
                        elif jw <= 0.50:
                            extra_env = {"RLVR_VLLM_GPU_UTIL_CAP": "0.41"}
                            slot_tag = f"GPU {g_id} (2-way slot w={jw:.2f}, used={used_w + jw:.2f})"
                        else:
                            extra_env = None
                            slot_tag = f"GPU {g_id}"
                        print(
                            f"[pipeline] START {job.name} (step {job.step}) on {slot_tag} free={_min_storage_free_gb():.0f}GB",
                            flush=True,
                        )
                        self.state["jobs"][job.name] = {"status": "running", "start": time.time(), "gpu": g_id}
                        self._save()
                        h = self._launch(job, cuda_visible_devices=g_id, extra_env=extra_env)
                        h["vram_weight"] = jw
                        self.active_by_gpu.setdefault(g_id, []).append(h)
                        active_outs.update(job.outputs)
                        cached_repos.update(m for m, _ in job.models)
                        launched_any = True

                if not any(self.active_by_gpu.values()) and not multi_finishers and not launched_any:
                    # Remaining pending jobs are permanently blocked on missing prerequisites
                    for idx in pending_idxs:
                        job = self.jobs[idx]
                        missing = [r for r in job.requires if not (REPO / r).exists()]
                        self.state["jobs"][job.name] = {"status": "blocked", "missing": missing}
                        self._save()
                        print(f"[pipeline] SKIP {job.name}: missing {missing}", flush=True)
                    break

                if any(self.active_by_gpu.values()) or multi_finishers:
                    time.sleep(self.poll_sec)
        finally:
            stop.set()
            signal.signal(signal.SIGTERM, prev_sigterm)
            for hs in list(self.active_by_gpu.values()):
                for h in hs:
                    self._kill_handle(h)
            for fh in multi_finishers:
                self._kill_handle(fh)
            self.active_by_gpu.clear()
        (REPO / "PIPELINE_FINISHED").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
        if self.backup_thread is not None:
            self.backup_thread.join()
        self._backup_async()
        if self.backup_thread is not None:
            self.backup_thread.join()

    def run(self, retry_failed: bool) -> None:
        if len(self.gpu_ids) > 1:
            self._run_multi_gpu(retry_failed)
            return
        stop = threading.Event()
        prev_sigterm = signal.getsignal(signal.SIGTERM)

        def _on_sigterm(_signum, _frame):
            raise SystemExit(143)

        signal.signal(signal.SIGTERM, _on_sigterm)
        threading.Thread(target=self._prefetch_loop, args=(stop,), daemon=True).start()
        try:
            for i, job in enumerate(self.jobs):
                self.cur = i
                self._poll_finisher()
                st = self.state["jobs"].get(job.name, {})
                if job.done():
                    if st.get("status") != "done":
                        self.state["jobs"][job.name] = {**st, "status": "done"}
                        self._save()
                    continue
                if st.get("status") == "failed" and not retry_failed:
                    continue
                if self._conflicts_with_finisher(job):
                    self._join_finisher(f"{job.name} needs its outputs")
                missing = [r for r in job.requires if not (REPO / r).exists()]
                if missing:
                    self.state["jobs"][job.name] = {"status": "blocked", "missing": missing}
                    self._save()
                    print(f"[pipeline] SKIP {job.name}: missing {missing}", flush=True)
                    continue
                if not self._ensure_models(i, required_for_launch=True):
                    self.state["jobs"][job.name] = {"status": "blocked", "missing": ["local_snapshot_fetch_failed"]}
                    self._save()
                    print(f"[pipeline] SKIP {job.name}: required local snapshot unavailable after retry", flush=True)
                    continue
                print(f"[pipeline] START {job.name} (step {job.step}) free={_min_storage_free_gb():.0f}GB", flush=True)
                self.state["jobs"][job.name] = {"status": "running", "start": time.time()}
                self._save()
                self._run_job(job)
            self._join_finisher("end of queue")
        finally:
            stop.set()
            signal.signal(signal.SIGTERM, prev_sigterm)
            if self.active is not None:
                self._kill_handle(self.active)
                self.active = None
            if self.finisher is not None:
                self._kill_handle(self.finisher)
                self.finisher = None
        (REPO / "PIPELINE_FINISHED").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
        if self.backup_thread is not None:
            self.backup_thread.join()
        self._backup_async()
        if self.backup_thread is not None:
            self.backup_thread.join()


def sandbox_slots() -> int:
    """Machine-wide concurrent test programs: usable CPUs minus 4 (the evaluator + a concurrent GPU job)."""
    from src.eval_harness.verifiers import effective_cpu_count

    return max(1, effective_cpu_count() - 4)


def _enable_fast_downloads() -> None:
    import importlib.util

    if importlib.util.find_spec("hf_transfer") is not None:
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")  # only when installed, else hub raises
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")


def partition_jobs_by_shard(jobs: list[Job], shard_idx: int, num_shards: int) -> list[Job]:
    """Dependency-safe sharding (1-indexed shard_idx in 1..num_shards): keeps connected
    requires/outputs components on the same shard so no shard deadlocks on another shard's outputs."""
    if num_shards <= 1:
        return jobs
    if shard_idx < 1 or shard_idx > num_shards:
        raise ValueError(f"Invalid shard {shard_idx}/{num_shards}: expected 1 <= K <= N")
    n = len(jobs)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    producer: dict[str, int] = {}
    for i, j in enumerate(jobs):
        for o in j.outputs:
            producer[o] = i
    for i, j in enumerate(jobs):
        for r in j.requires:
            if r in producer:
                _union(i, producer[r])

    comps: dict[int, list[int]] = {}
    for i in range(n):
        comps.setdefault(_find(i), []).append(i)

    # Greedy load-balanced assignment of dependency components preserving original order
    ordered_comps = [comps[k] for k in sorted(comps.keys(), key=lambda c: comps[c][0])]
    bucket_load = [0] * num_shards
    selected: set[int] = set()
    for comp in ordered_comps:
        b = min(range(num_shards), key=lambda k: (bucket_load[k], k))
        bucket_load[b] += len(comp)
        if b == shard_idx - 1:
            selected.update(comp)
    return [j for i, j in enumerate(jobs) if i in selected]


def detect_visible_gpu_ids(requested: str = "1") -> list[str]:
    """Resolve list of CUDA device IDs for multi-GPU dispatch ('1', '2', '4', or 'auto')."""
    env_vis = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
    if requested.strip().lower() == "auto":
        if env_vis:
            return env_vis
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True, timeout=5.0
            ).strip()
            ids = [line.strip() for line in out.splitlines() if line.strip()]
            return ids or ["0"]
        except Exception:
            return ["0"]
    n = max(1, int(requested))
    if n == 1:
        return env_vis[:1] if env_vis else ["0"]
    if env_vis:
        return env_vis[:n]
    return [str(i) for i in range(n)]


def main() -> None:
    _enable_fast_downloads()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, nargs="*", default=None)
    ap.add_argument("--only", nargs="*", default=None, help="Run only jobs whose name starts with one of these")
    ap.add_argument("--shard", default=None, help="Dependency-safe multi-pod shard K/N (1-indexed, e.g. 1/2)")
    ap.add_argument("--num-gpus", default="1", help="Number of GPUs to use concurrently ('1', '2', '4', or 'auto')")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--stall-minutes", type=float, default=120.0)
    ap.add_argument("--no-backup", action="store_true")
    args = ap.parse_args()

    jobs = build_jobs()
    if args.steps:
        jobs = [j for j in jobs if j.step in set(args.steps)]
    if args.only:
        jobs = [j for j in jobs if any(j.name.startswith(p) for p in args.only)]
    if args.shard:
        k_str, sep, n_str = args.shard.partition("/")
        if not sep:
            raise ValueError(f"--shard must be K/N (got {args.shard!r})")
        jobs = partition_jobs_by_shard(jobs, int(k_str), int(n_str))
    if args.list:
        for j in jobs:
            print(f"{'done   ' if j.done() else 'pending'} step {j.step:>2}  {j.name}")
        print(f"{sum(not j.done() for j in jobs)} pending / {len(jobs)} jobs")
        return
    gpu_ids = detect_visible_gpu_ids(args.num_gpus)
    Pipeline(jobs, args.stall_minutes, backup=not args.no_backup, gpu_ids=gpu_ids).run(args.retry_failed)


if __name__ == "__main__":
    main()
