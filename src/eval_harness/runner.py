"""High-throughput vLLM evaluator with prefix caching, crash-safe JSON saving, and zero-<think> checks."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .accounting import ComputeTracker
from .benchmarks import BenchmarkSpec, load_benchmark
from .metrics import aggregate_problem_outcomes
from .model_loader import AdapterSpec, MergedModelContext, export_adapters_as_peft_dir
from .verifiers import (
    extract_boxed,
    extract_python_code,
    math_answers_match,
    verify_code_scripts_parallel,
    verify_stdio_problem,
)


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Crash-safe atomic JSON write (temp file + os.replace)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, target)


def score_math_generations(
    spec: BenchmarkSpec,
    generations: Sequence[Sequence[str]],
    *,
    use_sympy: bool = True,
    assert_no_think: bool = False,
) -> dict[str, Any]:
    """Score math generations (list of n_samples responses per problem) and return canonical dict."""
    if len(generations) != len(spec.items):
        raise ValueError(f"Expected {len(spec.items)} problem groups, got {len(generations)}")

    counts: list[int] = []
    think_violations = 0
    for item, resps in zip(spec.items, generations):
        gold = item["gold"]
        c = 0
        for r in resps:
            if assert_no_think and "<think>" in r:
                think_violations += 1
            if math_answers_match(extract_boxed(r), gold, use_sympy=use_sympy):
                c += 1
        counts.append(c)

    if assert_no_think and think_violations > 0:
        raise AssertionError(
            f"enable_thinking=False violated: detected {think_violations} '<think>' emissions on {spec.name}"
        )

    levels = [item["level"] for item in spec.items] if spec.items and "level" in spec.items[0] else None
    problem_ids = [item["id"] for item in spec.items]
    extra: dict[str, Any] = {}
    if assert_no_think:
        extra["think_token_emissions"] = think_violations

    # Optional per-subset breakdown (e.g., AIME 24 / 25 / 26)
    if spec.items and "subset" in spec.items[0]:
        subsets: dict[str, list[int]] = {}
        for item, c in zip(spec.items, counts):
            subsets.setdefault(item["subset"], []).append(c)
        extra["by_subset"] = {
            sub: {
                "n_problems": len(sub_counts),
                "avg_at_k": round(float(np.mean([c / spec.n_samples for c in sub_counts])), 6),
                "pass_at_k": round(float(np.mean([1.0 if c > 0 else 0.0 for c in sub_counts])), 6),
            }
            for sub, sub_counts in subsets.items()
        }

    return aggregate_problem_outcomes(
        counts,
        spec.n_samples,
        levels=levels,
        problem_ids=problem_ids,
        extra=extra,
    )


def score_code_exec_generations(
    spec: BenchmarkSpec,
    generations: Sequence[Sequence[str]],
    *,
    timeout_sec: float = 3.0,
    mem_limit_mb: int = 1024,
    max_workers: int | None = None,
    assert_no_think: bool = False,
) -> dict[str, Any]:
    """Score HumanEval+ / MBPP+ generations in parallel hardened subprocesses."""
    if len(generations) != len(spec.items):
        raise ValueError(f"Expected {len(spec.items)} problem groups, got {len(generations)}")

    flat_scripts: list[str] = []
    think_violations = 0
    for item, resps in zip(spec.items, generations):
        prefix = item.get("prompt_prefix", "")
        ep = item.get("entry_point")
        test_code = item["test_code"]
        for r in resps:
            if assert_no_think and "<think>" in r:
                think_violations += 1
            code = extract_python_code(r, prompt_prefix=prefix, entry_point=ep)
            flat_scripts.append(f"{code}\n\n{test_code}\n")

    if assert_no_think and think_violations > 0:
        raise AssertionError(
            f"enable_thinking=False violated: detected {think_violations} '<think>' emissions on {spec.name}"
        )

    passed = verify_code_scripts_parallel(
        flat_scripts,
        timeout_sec=timeout_sec,
        mem_limit_mb=mem_limit_mb,
        max_workers=max_workers,
    )

    counts: list[int] = []
    n = spec.n_samples
    for i in range(len(spec.items)):
        counts.append(int(sum(passed[i * n : (i + 1) * n])))

    extra: dict[str, Any] = {}
    if assert_no_think:
        extra["think_token_emissions"] = think_violations

    return aggregate_problem_outcomes(
        counts,
        spec.n_samples,
        problem_ids=[item["id"] for item in spec.items],
        extra=extra,
    )


def score_code_stdio_generations(
    spec: BenchmarkSpec,
    generations: Sequence[Sequence[str]],
    *,
    timeout_sec: float = 3.0,
    mem_limit_mb: int = 1024,
    max_workers: int | None = None,
    assert_no_think: bool = False,
) -> dict[str, Any]:
    """Score LiveCodeBench stdin/stdout generations in parallel hardened subprocesses."""
    import concurrent.futures

    if len(generations) != len(spec.items):
        raise ValueError(f"Expected {len(spec.items)} problem groups, got {len(generations)}")

    tasks: list[tuple[str, list[dict]]] = []
    think_violations = 0
    for item, resps in zip(spec.items, generations):
        tcs = item["test_cases"]
        for r in resps:
            if assert_no_think and "<think>" in r:
                think_violations += 1
            code = extract_python_code(r)
            tasks.append((code, tcs))

    if assert_no_think and think_violations > 0:
        raise AssertionError(
            f"enable_thinking=False violated: detected {think_violations} '<think>' emissions on {spec.name}"
        )

    workers = max_workers or min(32, max(4, (os.cpu_count() or 8) * 2))

    def _check(pair):
        code, tcs = pair
        return verify_stdio_problem(code, tcs, timeout_sec=timeout_sec, mem_limit_mb=mem_limit_mb)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        passed = list(ex.map(_check, tasks))

    n = spec.n_samples
    counts = [int(sum(passed[i * n : (i + 1) * n])) for i in range(len(spec.items))]

    extra: dict[str, Any] = {}
    if assert_no_think:
        extra["think_token_emissions"] = think_violations

    return aggregate_problem_outcomes(
        counts,
        spec.n_samples,
        problem_ids=[item["id"] for item in spec.items],
        extra=extra,
    )


class VLLMEvaluator:
    """Single-model vLLM evaluator with prefix caching, native hot-swap LoRA, and tight KV-cache sizing."""

    def __init__(
        self,
        model_path: str,
        *,
        seed: int = 42,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.92,
        max_model_len: int | None = None,
        max_num_seqs: int = 1024,
        max_num_batched_tokens: int = 32768,
        enable_prefix_caching: bool = True,
        enable_lora: bool = False,
        max_lora_rank: int = 32,
        max_loras: int = 8,
    ):
        from vllm import LLM

        kwargs: dict[str, Any] = {
            "model": model_path,
            "dtype": "bfloat16",
            "tensor_parallel_size": tensor_parallel_size,
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_num_seqs": max_num_seqs,
            "max_num_batched_tokens": max_num_batched_tokens,
            "enable_prefix_caching": enable_prefix_caching,
            "enable_chunked_prefill": True,
            "trust_remote_code": True,
            "seed": seed,
        }
        if max_model_len is not None:
            kwargs["max_model_len"] = max_model_len
        if enable_lora:
            kwargs["enable_lora"] = True
            kwargs["max_lora_rank"] = max_lora_rank
            kwargs["max_loras"] = max_loras
        self.llm = LLM(**kwargs)
        self.tokenizer = self.llm.get_tokenizer()
        self.seed = seed
        self.enable_lora = enable_lora
        self._next_lora_id = 1

    def close(self) -> None:
        """Explicitly release vLLM GPU memory when finished."""
        import gc
        import torch

        if hasattr(self, "llm") and self.llm is not None:
            del self.llm
            self.llm = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _make_lora_request(self, peft_dir: str | None, name: str = "adapter"):
        if not peft_dir:
            return None
        from vllm.lora.request import LoRARequest

        req = LoRARequest(name, self._next_lora_id, peft_dir)
        self._next_lora_id += 1
        return req

    def _eval_mc(self, spec: BenchmarkSpec, *, lora_request=None) -> dict[str, Any]:
        from vllm import SamplingParams

        prompts = [item["prompt"] for item in spec.items]
        sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20, seed=self.seed)
        outputs = self.llm.generate(prompts, sp, lora_request=lora_request, use_tqdm=True)

        # Precompute choice-letter token IDs once instead of encoding per question
        letter_id_cache: dict[str, set[int]] = {}
        for item in spec.items:
            for L in item["choice_letters"]:
                if L not in letter_id_cache:
                    ids_sp = self.tokenizer.encode(" " + L, add_special_tokens=False)
                    ids_raw = self.tokenizer.encode(L, add_special_tokens=False)
                    letter_id_cache[L] = {ids_sp[-1] if ids_sp else -1, ids_raw[-1] if ids_raw else -1}

        correct: list[int] = []
        by_domain: dict[str, list[int]] = {}
        for item, out in zip(spec.items, outputs):
            letters = item["choice_letters"]
            top_lp = out.outputs[0].logprobs[0] if out.outputs[0].logprobs else {}
            best_idx = 0
            best_score = -1e9
            for idx, L in enumerate(letters):
                cand_ids = letter_id_cache[L]
                score = max((top_lp[cid].logprob for cid in cand_ids if cid in top_lp), default=-1e9)
                if score > best_score:
                    best_score = score
                    best_idx = idx
            ok = int(best_idx == int(item["gold_idx"]))
            correct.append(ok)
            if "domain" in item:
                by_domain.setdefault(item["domain"], []).append(ok)

        extra: dict[str, Any] = {"accuracy": round(float(np.mean(correct)), 6)}
        if by_domain:
            extra["by_domain"] = {
                dom: round(float(np.mean(vals)), 6) for dom, vals in sorted(by_domain.items())
            }
        return aggregate_problem_outcomes(
            correct,
            1,
            ks=[1],
            problem_ids=[item["id"] for item in spec.items],
            extra=extra,
        )

    def evaluate_suite(
        self,
        spec: BenchmarkSpec,
        *,
        assert_no_think: bool = False,
        code_timeout_sec: float = 3.0,
        code_mem_limit_mb: int = 1024,
        return_logprobs: bool = False,
        lora_request=None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if spec.kind == "mc":
            res = self._eval_mc(spec, lora_request=lora_request)
            res["eval_sec"] = round(time.perf_counter() - t0, 2)
            return res

        from vllm import SamplingParams

        prompts = [item["prompt"] for item in spec.items]
        sp = SamplingParams(
            n=spec.n_samples,
            temperature=spec.temperature,
            top_p=spec.top_p,
            max_tokens=spec.max_new_tokens,
            stop=spec.stop or None,
            seed=self.seed,
            logprobs=1 if return_logprobs else None,
        )
        t_gen = time.perf_counter()
        outputs = self.llm.generate(prompts, sp, lora_request=lora_request, use_tqdm=True)
        gen_sec = round(time.perf_counter() - t_gen, 2)

        generations = [[cand.text for cand in out.outputs] for out in outputs]
        tok_lens = [len(cand.token_ids) for out in outputs for cand in out.outputs]
        chosen_nlls = []
        if return_logprobs:
            for out in outputs:
                for cand in out.outputs:
                    if cand.logprobs:
                        for tid, lp_dict in zip(cand.token_ids, cand.logprobs):
                            if lp_dict and tid in lp_dict:
                                chosen_nlls.append(-float(lp_dict[tid].logprob))

        t_ver = time.perf_counter()
        if spec.kind == "math":
            res = score_math_generations(spec, generations, assert_no_think=assert_no_think)
        elif spec.kind == "code_exec":
            res = score_code_exec_generations(
                spec,
                generations,
                timeout_sec=code_timeout_sec,
                mem_limit_mb=code_mem_limit_mb,
                assert_no_think=assert_no_think,
            )
        elif spec.kind == "code_stdio":
            res = score_code_stdio_generations(
                spec,
                generations,
                timeout_sec=code_timeout_sec,
                mem_limit_mb=code_mem_limit_mb,
                assert_no_think=assert_no_think,
            )
        else:
            raise ValueError(f"Unsupported benchmark kind: {spec.kind}")

        res["gen_sec"] = gen_sec
        res["verify_sec"] = round(time.perf_counter() - t_ver, 2)
        res["eval_sec"] = round(time.perf_counter() - t0, 2)
        res["mean_gen_tokens"] = round(float(np.mean(tok_lens)), 2) if tok_lens else 0.0
        if chosen_nlls:
            res["mean_chosen_nll"] = round(float(np.mean(chosen_nlls)), 5)
        return res


    def generate_suites_megabatch(
        self,
        specs: Sequence[BenchmarkSpec],
        *,
        lora_request=None,
        seed: int | None = None,
    ) -> tuple[dict[str, tuple[list[list[str]], list[int]]], float]:
        """Generate ALL generative benchmarks in ONE combined vLLM call (zero pipeline drain!).

        Returns (raw_by_suite, total_gen_sec) so CPU verification can run asynchronously while
        the GPU immediately starts the next adapter variant.
        """
        from vllm import SamplingParams

        eff_seed = self.seed if seed is None else int(seed)
        all_prompts: list[str] = []
        all_sps: list[Any] = []
        slices: list[tuple[str, int, int]] = []
        for spec in specs:
            if spec.kind == "mc":
                continue
            sp = SamplingParams(
                n=spec.n_samples,
                temperature=spec.temperature,
                top_p=spec.top_p,
                max_tokens=spec.max_new_tokens,
                stop=spec.stop or None,
                seed=eff_seed,
            )
            st = len(all_prompts)
            for item in spec.items:
                all_prompts.append(item["prompt"])
                all_sps.append(sp)
            slices.append((spec.name, st, len(all_prompts)))

        if not all_prompts:
            return {}, 0.0

        t0 = time.perf_counter()
        outputs = self.llm.generate(all_prompts, all_sps, lora_request=lora_request, use_tqdm=True)
        gen_sec = round(time.perf_counter() - t0, 2)

        raw_by_suite: dict[str, tuple[list[list[str]], list[int]]] = {}
        for name, st, ed in slices:
            sub = outputs[st:ed]
            gens = [[cand.text for cand in out.outputs] for out in sub]
            lens = [len(cand.token_ids) for out in sub for cand in out.outputs]
            raw_by_suite[name] = (gens, lens)
        return raw_by_suite, gen_sec


def _score_raw_suites_cpu(
    specs: Sequence[BenchmarkSpec],
    raw_by_suite: dict[str, tuple[list[list[str]], list[int]]],
    mc_results: dict[str, dict[str, Any]],
    total_gen_sec: float,
    *,
    assert_no_think: bool = False,
    code_timeout_sec: float = 3.0,
    code_mem_limit_mb: int = 1024,
) -> dict[str, Any]:
    """Pure-CPU verification of mega-batched vLLM outputs (runs overlapped with next GPU variant!)."""
    out: dict[str, Any] = dict(mc_results)
    for spec in specs:
        if spec.kind == "mc":
            continue
        gens, tok_lens = raw_by_suite[spec.name]
        t_ver = time.perf_counter()
        if spec.kind == "math":
            res = score_math_generations(spec, gens, assert_no_think=assert_no_think)
        elif spec.kind == "code_exec":
            res = score_code_exec_generations(
                spec, gens, timeout_sec=code_timeout_sec, mem_limit_mb=code_mem_limit_mb, assert_no_think=assert_no_think
            )
        elif spec.kind == "code_stdio":
            res = score_code_stdio_generations(
                spec, gens, timeout_sec=code_timeout_sec, mem_limit_mb=code_mem_limit_mb, assert_no_think=assert_no_think
            )
        else:
            raise ValueError(f"Unsupported benchmark kind: {spec.kind}")
        res["verify_sec"] = round(time.perf_counter() - t_ver, 2)
        res["megabatch_gen_sec"] = total_gen_sec
        res["mean_gen_tokens"] = round(float(np.mean(tok_lens)), 2) if tok_lens else 0.0
        out[spec.name] = res
    return out


def recommend_max_model_len(suites: Sequence[str], max_new_tokens_override: int | None = None) -> int:
    """Choose a tight max_model_len so vLLM allocates maximum KV-cache concurrency on 80GB GPUs."""
    heavy = {"aime_24_26", "olympiadbench"}
    if max_new_tokens_override is not None:
        return int(max_new_tokens_override) + 1536
    if any(s in heavy for s in suites):
        return 6144
    return 2048


def evaluate_variants_single_vllm_session(
    *,
    base_model: str,
    variants: Sequence[tuple[str, Sequence[AdapterSpec]]],
    suites: Sequence[str],
    prompt_mode: str = "base",
    seed: int = 42,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.92,
    max_model_len: int | None = None,
    max_lora_rank: int = 32,
    n_samples_override: int | None = None,
    max_new_tokens_override: int | None = None,
    on_variant_done=None,
) -> dict[str, dict[str, Any]]:
    """Evaluate Base + N adapter variants in ONE persistent vLLM session with mega-batching + async CPU verify.

    Combines 4 systems wins:
      1. Zero-restart native vLLM LoRA hot-swap (1 CUDA-graph compile & shared prefix cache).
      2. Mega-batched multi-suite generation (single llm.generate() per variant, zero pipeline drain).
      3. Tight max_model_len + max_num_seqs=1024 for maximum HBM3 decode throughput.
      4. Background CPU verification overlapped with the next variant's GPU generation (~0s verify overhead).
    """
    import concurrent.futures
    import shutil
    import tempfile

    eff_max_len = max_model_len or recommend_max_model_len(suites, max_new_tokens_override)
    has_adapters = any(len(v[1]) > 0 for v in variants)

    try:
        evaluator = VLLMEvaluator(
            base_model,
            seed=seed,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=eff_max_len,
            enable_lora=has_adapters,
            max_lora_rank=max_lora_rank,
        )
        lora_mode = True
    except Exception as e:
        print(f"[vLLM LoRA fallback] Native LoRA init failed ({e}); falling back to merged eval.", flush=True)
        lora_mode = False
        evaluator = None

    results: dict[str, dict[str, Any]] = {}
    assert_no_think = prompt_mode == "instruct"

    if lora_mode and evaluator is not None:
        tmp_root = Path(tempfile.mkdtemp(prefix="vllm_peft_"))
        pending_futs: list[tuple[str, Any]] = []
        try:
            specs = [
                load_benchmark(
                    s,
                    prompt_mode=prompt_mode,
                    tokenizer=evaluator.tokenizer,
                    n_samples_override=n_samples_override,
                    max_new_tokens_override=max_new_tokens_override,
                )
                for s in suites
            ]
            mc_specs = [sp for sp in specs if sp.kind == "mc"]
            gen_specs = [sp for sp in specs if sp.kind != "mc"]

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as verify_pool:
                for item in variants:
                    vname = item[0]
                    ad_specs = item[1]
                    v_seed = item[2] if len(item) >= 3 else seed
                    lora_req = None
                    if ad_specs:
                        peft_dir, _ = export_adapters_as_peft_dir(ad_specs, tmp_root / vname)
                        lora_req = evaluator._make_lora_request(peft_dir, name=vname)

                    mc_res: dict[str, dict[str, Any]] = {}
                    for msp in mc_specs:
                        mc_res[msp.name] = evaluator.evaluate_suite(msp, lora_request=lora_req)

                    raw_by_suite, gen_sec = evaluator.generate_suites_megabatch(
                        gen_specs, lora_request=lora_req, seed=v_seed
                    )

                    def _verify_and_cb(vn=vname, raw=raw_by_suite, mcr=mc_res, gs=gen_sec):
                        v_bench = _score_raw_suites_cpu(
                            specs, raw, mcr, gs, assert_no_think=assert_no_think
                        )
                        for sname, sres in v_bench.items():
                            print(
                                f"[{vn} | {sname}] avg@k={sres['avg_at_k']:.4f} "
                                f"Pass@k={sres['pass_at_k']:.4f} (gen={gs}s, ver={sres.get('verify_sec', 0)}s)",
                                flush=True,
                            )
                        results[vn] = v_bench
                        if on_variant_done is not None:
                            on_variant_done(vn, v_bench)
                        return v_bench

                    # Dispatch CPU verification in background while GPU immediately begins next variant!
                    pending_futs.append((vname, verify_pool.submit(_verify_and_cb)))

                for _, fut in pending_futs:
                    fut.result()
        finally:
            evaluator.close()
            shutil.rmtree(tmp_root, ignore_errors=True)
        return results

    # Fallback path: merge each variant cleanly if architecture does not support vLLM LoRA
    for item in variants:
        vname = item[0]
        ad_specs = item[1]
        v_seed = item[2] if len(item) >= 3 else seed
        ctx = MergedModelContext(base_model, ad_specs)
        with ctx as resolved_path:
            ev = VLLMEvaluator(
                resolved_path,
                seed=v_seed,
                tensor_parallel_size=tensor_parallel_size,
                gpu_memory_utilization=gpu_memory_utilization,
                max_model_len=eff_max_len,
            )
            try:
                specs = [
                    load_benchmark(
                        s,
                        prompt_mode=prompt_mode,
                        tokenizer=ev.tokenizer,
                        n_samples_override=n_samples_override,
                        max_new_tokens_override=max_new_tokens_override,
                    )
                    for s in suites
                ]
                mc_res = {sp.name: ev.evaluate_suite(sp) for sp in specs if sp.kind == "mc"}
                raw_by_suite, gen_sec = ev.generate_suites_megabatch(
                    [sp for sp in specs if sp.kind != "mc"], seed=v_seed
                )
                v_bench = _score_raw_suites_cpu(specs, raw_by_suite, mc_res, gen_sec, assert_no_think=assert_no_think)
                for sname, sres in v_bench.items():
                    print(
                        f"[{vname} | {sname}] avg@k={sres['avg_at_k']:.4f} "
                        f"Pass@k={sres['pass_at_k']:.4f} (gen={gen_sec}s)",
                        flush=True,
                    )
            finally:
                ev.close()
        results[vname] = v_bench
        if on_variant_done is not None:
            on_variant_done(vname, v_bench)
    return results


def run_evaluation_job(
    *,
    model: str,
    suites: Sequence[str],
    output_path: str,
    adapters: Sequence[AdapterSpec] = (),
    prompt_mode: str = "base",
    seed: int = 42,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.92,
    max_model_len: int | None = None,
    n_samples_override: int | None = None,
    max_new_tokens_override: int | None = None,
    resume: bool = True,
    ledger_path: str | None = "results/compute_ledger.jsonl",
    hourly_rate_usd: float = 2.50,
) -> dict[str, Any]:
    """End-to-end evaluation entry point with tight KV-cache sizing and crash-safe resume."""
    out_file = Path(output_path)
    tracker = ComputeTracker(
        run_id=out_file.stem,
        scale=model,
        method="eval",
        n_gpus=tensor_parallel_size,
        hourly_rate_usd=hourly_rate_usd,
    )

    if resume and out_file.exists():
        with open(out_file, "r", encoding="utf-8") as f:
            report = json.load(f)
        tracker.load_prior_compute(report.get("compute"))
    else:
        report = {
            "meta": {
                "model": model,
                "adapters": [{"path": a.path, "scale": a.scale} for a in adapters],
                "prompt_mode": prompt_mode,
                "seed": seed,
                "engine": "vllm",
                "prefix_caching": True,
            },
            "benchmarks": {},
        }

    pending = [s for s in suites if s not in report["benchmarks"]]
    if not pending:
        return report

    eff_max_len = max_model_len or recommend_max_model_len(pending, max_new_tokens_override)
    ctx = MergedModelContext(model, adapters)
    with ctx as resolved_path:
        if ctx.merge_sec > 0:
            tracker.record_stage("merge", ctx.merge_sec)
        report["meta"]["merge_sec"] = ctx.merge_sec
        evaluator = VLLMEvaluator(
            resolved_path,
            seed=seed,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=eff_max_len,
        )
        try:
            assert_no_think = prompt_mode == "instruct"
            for suite_name in pending:
                spec = load_benchmark(
                    suite_name,
                    prompt_mode=prompt_mode,
                    tokenizer=evaluator.tokenizer,
                    n_samples_override=n_samples_override,
                    max_new_tokens_override=max_new_tokens_override,
                )
                with tracker.stage("eval"):
                    res = evaluator.evaluate_suite(spec, assert_no_think=assert_no_think)
                report["benchmarks"][suite_name] = res
                report["compute"] = tracker.summary()
                report["meta"]["total_wall_sec"] = report["compute"]["total_wall_sec"]
                atomic_write_json(out_file, report)
                print(
                    f"[{suite_name}] n={res['n_problems']} k={res['n_samples']} | "
                    f"avg@k={res['avg_at_k']:.4f} Pass@k={res['pass_at_k']:.4f} | "
                    f"{res['eval_sec']}s",
                    flush=True,
                )
        finally:
            evaluator.close()

    if ledger_path:
        tracker.append_ledger(ledger_path)
    return report
