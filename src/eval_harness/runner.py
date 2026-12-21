"""High-throughput vLLM evaluator with prefix caching, crash-safe JSON saving, and zero-<think> checks."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .accounting import ComputeTracker
from .benchmarks import BenchmarkSpec, load_benchmark
from .gpu_profile import (
    best_kv_cache_dtype,
    best_vllm_quantization,
    get_gpu_profile,
    is_14b_plus_model,
    is_hybrid_or_vlm_model,
    is_mha_high_kv_model,
    recommend_vllm_limits,
)
from .metrics import aggregate_problem_outcomes
from .model_loader import AdapterSpec, LazyMergedDir, MergedModelContext, PreMergedDir, export_adapters_as_peft_dir
from .verifiers import (
    effective_cpu_count,
    extract_boxed,
    extract_python_code,
    math_answers_match,
    run_parallel_with_progress,
    verify_code_scripts_parallel,
    verify_stdio_problem,
)


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Crash-safe, thread-safe atomic JSON write (unique temp file + os.replace)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, target)


def atomic_update_json(path: str | Path, update_fn) -> dict[str, Any]:
    """Process-safe read-modify-write under flock (safe for 2-GPU data-parallel variant shards)."""
    import fcntl

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.with_name(f".{target.name}.lock")
    with open(lock_path, "a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            cur = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
            updated = update_fn(cur)
            atomic_write_json(target, updated)
            return updated
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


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
    match_cache: dict[tuple[str | None, Any], bool] = {}
    n_total = len(spec.items)
    t_last = time.perf_counter()
    for p_idx, (item, resps) in enumerate(zip(spec.items, generations), 1):
        gold = item["gold"]
        gold_key = tuple(gold) if isinstance(gold, list) else gold
        c = 0
        for r in resps:
            if assert_no_think and "<think>" in r:
                think_violations += 1
            pred = extract_boxed(r)
            ckey = (pred, gold_key)
            ok = match_cache.get(ckey)
            if ok is None:
                ok = math_answers_match(pred, gold, use_sympy=use_sympy)
                match_cache[ckey] = ok
            if ok:
                c += 1
        counts.append(c)
        if p_idx % 250 == 0 and (time.perf_counter() - t_last) >= 30.0:
            print(f"[verify math {spec.name}] {p_idx}/{n_total} problems scored", flush=True)
            t_last = time.perf_counter()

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
    progress_label: str | None = None,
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
        progress_label=progress_label or spec.name,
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
    progress_label: str | None = None,
) -> dict[str, Any]:
    """Score LiveCodeBench stdin/stdout generations in parallel hardened subprocesses."""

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

    workers = max_workers or min(64, max(4, effective_cpu_count() // 2))

    # Identical code for the same problem (same test cases) is verified once; verdict is shared.
    n_per = spec.n_samples
    uniq: dict[tuple[int, str], int] = {}
    order = [uniq.setdefault((i // n_per, code), len(uniq)) for i, (code, _) in enumerate(tasks)]
    uniq_tasks = [(code, spec.items[pi]["test_cases"]) for (pi, code) in uniq]

    def _check(pair):
        code, tcs = pair
        return verify_stdio_problem(code, tcs, timeout_sec=timeout_sec, mem_limit_mb=mem_limit_mb)

    verdicts = run_parallel_with_progress(_check, uniq_tasks, workers=workers, label=progress_label or spec.name)
    passed = [verdicts[i] for i in order]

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
        revision: str | None = None,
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
        kv_cache_dtype: str = "auto",
    ):
        from vllm import LLM

        os.environ.setdefault("VLLM_RELOAD_MODE", "direct")
        eff_kv = best_kv_cache_dtype(model_path, kv_cache_dtype)
        eff_quant = best_vllm_quantization(model_path)
        kwargs: dict[str, Any] = {
            "model": model_path,
            "dtype": "bfloat16",
            "kv_cache_dtype": eff_kv,
            "tensor_parallel_size": tensor_parallel_size,
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_num_seqs": max_num_seqs,
            "max_num_batched_tokens": max_num_batched_tokens,
            "enable_prefix_caching": enable_prefix_caching,
            "enable_chunked_prefill": True,
            "performance_mode": "throughput",
            "async_scheduling": True,
            "disable_log_stats": True,
            "trust_remote_code": True,
            "seed": seed,
        }
        # Lossless parameter-free GPU suffix speculative decoding (exact BF16 rejection sampling, zero quantization).
        # Adaptive k=8 when bandwidth-bound (max_num_seqs <= 256) and k=6 otherwise; 16384 cached requests keeps
        # suffix corpus warm across variants via in-place reload_weights!
        _spec_env = os.environ.get("RLVR_VLLM_SUFFIX_SPEC", os.environ.get("RLVR_VLLM_OLMO_SUFFIX_SPEC", "1")).strip().lower()
        if (
            _spec_env not in ("0", "false", "no", "off")
            and not enable_lora
            and not is_hybrid_or_vlm_model(model_path)
            and (max_model_len or 0) >= 1536
        ):
            _default_k = "8" if int(max_num_seqs) <= 256 else "6"
            kwargs["speculative_config"] = {
                "method": "suffix",
                "num_speculative_tokens": int(os.environ.get("RLVR_VLLM_SUFFIX_SPEC_K", _default_k)),
                "suffix_decoding_max_tree_depth": 24,
                "suffix_decoding_max_cached_requests": 16384,
            }
        if eff_quant is not None and not enable_lora:
            kwargs["quantization"] = eff_quant
        if revision is not None:
            kwargs["revision"] = revision
            kwargs["tokenizer_revision"] = revision
        if max_model_len is not None:
            kwargs["max_model_len"] = max_model_len
        if enable_lora:
            kwargs["enable_lora"] = True
            kwargs["max_lora_rank"] = max_lora_rank
            kwargs["max_loras"] = max_loras
        # Skip unused vision tower memory & cap Mamba/DeltaNet state concurrency on hybrid/VLM models
        try:
            from transformers import AutoConfig

            hf_cfg = AutoConfig.from_pretrained(model_path, revision=revision, trust_remote_code=True)
            mtype = str(getattr(hf_cfg, "model_type", "")).lower()
            if getattr(hf_cfg, "vision_config", None) is not None:
                kwargs["language_model_only"] = True
            if "qwen3_5" in mtype or "mamba" in mtype or "hybrid" in mtype:
                hyb_cap = 512 if get_gpu_profile().is_80gb_class else 256
                kwargs["max_num_seqs"] = min(int(kwargs["max_num_seqs"]), hyb_cap)
        except Exception:
            pass
        def _init_llm(kw: dict[str, Any]):
            cur_kw = dict(kw)
            for _ in range(5):
                try:
                    return LLM(**cur_kw)
                except TypeError as te:
                    msg = str(te)
                    dropped = False
                    for opt_k in ("async_scheduling", "performance_mode", "disable_log_stats", "speculative_config"):
                        if opt_k in cur_kw and (opt_k in msg or "unexpected keyword" in msg):
                            cur_kw.pop(opt_k, None)
                            dropped = True
                            break
                    if dropped:
                        continue
                    if "language_model_only" in cur_kw:
                        cur_kw.pop("language_model_only")
                        cur_kw["limit_mm_per_prompt"] = {"image": 0, "video": 0}
                        continue
                    if "limit_mm_per_prompt" in cur_kw:
                        cur_kw.pop("limit_mm_per_prompt", None)
                        continue
                    raise
            return LLM(**cur_kw)

        try:
            self.llm = _init_llm(kwargs)
        except Exception as e:
            # Always pop async_scheduling or optional suffix dict keys BEFORE dropping speculative_config!
            if "async_scheduling" in kwargs:
                print(f"[vLLM] async_scheduling unsupported ({e}); retrying without it", flush=True)
                kwargs.pop("async_scheduling", None)
                try:
                    self.llm = _init_llm(kwargs)
                except Exception as e2:
                    e = e2
                    self.llm = None
            else:
                self.llm = None
            if self.llm is None:
                if isinstance(kwargs.get("speculative_config"), dict) and "suffix_decoding_max_cached_requests" in kwargs["speculative_config"]:
                    kwargs["speculative_config"] = {
                        k: v for k, v in kwargs["speculative_config"].items() if k != "suffix_decoding_max_cached_requests"
                    }
                    try:
                        self.llm = _init_llm(kwargs)
                    except Exception as e2:
                        e = e2
                        self.llm = None
            if self.llm is None:
                if "speculative_config" in kwargs:
                    print(f"[vLLM] speculative_config unsupported ({e}); falling back to standard decode", flush=True)
                    kwargs.pop("speculative_config", None)
                    self.llm = _init_llm(kwargs)
                elif "performance_mode" in kwargs:
                    print(f"[vLLM] performance_mode unsupported ({e}); retrying without it", flush=True)
                    kwargs.pop("performance_mode", None)
                    self.llm = _init_llm(kwargs)
                elif "quantization" in kwargs:
                    print(f"[vLLM] quantization={kwargs['quantization']} unsupported ({e}); falling back to BF16", flush=True)
                    kwargs.pop("quantization", None)
                    self.llm = _init_llm(kwargs)
                elif kwargs.get("kv_cache_dtype", "auto") != "auto":
                    print(f"[vLLM] kv_cache_dtype={kwargs['kv_cache_dtype']} unsupported ({e}); falling back to 'auto'", flush=True)
                    kwargs["kv_cache_dtype"] = "auto"
                    self.llm = _init_llm(kwargs)
                elif int(kwargs.get("max_num_batched_tokens", 0)) > 8192 or int(kwargs.get("max_num_seqs", 0)) > 128:
                    # Auto-recover from tight KV cache / activation profiling OOM by halving batch/graph caps
                    kwargs["max_num_seqs"] = max(64, min(256, int(kwargs["max_num_seqs"]) // 2))
                    kwargs["max_num_batched_tokens"] = max(4096, min(8192, int(kwargs["max_num_batched_tokens"]) // 2))
                    print(
                        f"[vLLM] init failed ({e}); retrying with conservative limits "
                        f"max_num_seqs={kwargs['max_num_seqs']}, max_num_batched_tokens={kwargs['max_num_batched_tokens']}",
                        flush=True,
                    )
                    self.llm = _init_llm(kwargs)
                else:
                    raise
        self.tokenizer = self.llm.get_tokenizer()
        self.seed = seed
        self.enable_lora = enable_lora
        self._next_lora_id = 1

    def close(self) -> None:
        """Explicitly shut down vLLM EngineCore child and release GPU memory immediately."""
        import gc
        import torch

        if hasattr(self, "llm") and self.llm is not None:
            try:
                eng = getattr(self.llm, "llm_engine", None)
                ec = getattr(eng, "engine_core", None)
                if ec is not None and hasattr(ec, "shutdown"):
                    ec.shutdown()
            except Exception:
                pass
            del self.llm
            self.llm = None
        gc.collect()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()

    def reload_merged_weights(self, weights_path: str) -> bool:
        """Swap merged safetensors weights in-place inside a running vLLM 0.35+ engine (~3s vs ~55s reboot!).

        Always resets the prefix cache afterward so zero KV state leaks across variants.
        Returns True on success, False if unsupported (caller cleanly falls back to rebooting vLLM).
        """
        if self.llm is None or not Path(weights_path).is_dir():
            return False
        if not hasattr(self.llm, "collective_rpc") or not hasattr(self.llm, "reset_prefix_cache"):
            return False
        try:
            t0 = time.perf_counter()
            try:
                self.llm.collective_rpc(
                    "reload_weights",
                    kwargs={"weights_path": str(weights_path), "is_checkpoint_format": True},
                )
            except TypeError:
                self.llm.collective_rpc("reload_weights", kwargs={"weights_path": str(weights_path)})
            self.llm.reset_prefix_cache()
            print(f"[vLLM] In-place reload_weights succeeded in {time.perf_counter() - t0:.2f}s", flush=True)
            return True
        except Exception as e:
            print(f"[vLLM] In-place reload_weights unavailable ({e}); falling back to fresh engine", flush=True)
            return False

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
        """Generate ALL generative benchmarks in ONE combined vLLM call (longest-job-first scheduling!)."""
        from vllm import SamplingParams

        eff_seed = self.seed if seed is None else int(seed)
        gen_specs = sorted([sp for sp in specs if sp.kind != "mc"], key=_ljf_suite_sort_key, reverse=True)
        # Build per-prompt entries: (suite_name, item_idx, prompt, SamplingParams, max_new_tokens)
        long_entries: list[tuple[str, int, str, Any]] = []
        short_entries: list[tuple[str, int, str, Any]] = []
        suite_counts: dict[str, int] = {}
        for spec in gen_specs:
            sp = SamplingParams(
                n=spec.n_samples,
                temperature=spec.temperature,
                top_p=spec.top_p,
                max_tokens=spec.max_new_tokens,
                stop=spec.stop or None,
                seed=eff_seed,
            )
            suite_counts[spec.name] = len(spec.items)
            bucket = long_entries if int(spec.max_new_tokens) >= 4096 else short_entries
            for i_idx, item in enumerate(spec.items):
                bucket.append((spec.name, i_idx, item["prompt"], sp))

        # On <45GB GPUs (L4/A100-40GB) or MHA models (OLMo), interleave >=4096-tok prompts into the
        # first ~65% of shorter prompts so high max_num_seqs (256-384) never saturates KV with 100% AIME!
        prof = get_gpu_profile()
        should_interleave = bool(
            long_entries
            and short_entries
            and (prof.gpu_total_gb < 45.0 or is_mha_high_kv_model(getattr(self, "model_path", "")))
        )
        if should_interleave:
            ordered: list[tuple[str, int, str, Any]] = []
            # Front-load long prompts across the first ~65% of short prompts so stragglers still finish early!
            target_short_span = max(len(long_entries), int(len(short_entries) * 0.65))
            stride = max(2, target_short_span // max(1, len(long_entries)))
            li, si = 0, 0
            while li < len(long_entries) or si < len(short_entries):
                if li < len(long_entries):
                    ordered.append(long_entries[li])
                    li += 1
                for _ in range(stride):
                    if si < len(short_entries):
                        ordered.append(short_entries[si])
                        si += 1
                    else:
                        break
        else:
            ordered = long_entries + short_entries

        if not ordered:
            return {}, 0.0

        all_prompts = [e[2] for e in ordered]
        all_sps = [e[3] for e in ordered]
        t0 = time.perf_counter()
        outputs = self.llm.generate(all_prompts, all_sps, lora_request=lora_request, use_tqdm=True)
        gen_sec = round(time.perf_counter() - t0, 2)

        gens_by_suite: dict[str, list[list[str]]] = {nm: [[] for _ in range(cnt)] for nm, cnt in suite_counts.items()}
        lens_by_suite: dict[str, list[int]] = {nm: [] for nm in suite_counts}
        for (sname, i_idx, _, _), out in zip(ordered, outputs):
            gens_by_suite[sname][i_idx] = [cand.text for cand in out.outputs]
            lens_by_suite[sname].extend(len(cand.token_ids) for cand in out.outputs)
        raw_by_suite: dict[str, tuple[list[list[str]], list[int]]] = {
            nm: (gens_by_suite[nm], lens_by_suite[nm]) for nm in suite_counts
        }
        return raw_by_suite, gen_sec


    def generate_multi_lora_chunk(
        self,
        specs: Sequence[BenchmarkSpec],
        chunk_entries: Sequence[tuple[str, Any, int]],
    ) -> tuple[dict[str, dict[str, tuple[list[list[str]], list[int]]]], float]:
        """Simultaneously generate ALL benchmarks across up to `max_loras` adapters with LJF + adapter grouping.

        Schedules longest-max-token suites (AIME/OlympiadBench) FIRST so shorter suites backfill KV slots
        during straggler tails, and groups by (suite, adapter, item) so decode batches stay concentrated
        on one active LoRA at a time (eliminating the 20-33% Punica multi-LoRA fragmentation tax).
        """
        from vllm import SamplingParams

        gen_specs = sorted([sp for sp in specs if sp.kind != "mc"], key=_ljf_suite_sort_key, reverse=True)
        all_prompts: list[str] = []
        all_sps: list[Any] = []
        all_loras: list[Any] = []
        # Map each output index back to (vname, suite_name, item_idx)
        index_map: list[tuple[str, str, int]] = []

        sp_cache: dict[tuple[str, int], Any] = {}
        for spec in gen_specs:
            for _, _, v_seed in chunk_entries:
                key = (spec.name, int(v_seed))
                if key not in sp_cache:
                    sp_cache[key] = SamplingParams(
                        n=spec.n_samples,
                        temperature=spec.temperature,
                        top_p=spec.top_p,
                        max_tokens=spec.max_new_tokens,
                        stop=spec.stop or None,
                        seed=int(v_seed),
                    )
            for vname, lora_req, v_seed in chunk_entries:
                sp_v = sp_cache[(spec.name, int(v_seed))]
                for item_idx, item in enumerate(spec.items):
                    all_prompts.append(item["prompt"])
                    all_sps.append(sp_v)
                    all_loras.append(lora_req)
                    index_map.append((vname, spec.name, item_idx))

        if not all_prompts:
            return {vname: {} for vname, _, _ in chunk_entries}, 0.0

        t0 = time.perf_counter()
        outputs = self.llm.generate(all_prompts, all_sps, lora_request=all_loras, use_tqdm=True)
        chunk_gen_sec = round(time.perf_counter() - t0, 2)

        # Scatter back to exact original per-suite problem ordering
        by_variant_gens: dict[str, dict[str, list[list[str]]]] = {
            vname: {spec.name: [None] * len(spec.items) for spec in gen_specs}  # type: ignore[list-item]
            for vname, _, _ in chunk_entries
        }
        by_variant_lens: dict[str, dict[str, list[int]]] = {
            vname: {spec.name: [] for spec in gen_specs} for vname, _, _ in chunk_entries
        }
        for out, (vname, sname, item_idx) in zip(outputs, index_map):
            by_variant_gens[vname][sname][item_idx] = [cand.text for cand in out.outputs]
            by_variant_lens[vname][sname].extend(len(cand.token_ids) for cand in out.outputs)

        by_variant: dict[str, dict[str, tuple[list[list[str]], list[int]]]] = {
            vname: {sname: (by_variant_gens[vname][sname], by_variant_lens[vname][sname]) for sname in by_variant_gens[vname]}
            for vname, _, _ in chunk_entries
        }
        return by_variant, chunk_gen_sec


def save_generations(spec: BenchmarkSpec, gens: Sequence[Sequence[str]], tag: str | None) -> Path | None:
    """Archive raw generations to $RLVR_GENERATIONS_DIR/<tag>__<suite>.json.gz (no-op if unset)."""
    import gzip
    import re

    root = os.environ.get("RLVR_GENERATIONS_DIR")
    if not root:
        return None
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{tag or 'run'}__{spec.name}")
    path = Path(root) / f"{safe}.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"suite": spec.name, "n_samples": spec.n_samples, "max_new_tokens": spec.max_new_tokens,
               "temperature": spec.temperature, "problem_ids": [it["id"] for it in spec.items],
               "generations": [list(g) for g in gens]}
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with gzip.open(tmp, "wt", compresslevel=1, encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp, path)
    return path


def _score_raw_suites_cpu(
    specs: Sequence[BenchmarkSpec],
    raw_by_suite: dict[str, tuple[list[list[str]], list[int]]],
    mc_results: dict[str, dict[str, Any]],
    total_gen_sec: float,
    *,
    assert_no_think: bool = False,
    code_timeout_sec: float = 3.0,
    code_mem_limit_mb: int = 1024,
    tag: str | None = None,
) -> dict[str, Any]:
    """Pure-CPU verification of mega-batched vLLM outputs (runs overlapped with next GPU variant!).

    If RLVR_GENERATIONS_DIR is set, every raw generation is archived first (gzip JSON per suite), so any
    later scoring change can be re-applied without regenerating on the GPU.
    """
    out: dict[str, Any] = dict(mc_results)
    save_math = os.environ.get("RLVR_SAVE_MATH_GENERATIONS", "").strip().lower() in ("1", "true", "yes")
    for spec in specs:
        if spec.kind == "mc":
            continue
        gens, tok_lens = raw_by_suite[spec.name]
        if spec.kind != "math" or save_math:
            save_generations(spec, gens, tag)
        label = f"{tag}|{spec.name}" if tag else spec.name
        t_ver = time.perf_counter()
        if spec.kind == "math":
            res = score_math_generations(spec, gens, assert_no_think=assert_no_think)
        elif spec.kind == "code_exec":
            res = score_code_exec_generations(
                spec, gens, timeout_sec=code_timeout_sec, mem_limit_mb=code_mem_limit_mb,
                assert_no_think=assert_no_think, progress_label=label,
            )
        elif spec.kind == "code_stdio":
            res = score_code_stdio_generations(
                spec, gens, timeout_sec=code_timeout_sec, mem_limit_mb=code_mem_limit_mb,
                assert_no_think=assert_no_think, progress_label=label,
            )
        else:
            raise ValueError(f"Unsupported benchmark kind: {spec.kind}")
        res["verify_sec"] = round(time.perf_counter() - t_ver, 2)
        res["megabatch_gen_sec"] = total_gen_sec
        res["mean_gen_tokens"] = round(float(np.mean(tok_lens)), 2) if tok_lens else 0.0
        out[spec.name] = res
    return out


def _resolve_suite_max_new_tokens(
    override: int | dict[str, int] | None, suite_name: str
) -> int | None:
    if override is None:
        return None
    if isinstance(override, dict):
        val = override.get(suite_name)
        return int(val) if val is not None else None
    return int(override)


_SUITE_DEFAULT_MAX_NEW_TOKENS: dict[str, int] = {
    "aime_24_26": 4096,
    "olympiadbench": 4096,
    "livecodebench": 1024,
    "math500": 768,
    "math500_hard_p32": 768,
    "amc23": 768,
    "gsm8k": 512,
    "humaneval_plus": 512,
    "mbpp_plus": 512,
    "mmlu_nonmath": 1,
    "mmlu_500": 1,
    "arc_challenge": 1,
}

_SUITE_LJF_PRIORITY: dict[str, int] = {
    "olympiadbench": 90,
    "aime_24_26": 80,
    "amc23": 70,
    "math500_hard_p32": 65,
    "math500": 60,
    "livecodebench": 50,
    "gsm8k": 40,
    "mbpp_plus": 30,
    "humaneval_plus": 20,
}

_SUITE_EST_GEN_SEQS: dict[str, int] = {
    "math500": 4000,
    "math500_hard_p32": 8000,
    "gsm8k": 5276,
    "amc23": 2560,
    "aime_24_26": 720,
    "olympiadbench": 5400,
    "humaneval_plus": 10496,
    "mbpp_plus": 3024,
    "livecodebench": 2400,
    "mmlu_nonmath": 0,
    "mmlu_500": 0,
    "arc_challenge": 0,
}

_VLLM_LORA_RANK_BUCKETS: tuple[int, ...] = (8, 16, 32, 64, 128, 256, 320, 512)


def _snap_vllm_lora_rank(rank: int) -> int:
    for b in _VLLM_LORA_RANK_BUCKETS:
        if b >= rank:
            return b
    return rank


def _ljf_suite_sort_key(spec: BenchmarkSpec) -> tuple[int, int, int]:
    return (int(spec.max_new_tokens), _SUITE_LJF_PRIORITY.get(spec.name, 10), int(spec.n_samples))


def recommend_max_model_len(
    suites: Sequence[str],
    max_new_tokens_override: int | dict[str, int] | None = None,
    *,
    model_id: str = "",
) -> int:
    """Choose a tight yet prompt-safe max_model_len across ALL suites (honoring per-suite overrides)."""
    heavy = {"aime_24_26", "olympiadbench"}
    eff_max_new = 0
    for s in suites:
        ov = _resolve_suite_max_new_tokens(max_new_tokens_override, s)
        eff_max_new = max(eff_max_new, ov if ov is not None else _SUITE_DEFAULT_MAX_NEW_TOKENS.get(s, 768))

    if eff_max_new >= 4096 or any(s in heavy for s in suites):
        prof = get_gpu_profile()
        if model_id and prof.is_40gb_or_less and is_14b_plus_model(model_id):
            return max(5632, eff_max_new + 1536)
        return max(6144, eff_max_new + 1536)
    if "livecodebench" in suites:
        return max(3072, eff_max_new + 2048)
    if max_new_tokens_override is not None and eff_max_new > 768:
        return eff_max_new + 1536
    return 2048


def _cap_vllm_gpu_util_to_free_vram(requested: float) -> float:
    """Cap vLLM gpu_memory_utilization to RLVR_VLLM_GPU_UTIL_CAP (co-packing) and actual free VRAM."""
    eff = float(requested)
    env_cap = os.environ.get("RLVR_VLLM_GPU_UTIL_CAP", "").strip()
    if env_cap:
        try:
            eff = min(eff, max(0.20, float(env_cap)))
        except ValueError:
            pass
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
            free_b, total_b = torch.cuda.mem_get_info()
            if total_b > 0:
                max_safe = max(0.25, (free_b / total_b) - 0.04)
                if eff > max_safe:
                    print(
                        f"[vLLM] Parent holds {(1.0 - free_b / total_b) * 100:.1f}% VRAM; "
                        f"capping gpu_memory_utilization {eff:.2f} -> {max_safe:.2f}",
                        flush=True,
                    )
                    return round(max_safe, 3)
    except Exception:
        pass
    return round(eff, 3)


def parse_variant_shard(shard_spec: str | None) -> tuple[int, int] | None:
    """Parse 'K/N' (1-indexed) into (k, n) for data-parallel 2-GPU variant sharding."""
    if not shard_spec:
        return None
    parts = str(shard_spec).strip().split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid --variant-shard {shard_spec!r}; expected 'K/N' (1-indexed)")
    k, n = int(parts[0]), int(parts[1])
    if n < 1 or k < 1 or k > n:
        raise ValueError(f"Invalid --variant-shard {shard_spec!r}; expected 1 <= K <= N")
    return k, n


def slice_variant_shard(items: Sequence[Any], shard_spec: str | None) -> list[Any]:
    """Deterministic contiguous shard split of variants across N GPUs."""
    parsed = parse_variant_shard(shard_spec)
    if parsed is None or parsed[1] <= 1:
        return list(items)
    k, n = parsed
    seq = list(items)
    # Strided split balances heavy base/default/alltok variants evenly across shards!
    return [item for i, item in enumerate(seq) if (i % n) == (k - 1)]


def _spawned_verify_worker_main(req_q, res_q) -> None:
    """Dedicated 40 MB CUDA-free verifier process (zero GIL contention with vLLM, pre-imported numpy + os.fork)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["RLVR_FAST_FORK_SANDBOX"] = "1"
    from .verifiers import _ensure_fork_sandbox_preimports

    _ensure_fork_sandbox_preimports()
    while True:
        msg = req_q.get()
        if msg is None:
            break
        vname, specs, raw, mcr, gs, assert_no_think, tag = msg
        try:
            vb = _score_raw_suites_cpu(
                specs, raw, mcr, gs, assert_no_think=assert_no_think, tag=tag
            )
            res_q.put((vname, gs, vb, None))
        except BaseException as exc:
            import traceback

            res_q.put((vname, gs, None, traceback.format_exc()))


class _NullMergedCtx:
    """No-op context manager for PreMergedDir variants that are already materialized on disk/tmpfs."""

    def __init__(self, path: str):
        self.path = path

    def __enter__(self) -> str:
        return self.path

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        return False


def evaluate_variants_single_vllm_session(
    *,
    base_model: str,
    variants: Sequence[tuple[str, Sequence[AdapterSpec]]],
    suites: Sequence[str],
    revision: str | None = None,
    prompt_mode: str = "base",
    seed: int = 42,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.92,
    max_model_len: int | None = None,
    max_num_seqs: int | None = None,
    max_num_batched_tokens: int | None = None,
    max_lora_rank: int = 32,
    max_loras: int = 8,
    kv_cache_dtype: str = "auto",
    n_samples_override: int | None = None,
    max_new_tokens_override: int | dict[str, int] | None = None,
    on_variant_done=None,
    prefer_merged: bool | None = None,
    release_gpu_when_generated: bool = False,
) -> dict[str, dict[str, Any]]:
    """Evaluate Base + N adapter variants in ONE persistent vLLM session with simultaneous multi-LoRA batching.

    release_gpu_when_generated: set ONLY on the calling script's last GPU use. Once every chunk is generated,
    vLLM is shut down and `signal_gpu_released()` tells the pipeline it may start the next GPU job while this
    process finishes CPU verification.

    Combines 5 systems wins:
      1. Zero-restart native vLLM LoRA hot-swap (1 CUDA-graph compile & shared prefix cache).
      2. Simultaneous multi-LoRA batching (up to `max_loras` adapters in ONE llm.generate() call,
         eliminating straggler drain between adapters & amortizing HBM3 weight reads).
      3. Mega-batched multi-suite generation (zero pipeline drain between benchmarks).
      4. Tight max_model_len + max_num_seqs=1024 + optional FP8 KV-cache on H100.
      5. Background CPU verification overlapped with the next GPU chunk (~0s verify overhead).
    Automatically uses exact MergedModelContext for multimodal/hybrid models (e.g. Qwen3.5 Gated DeltaNet)
    when `prefer_merged` is None or True so every linear projection is evaluated identically.
    """
    import concurrent.futures
    import shutil
    import tempfile

    eff_max_len = max_model_len or recommend_max_model_len(suites, max_new_tokens_override, model_id=base_model)
    has_premerged = any(isinstance(v[1], (PreMergedDir, LazyMergedDir)) for v in variants)
    has_adapters = any((not isinstance(v[1], (PreMergedDir, LazyMergedDir))) and len(v[1]) > 0 for v in variants)
    est_gen_seqs_per_var = sum(_SUITE_EST_GEN_SEQS.get(s.lower().strip(), 1000) for s in suites)

    use_merged = bool(prefer_merged) or has_premerged
    if prefer_merged is None and not use_merged and has_adapters:
        from .model_loader import should_prefer_merged_vllm

        # Empirical runs showed Punica LoRA decode disables lossless BF16 suffix speculative decoding
        # and adds +26% to +130% decode overhead on generative suites (e.g. 928 vs 2150 tok/s on L4!).
        # With in-place reload_weights (~1.2s) + FastSafetensorsMerge (~2-4s in /dev/shm overlapped
        # with GPU), pure-BF16 merged eval is 1.8x-2.3x faster on ALL generative suites (>=500 seqs,
        # including code suites: HumanEval+/MBPP+/LiveCodeBench!), while Multi-LoRA stays faster for
        # MC-only suites (est_gen_seqs_per_var == 0, e.g. Step 21 MMLU/ARC)!
        use_merged = (
            should_prefer_merged_vllm(base_model, revision=revision)
            or est_gen_seqs_per_var >= 500
            or (len(variants) == 1 and max_lora_rank >= 32)
        )

    rec_seqs, rec_batched = recommend_vllm_limits(base_model, eff_max_len, enable_lora=(has_adapters and not use_merged))
    eff_max_seqs = max_num_seqs if max_num_seqs is not None else rec_seqs
    eff_max_batched = max_num_batched_tokens if max_num_batched_tokens is not None else rec_batched
    # Hybrid Mamba/DeltaNet (e.g. Qwen3.5-9B) allocates ~2.25 GiB transient FA3/state scratch during decode;
    # 24GB L4 needs ~3 GiB headroom (0.86) for suffix-spec rejection_sampler fp32 logits + parent CUDA context;
    # 40-48GB uses 0.90; 80GB Transformers use 0.96.
    _is_copacked_util = bool(os.environ.get("RLVR_VLLM_GPU_UTIL_CAP", "").strip())
    _prof_util = get_gpu_profile()
    if is_hybrid_or_vlm_model(base_model):
        target_util = min(float(gpu_memory_utilization), 0.88)
    elif _prof_util.is_80gb_class:
        target_util = max(float(gpu_memory_utilization), 0.96)
    elif _is_copacked_util:
        target_util = float(gpu_memory_utilization)
    elif _prof_util.gpu_total_gb < 30.0:
        target_util = min(float(gpu_memory_utilization), 0.86)
    else:
        target_util = min(max(float(gpu_memory_utilization), 0.90), 0.92)
    eff_gpu_util = _cap_vllm_gpu_util_to_free_vram(target_util)

    tmp_root: Path | None = None
    exported_peft: dict[str, Path] = {}
    eff_max_lora_rank = _snap_vllm_lora_rank(max_lora_rank)

    if has_adapters and not use_merged:
        # Pre-export tiny PEFT dirs so summed multi-adapter ranks snap max_lora_rank to a valid vLLM bucket
        tmp_root = Path(tempfile.mkdtemp(prefix="vllm_peft_"))
        try:
            for item in variants:
                vname, ad_specs = item[0], item[1]
                if ad_specs:
                    peft_dir, eff_rank = export_adapters_as_peft_dir(ad_specs, tmp_root / vname)
                    exported_peft[vname] = peft_dir
                    if eff_rank > eff_max_lora_rank:
                        eff_max_lora_rank = _snap_vllm_lora_rank(eff_rank)
        except ValueError as e:
            print(f"[vLLM Multi-LoRA] PEFT export incompatible ({e}); falling back to merged eval.", flush=True)
            shutil.rmtree(tmp_root, ignore_errors=True)
            tmp_root = None
            exported_peft.clear()
            use_merged = True
        except BaseException:
            shutil.rmtree(tmp_root, ignore_errors=True)
            raise

    if use_merged:
        lora_mode = False
        evaluator = None
    else:
        try:
            evaluator = VLLMEvaluator(
                base_model,
                revision=revision,
                seed=seed,
                tensor_parallel_size=tensor_parallel_size,
                gpu_memory_utilization=eff_gpu_util,
                max_model_len=eff_max_len,
                max_num_seqs=eff_max_seqs,
                max_num_batched_tokens=eff_max_batched,
                enable_lora=has_adapters,
                max_lora_rank=eff_max_lora_rank,
                max_loras=max_loras,
                kv_cache_dtype=kv_cache_dtype,
            )
            lora_mode = True
        except Exception as e:
            print(f"[vLLM LoRA fallback] Native LoRA init failed ({e}); falling back to merged eval.", flush=True)
            lora_mode = False
            evaluator = None
            if tmp_root is not None:
                shutil.rmtree(tmp_root, ignore_errors=True)
                tmp_root = None
                exported_peft.clear()

    results: dict[str, dict[str, Any]] = {}
    assert_no_think = prompt_mode == "instruct"

    if lora_mode and evaluator is not None:
        if tmp_root is None:
            tmp_root = Path(tempfile.mkdtemp(prefix="vllm_peft_"))
        pending_futs: list[Any] = []
        try:
            specs = [
                load_benchmark(
                    s,
                    prompt_mode=prompt_mode,
                    tokenizer=evaluator.tokenizer,
                    n_samples_override=n_samples_override,
                    max_new_tokens_override=_resolve_suite_max_new_tokens(max_new_tokens_override, s),
                )
                for s in suites
            ]
            mc_specs = [sp for sp in specs if sp.kind == "mc"]
            gen_specs = [sp for sp in specs if sp.kind != "mc"]

            # Reuse pre-exported PEFT dirs
            prepared: list[tuple[str, Any, int]] = []
            for item in variants:
                vname = item[0]
                ad_specs = item[1]
                v_seed = item[2] if len(item) >= 3 else seed
                lora_req = None
                if ad_specs:
                    peft_dir = exported_peft.get(vname)
                    if peft_dir is None:
                        peft_dir, _ = export_adapters_as_peft_dir(ad_specs, tmp_root / vname)
                    lora_req = evaluator._make_lora_request(peft_dir, name=vname)
                prepared.append((vname, lora_req, v_seed))

            # Evaluate Base (lora_req is None) cleanly on its own so all_loras never mixes None
            # with LoRARequest (100% immune to vLLM version quirks).
            base_items = [p for p in prepared if p[1] is None]
            lora_items = [p for p in prepared if p[1] is not None]
            ordered_chunks: list[list[tuple[str, Any, int]]] = []
            for bi_item in base_items:
                ordered_chunks.append([bi_item])
            for ch_st in range(0, len(lora_items), max_loras):
                ordered_chunks.append(lora_items[ch_st : ch_st + max_loras])

            multi_lora_supported = True
            cb_lock = threading.Lock()
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as verify_pool:
                for chunk in ordered_chunks:

                    # Fast 1-token MC scoring per variant in chunk
                    mc_by_var: dict[str, dict[str, dict[str, Any]]] = {}
                    for vname, lora_req, _ in chunk:
                        mc_by_var[vname] = {
                            msp.name: evaluator.evaluate_suite(msp, lora_request=lora_req) for msp in mc_specs
                        }

                    # Simultaneous multi-LoRA generation across the whole chunk in ONE vLLM call!
                    by_var_raw: dict[str, dict[str, tuple[list[list[str]], list[int]]]] = {}
                    gen_sec_by_var: dict[str, float] = {}
                    if multi_lora_supported and len(chunk) > 1:
                        try:
                            by_var_raw, ch_sec = evaluator.generate_multi_lora_chunk(gen_specs, chunk)
                            per_v_sec = round(ch_sec / len(chunk), 2)
                            for vname, _, _ in chunk:
                                gen_sec_by_var[vname] = per_v_sec
                        except (TypeError, ValueError, AttributeError, NotImplementedError) as e:
                            print(f"[vLLM] Multi-LoRA list fallback ({e}); running per-variant megabatch.", flush=True)
                            multi_lora_supported = False

                    if not by_var_raw:
                        for vname, lora_req, v_seed in chunk:
                            raw_map, g_sec = evaluator.generate_suites_megabatch(
                                gen_specs, lora_request=lora_req, seed=v_seed
                            )
                            by_var_raw[vname] = raw_map
                            gen_sec_by_var[vname] = g_sec

                    # Submit CPU verification asynchronously while GPU starts the next chunk!
                    for vname, _, _ in chunk:
                        def _verify_and_cb(
                            vn=vname,
                            raw=by_var_raw[vname],
                            mcr=mc_by_var[vname],
                            gs=gen_sec_by_var[vname],
                        ):
                            v_bench = _score_raw_suites_cpu(
                                specs, raw, mcr, gs, assert_no_think=assert_no_think,
                                tag=f"{Path(str(base_model)).name}__{prompt_mode}__{vn}",
                            )
                            for sname, sres in v_bench.items():
                                print(
                                    f"[{vn} | {sname}] avg@k={sres['avg_at_k']:.4f} "
                                    f"Pass@k={sres['pass_at_k']:.4f} (gen={gs}s, ver={sres.get('verify_sec', 0)}s)",
                                    flush=True,
                                )
                            with cb_lock:
                                results[vn] = v_bench
                                if on_variant_done is not None:
                                    on_variant_done(vn, v_bench)
                            return v_bench

                        pending_futs.append(verify_pool.submit(_verify_and_cb))

                if release_gpu_when_generated:
                    evaluator.close()
                    signal_gpu_released()
                for fut in pending_futs:
                    fut.result()
        finally:
            evaluator.close()
            shutil.rmtree(tmp_root, ignore_errors=True)
        return results

    # Pipelined pure-BF16 merged eval: overlaps variant i+1's FastSafetensorsMerge in /dev/shm AND
    # variant i-1's CPU verification with GPU vLLM generation on variant i (zero Punica LoRA tax!).
    from .model_loader import _estimate_model_merge_bytes

    est_merge_b = _estimate_model_merge_bytes(base_model)
    cb_lock = threading.Lock()
    cached_specs: list[BenchmarkSpec] | None = None
    pending_verify: list[Any] = []
    next_merge_fut: Any = None

    class _LazyMergedCtx:
        def __init__(self, builder):
            self._builder = builder
            self._path: str | None = None

        def __enter__(self) -> str:
            self._path = self._builder()
            return self._path

        def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
            if self._path and os.path.exists(self._path):
                shutil.rmtree(self._path, ignore_errors=True)
            self._path = None
            return False

    def _enter_merged(ad_specs_arg: Sequence[AdapterSpec] | PreMergedDir | LazyMergedDir) -> tuple[Any, str]:
        if isinstance(ad_specs_arg, PreMergedDir):
            c = _NullMergedCtx(ad_specs_arg.path)
            return c, c.__enter__()
        if isinstance(ad_specs_arg, LazyMergedDir):
            c = _LazyMergedCtx(ad_specs_arg.builder)
            return c, c.__enter__()
        c = MergedModelContext(base_model, ad_specs_arg, revision=revision)
        rp = c.__enter__()
        return c, rp

    def _can_prefetch_next(next_idx: int, *, cur_freed_on_reload: bool = False) -> bool:
        if next_idx >= len(variants):
            return False
        nxt = variants[next_idx][1]
        if isinstance(nxt, PreMergedDir) or (not isinstance(nxt, LazyMergedDir) and not nxt):
            return False
        shm = Path("/dev/shm")
        if not (shm.exists() and os.access(shm, os.W_OK)):
            return False
        try:
            mult = 1.25 if cur_freed_on_reload else 2.3
            return shutil.disk_usage(shm).free > int(mult * est_merge_b)
        except OSError:
            return False

    # Use a dedicated spawned CUDA-free verifier process for code suites (zero GIL contention with vLLM
    # prompt rendering + 10-15x faster os.fork() sandbox with pre-imported numpy + persistent verdict cache!).
    code_suite_names = {"humaneval_plus", "mbpp_plus", "livecodebench"}
    has_code_suites = any(s.lower().strip() in code_suite_names for s in suites)
    use_spawn_verifier = has_code_suites and os.environ.get("RLVR_DISABLE_SPAWN_VERIFIER", "") != "1"
    spawn_proc = None
    spawn_req_q = None
    spawn_res_q = None
    spawn_submitted = 0
    if use_spawn_verifier:
        import multiprocessing as _mp

        _sctx = _mp.get_context("spawn")
        spawn_req_q = _sctx.Queue()
        spawn_res_q = _sctx.Queue()
        # Non-daemon so the CUDA-free verifier worker can spawn its own fork_ctx.Pool for fast code eval!
        spawn_proc = _sctx.Process(target=_spawned_verify_worker_main, args=(spawn_req_q, spawn_res_q), daemon=False)
        spawn_proc.start()

    def _drain_spawn_results(block: bool = False) -> None:
        nonlocal spawn_submitted
        if spawn_res_q is None:
            return
        while spawn_submitted > 0:
            try:
                vn, gs, vb, err = spawn_res_q.get(block=block, timeout=None if block else 0.0)
            except Exception:
                break
            spawn_submitted -= 1
            if err is not None:
                raise RuntimeError(f"Spawned code verifier failed on {vn}:\n{err}")
            for sname, sres in vb.items():
                print(
                    f"[{vn} | {sname}] avg@k={sres['avg_at_k']:.4f} "
                    f"Pass@k={sres['pass_at_k']:.4f} (gen={gs}s, ver={sres.get('verify_sec', 0)}s)",
                    flush=True,
                )
            with cb_lock:
                results[vn] = vb
                if on_variant_done is not None:
                    on_variant_done(vn, vb)
            if not block:
                continue

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as merge_pool, \
         concurrent.futures.ThreadPoolExecutor(max_workers=2) as verify_pool:
        ev: VLLMEvaluator | None = None
        allow_inplace_reload = os.environ.get("RLVR_VLLM_INPLACE_RELOAD", "1").strip().lower() not in ("0", "false", "no")
        try:
            for vi, item in enumerate(variants):
                vname = item[0]
                ad_specs = item[1]
                v_seed = item[2] if len(item) >= 3 else seed

                if next_merge_fut is not None:
                    ctx, resolved_path = next_merge_fut.result()
                    next_merge_fut = None
                else:
                    ctx, resolved_path = _enter_merged(ad_specs)

                try:
                    reloaded = False
                    if ev is not None and allow_inplace_reload and Path(resolved_path).is_dir():
                        reloaded = ev.reload_merged_weights(resolved_path)
                        if reloaded:
                            ev.seed = v_seed
                        else:
                            allow_inplace_reload = False
                            ev.close()
                            ev = None
                    elif ev is not None:
                        ev.close()
                        ev = None

                    if ev is None:
                        # Boot on canonical `base_model` when vi==0 has adapters & reload is enabled so vLLM's
                        # torch.compile cache hits 100% across jobs instead of missing on random /dev/shm paths!
                        boot_canonical = bool(
                            allow_inplace_reload
                            and (isinstance(ad_specs, LazyMergedDir) or (not isinstance(ad_specs, PreMergedDir) and bool(ad_specs)))
                            and Path(resolved_path).is_dir()
                        )
                        if boot_canonical:
                            ev = VLLMEvaluator(
                                base_model,
                                revision=revision,
                                seed=v_seed,
                                tensor_parallel_size=tensor_parallel_size,
                                gpu_memory_utilization=eff_gpu_util,
                                max_model_len=eff_max_len,
                                max_num_seqs=eff_max_seqs,
                                max_num_batched_tokens=eff_max_batched,
                                kv_cache_dtype=kv_cache_dtype,
                            )
                            reloaded = ev.reload_merged_weights(resolved_path)
                            if not reloaded:
                                allow_inplace_reload = False
                                ev.close()
                                ev = None
                        if ev is None:
                            ev = VLLMEvaluator(
                                resolved_path,
                                revision=None if (isinstance(ad_specs, (PreMergedDir, LazyMergedDir)) or ad_specs) else revision,
                                seed=v_seed,
                                tensor_parallel_size=tensor_parallel_size,
                                gpu_memory_utilization=eff_gpu_util,
                                max_model_len=eff_max_len,
                                max_num_seqs=eff_max_seqs,
                                max_num_batched_tokens=eff_max_batched,
                                kv_cache_dtype=kv_cache_dtype,
                            )

                    # Once reload_merged_weights copied shards into GPU VRAM, immediately release /dev/shm!
                    if reloaded and ctx is not None:
                        ctx.__exit__(None, None, None)
                        ctx = None

                    # Pre-merge variant vi+1 in background while GPU evaluates variant vi
                    if _can_prefetch_next(vi + 1, cur_freed_on_reload=(ctx is None)):
                        next_merge_fut = merge_pool.submit(_enter_merged, variants[vi + 1][1])

                    if cached_specs is None:
                        cached_specs = [
                            load_benchmark(
                                s,
                                prompt_mode=prompt_mode,
                                tokenizer=ev.tokenizer,
                                n_samples_override=n_samples_override,
                                max_new_tokens_override=_resolve_suite_max_new_tokens(max_new_tokens_override, s),
                            )
                            for s in suites
                        ]
                    specs = cached_specs
                    mc_res = {sp.name: ev.evaluate_suite(sp) for sp in specs if sp.kind == "mc"}
                    raw_by_suite, gen_sec = ev.generate_suites_megabatch(
                        [sp for sp in specs if sp.kind != "mc"], seed=v_seed
                    )
                finally:
                    if ctx is not None:
                        ctx.__exit__(None, None, None)

                # Close engine & release GPU as soon as the last variant finishes generating!
                if vi == len(variants) - 1:
                    if ev is not None:
                        ev.close()
                        ev = None
                    if release_gpu_when_generated:
                        signal_gpu_released()

                tag_v = f"{Path(str(base_model)).name}__{prompt_mode}__{vname}"
                if use_spawn_verifier and spawn_req_q is not None:
                    spawn_req_q.put((vname, specs, raw_by_suite, mc_res, gen_sec, assert_no_think, tag_v))
                    spawn_submitted += 1
                    _drain_spawn_results(block=False)
                else:
                    def _score_one(vn=vname, sp_list=specs, raw=raw_by_suite, mcr=mc_res, gs=gen_sec, tg=tag_v):
                        vb = _score_raw_suites_cpu(
                            sp_list, raw, mcr, gs, assert_no_think=assert_no_think, tag=tg,
                        )
                        for sname, sres in vb.items():
                            print(
                                f"[{vn} | {sname}] avg@k={sres['avg_at_k']:.4f} "
                                f"Pass@k={sres['pass_at_k']:.4f} (gen={gs}s, ver={sres.get('verify_sec', 0)}s)",
                                flush=True,
                            )
                        with cb_lock:
                            results[vn] = vb
                            if on_variant_done is not None:
                                on_variant_done(vn, vb)
                        return vb

                    pending_verify.append(verify_pool.submit(_score_one))

            for fut in pending_verify:
                fut.result()
            if use_spawn_verifier:
                _drain_spawn_results(block=True)
        finally:
            if spawn_req_q is not None:
                try:
                    spawn_req_q.put(None)
                except Exception:
                    pass
            if spawn_proc is not None:
                spawn_proc.join(timeout=10.0)
                if spawn_proc.is_alive():
                    spawn_proc.terminate()
            if ev is not None:
                ev.close()
                ev = None
            if next_merge_fut is not None:
                try:
                    c_left, _ = next_merge_fut.result()
                    c_left.__exit__(None, None, None)
                except Exception:
                    pass
    return results


def _query_gpu_free_frac_no_cuda_init() -> float | None:
    """Query free/total GPU memory via nvidia-smi without initializing a ~400 MB CUDA context."""
    import subprocess

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5.0,
        ).strip()
        if not out:
            return None
        free_mb, total_mb = [float(x.strip()) for x in out.splitlines()[0].split(",")[:2]]
        return (free_mb / total_mb) if total_mb > 0 else None
    except Exception:
        return None


def signal_gpu_released(*, min_free_frac: float = 0.90, wait_sec: float = 15.0) -> bool:
    """Tell the pipeline this process no longer needs the GPU (writes $RLVR_GPU_RELEASE_FILE).

    Only signals once the device is actually free (>= min_free_frac of memory, which also covers the vLLM
    engine subprocess shutting down); otherwise it does nothing and the pipeline simply waits for exit.
    """
    path = os.environ.get("RLVR_GPU_RELEASE_FILE")
    if not path:
        return False
    import gc

    import torch

    gc.collect()
    cuda_inited = torch.cuda.is_available() and torch.cuda.is_initialized()
    if cuda_inited:
        torch.cuda.empty_cache()
    t0 = time.time()
    while True:
        if cuda_inited:
            free, total = torch.cuda.mem_get_info()
            frac = free / total if total > 0 else 1.0
        else:
            frac = _query_gpu_free_frac_no_cuda_init()
            if frac is None:
                break
        if frac >= min_free_frac:
            break
        if time.time() - t0 > wait_sec:
            print(f"[gpu-release] not signalling: only {frac:.0%} of GPU memory free", flush=True)
            return False
        time.sleep(2.0)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    print("[gpu-release] GPU released; CPU verification continues", flush=True)
    return True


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
    max_new_tokens_override: int | dict[str, int] | None = None,
    resume: bool = True,
    ledger_path: str | None = "results/compute_ledger.jsonl",
    hourly_rate_usd: float = 2.50,
    release_gpu_when_generated: bool = False,
) -> dict[str, Any]:
    """End-to-end evaluation entry point with LJF megabatching, tight KV-cache sizing, and crash-safe resume."""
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

    eff_max_len = max_model_len or recommend_max_model_len(pending, max_new_tokens_override, model_id=model)
    eff_max_seqs, eff_max_batched = recommend_vllm_limits(model, eff_max_len, enable_lora=False)
    # Hybrid Mamba/DeltaNet (e.g. Qwen3.5-9B) allocates ~2.25 GiB transient FA3/state scratch during decode;
    # keep 0.88 headroom on hybrid models while using 0.96 on standard Transformers on 80GB GPUs.
    target_util = (
        min(float(gpu_memory_utilization), 0.88)
        if is_hybrid_or_vlm_model(model)
        else (max(float(gpu_memory_utilization), 0.96) if get_gpu_profile().is_80gb_class else float(gpu_memory_utilization))
    )
    eff_gpu_util = _cap_vllm_gpu_util_to_free_vram(target_util)
    assert_no_think = prompt_mode == "instruct"
    ctx = MergedModelContext(model, adapters)
    with ctx as resolved_path:
        if ctx.merge_sec > 0:
            tracker.record_stage("merge", ctx.merge_sec)
        report["meta"]["merge_sec"] = ctx.merge_sec
        with tracker.stage("eval"):
            evaluator = VLLMEvaluator(
                resolved_path,
                seed=seed,
                tensor_parallel_size=tensor_parallel_size,
                gpu_memory_utilization=eff_gpu_util,
                max_model_len=eff_max_len,
                max_num_seqs=eff_max_seqs,
                max_num_batched_tokens=eff_max_batched,
            )
            try:
                specs = [
                    load_benchmark(
                        s,
                        prompt_mode=prompt_mode,
                        tokenizer=evaluator.tokenizer,
                        n_samples_override=n_samples_override,
                        max_new_tokens_override=_resolve_suite_max_new_tokens(max_new_tokens_override, s),
                    )
                    for s in pending
                ]
                mc_res = {sp.name: evaluator.evaluate_suite(sp) for sp in specs if sp.kind == "mc"}
                raw_by_suite, gen_sec = evaluator.generate_suites_megabatch(
                    [sp for sp in specs if sp.kind != "mc"], seed=seed
                )
            finally:
                evaluator.close()
    # Exit CUDA-synchronized eval stage BEFORE releasing GPU to the next pipeline job!
    if release_gpu_when_generated:
        signal_gpu_released()
    scored = _score_raw_suites_cpu(
        specs, raw_by_suite, mc_res, gen_sec, assert_no_think=assert_no_think,
        tag=f"{Path(str(model)).name}__{prompt_mode}__{out_file.stem}",
    )
    for suite_name, sp in zip(pending, specs):
        res = scored[sp.name]
        report["benchmarks"][suite_name] = res
        print(
            f"[{suite_name}] n={res['n_problems']} k={res['n_samples']} | "
            f"avg@k={res['avg_at_k']:.4f} Pass@k={res['pass_at_k']:.4f} | "
            f"gen={gen_sec}s",
            flush=True,
        )
    report["compute"] = tracker.summary()
    report["meta"]["total_wall_sec"] = report["compute"]["total_wall_sec"]
    atomic_write_json(out_file, report)

    if ledger_path:
        tracker.append_ledger(ledger_path)
    return report
