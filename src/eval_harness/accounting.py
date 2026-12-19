"""Standardized CUDA-synchronized wall-clock, VRAM, and GPU-hour accounting (Step 2)."""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

CANONICAL_OFFLINE_STAGES = ("prefix_gen", "logit_cache", "adapter_fit")
CANONICAL_ALL_STAGES = (
    "prefix_gen",
    "logit_cache",
    "adapter_fit",
    "online_train",
    "relex_cpu",
    "merge",
    "eval",
)


def _cuda_sync_if_available() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def detect_hardware_info() -> dict[str, Any]:
    """Detect GPU model, device count, and peak allocated VRAM (safe on CPU-only hosts)."""
    info: dict[str, Any] = {
        "gpu_name": "cpu",
        "n_gpus": 0,
        "peak_vram_gb": 0.0,
    }
    try:
        import torch

        if torch.cuda.is_available():
            n_gpus = torch.cuda.device_count()
            peak_bytes = max(
                (torch.cuda.max_memory_allocated(i) for i in range(n_gpus)),
                default=0,
            )
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["n_gpus"] = int(n_gpus)
            info["peak_vram_gb"] = round(peak_bytes / (1024**3), 3)
    except Exception:
        pass
    return info


class ComputeTracker:
    """Tracks CUDA-synchronized per-stage wall-clock seconds, GPU-hours, and peak VRAM.

    Usage:
        tracker = ComputeTracker(run_id="qwen3_8b_fork_s42", scale="8B", method="offline_fork")
        with tracker.stage("prefix_gen"):
            ...
        with tracker.stage("logit_cache"):
            ...
        with tracker.stage("adapter_fit"):
            ...
        report["compute"] = tracker.summary()
        tracker.append_ledger("results/compute_ledger.jsonl")
    """

    def __init__(
        self,
        *,
        run_id: str,
        scale: str = "",
        method: str = "",
        n_gpus: int | None = None,
        hourly_rate_usd: float = 2.50,
    ):
        self.run_id = run_id
        self.scale = scale
        self.method = method
        self.hourly_rate_usd = float(hourly_rate_usd)
        self._explicit_n_gpus = n_gpus
        self._started_at = time.perf_counter()
        self._started_utc = datetime.now(timezone.utc).isoformat()
        self._prior_wall_sec: float = 0.0
        self._stage_sec: dict[str, float] = {}
        self._stage_calls: dict[str, int] = {}
        self._reset_cuda_peak_memory()

    @property
    def stage_seconds(self) -> dict[str, float]:
        return dict(self._stage_sec)

    @staticmethod
    def _reset_cuda_peak_memory() -> None:
        try:
            import torch

            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    torch.cuda.reset_peak_memory_stats(i)
        except Exception:
            pass

    def load_prior_compute(self, prior_compute: dict[str, Any] | None) -> None:
        """Seed tracker with prior stages/wall-clock when resuming an interrupted run."""
        if not prior_compute:
            return
        self._prior_wall_sec += float(prior_compute.get("total_wall_sec", 0.0))
        for k, v in (prior_compute.get("stages_sec") or {}).items():
            self._stage_sec[k] = self._stage_sec.get(k, 0.0) + float(v)
        for k, c in (prior_compute.get("stage_calls") or {}).items():
            self._stage_calls[k] = self._stage_calls.get(k, 0) + int(c)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Time a named stage with CUDA synchronization at both entry and exit."""
        _cuda_sync_if_available()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            _cuda_sync_if_available()
            dt = time.perf_counter() - t0
            self._stage_sec[name] = self._stage_sec.get(name, 0.0) + dt
            self._stage_calls[name] = self._stage_calls.get(name, 0) + 1

    def record_stage(self, name: str, seconds: float) -> None:
        """Manually add a measured stage duration (e.g. from an external context manager)."""
        if seconds < 0:
            raise ValueError(f"Stage duration must be non-negative, got {seconds}")
        self._stage_sec[name] = self._stage_sec.get(name, 0.0) + float(seconds)
        self._stage_calls[name] = self._stage_calls.get(name, 0) + 1

    def summary(self) -> dict[str, Any]:
        """Return the canonical compute dictionary for embedding in result JSONs."""
        hw = detect_hardware_info()
        n_gpus = self._explicit_n_gpus if self._explicit_n_gpus is not None else hw["n_gpus"]
        total_wall_sec = round(self._prior_wall_sec + (time.perf_counter() - self._started_at), 2)

        stages_rounded = {k: round(v, 2) for k, v in sorted(self._stage_sec.items())}
        prefix_gen_sec = round(self._stage_sec.get("prefix_gen", 0.0), 2)
        logit_cache_sec = round(self._stage_sec.get("logit_cache", 0.0), 2)
        adapter_fit_sec = round(self._stage_sec.get("adapter_fit", 0.0), 2)
        offline_e2e_sec = round(prefix_gen_sec + logit_cache_sec + adapter_fit_sec, 2)
        online_train_sec = round(self._stage_sec.get("online_train", 0.0), 2)
        relex_cpu_sec = round(self._stage_sec.get("relex_cpu", 0.0), 2)
        merge_sec = round(self._stage_sec.get("merge", 0.0), 2)
        eval_sec = round(self._stage_sec.get("eval", 0.0), 2)

        gpu_hours = round((total_wall_sec / 3600.0) * n_gpus, 5)
        est_cost = round(gpu_hours * self.hourly_rate_usd, 4)

        return {
            "run_id": self.run_id,
            "scale": self.scale,
            "method": self.method,
            "started_utc": self._started_utc,
            "gpu_name": hw["gpu_name"],
            "n_gpus": int(n_gpus),
            "peak_vram_gb": hw["peak_vram_gb"],
            "prefix_gen_sec": prefix_gen_sec,
            "logit_cache_sec": logit_cache_sec,
            "adapter_fit_sec": adapter_fit_sec,
            "offline_e2e_sec": offline_e2e_sec,
            "online_train_sec": online_train_sec,
            "relex_cpu_sec": relex_cpu_sec,
            "merge_sec": merge_sec,
            "eval_sec": eval_sec,
            "total_wall_sec": total_wall_sec,
            "gpu_hours": gpu_hours,
            "hourly_rate_usd": self.hourly_rate_usd,
            "estimated_cost_usd": est_cost,
            "stages_sec": stages_rounded,
            "stage_calls": dict(sorted(self._stage_calls.items())),
        }

    def append_ledger(self, ledger_path: str | Path = "results/compute_ledger.jsonl") -> None:
        """Append one JSONL record to the unified compute ledger."""
        path = Path(ledger_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = self.summary()
        line = json.dumps(entry, sort_keys=True) + "\n"
        data = line.encode("utf-8")
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            view = memoryview(data)
            written = 0
            while written < len(data):
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError("Short write to compute ledger")
                written += n
        finally:
            os.close(fd)


def load_compute_ledger(ledger_path: str | Path = "results/compute_ledger.jsonl") -> list[dict[str, Any]]:
    """Read all entries from the JSONL compute ledger."""
    path = Path(ledger_path)
    if not path.exists():
        return []
    entries: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries
