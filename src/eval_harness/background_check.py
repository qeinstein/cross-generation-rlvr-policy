"""Run a CPU check beside the GPU work. Nothing may be saved before wait() has returned."""

from __future__ import annotations

import multiprocessing as mp
import os
import sys


def _run(fn, args) -> None:
    os.nice(5)  # the engine's own CPU work goes first
    fn(*args)


class BackgroundCheck:
    """fn(*args) in a fresh process; it fails by calling sys.exit(message) or raising."""

    def __init__(self, fn, *args):
        self.process = mp.get_context("spawn").Process(target=_run, args=(fn, args), daemon=True)
        self.process.start()

    def wait(self) -> None:
        self.process.join()
        if self.process.exitcode != 0:
            sys.exit(f"the check beside the engine failed (exit code {self.process.exitcode}); nothing was saved")
