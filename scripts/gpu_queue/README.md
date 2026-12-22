# GPU queue

The job lists and helper scripts used on Colab, saved 2026-12-22 when GPU work was paused.

- `jobs_a100/`: the full queue in name order. `jobs_l4/`: the part that fits a 24 GB L4. Jobs skip outputs that already exist.
- `chain_any.sh SCRATCH REPO`: ask for a GPU, set it up, start the queue, copy results back. `SCRATCH` must hold these files, with the job folders named `jobs2` (A100) and `jobsL4`.
- `budget.py`: the GPU-hour estimate in `plan.md`. Its speeds are partly measured and partly assumed.
- Results are copied by the laptop. If it sleeps, copying stops and Colab may end the session.
