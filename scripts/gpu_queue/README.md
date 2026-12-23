# GPU queue

The job lists and helper scripts used on Colab, saved 2026-12-22 when GPU work was paused.

- `jobs_a100/`: the full queue in name order. `jobs_l4/`: the part that fits a 24 GB L4. Jobs skip outputs that already exist.
- `chain_any.sh SCRATCH REPO`: ask for a GPU, set it up, start the queue, copy results back. `SCRATCH` must hold these files, with the job folders named `jobs2` (A100) and `jobsL4`.
- `jobs_v3/`: the base model, RAST and the first version's adapters on held-out problems, then a comparison: is there room to beat DPO and SFT at all? Needs a 40 GB card. Then stop.
- `vast_offers.py`: lists Vast.ai offers by whole cost, with download price and power limit. Run it before renting.
- `jobs_vast/`: the same first step for a rented 80 GB card on Vast.ai, after a check of the card. Start and follow it with `vast.sh SCRATCH REPO HOST PORT start` and `... watch SEEN`. All RAST temperatures share one engine and queue, the models download while the software installs, and a missing fast sampler is an error instead of half speed. Needs 120 GB of disk; no token is sent to the machine. The comparison runs on the laptop afterwards (`jobs_v3/62_first_step.sh`). It never stops the machine: destroy it by hand on the website.
- `jobs_v3_tune/`: tuning of the repaired compiler on held-out problems, 13 builds per method with the first version's (see `COMPILER_AUDIT.md`). Run only if RAST shows room. Stops before any test set.
- `chain_al.sh SCRATCH REPO`: the same for only the two deciding tests: asks for an A100 and an L4 in turn. It reads `jobs_tests_a100/` (as `SCRATCH/jobsT`) or `jobs_tests_l4/` (as `SCRATCH/jobsTL4`, the same jobs without RAST).
- `budget.py`: the GPU-hour estimate in `plan.md`. Its speeds are partly measured and partly assumed.
- Results are copied by the laptop. If it sleeps, copying stops and Colab may end the session.
