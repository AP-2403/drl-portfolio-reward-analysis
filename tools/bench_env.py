#!/usr/bin/env python
"""
Measure environment throughput on the REAL panel, and extrapolate the full run.

The replication is 50 agents x 7.5M steps = 375M environment steps. The initial plan
assumed env implementation quality, not gradients, would set the wall-clock. That
assumption is only worth anything if the throughput is measured (it turned out wrong:
the env is ~7% of training time). This does that, and
extrapolates from the measurement rather than from the guess.

Reported separately, because they are different numbers:
  * raw env steps/s, one core            -- what src/env.py achieves
  * raw env steps/s, N processes         -- whether it scales or goes memory-bound
  * the extrapolated full-run wall-clock -- env stepping ONLY

The last is a LOWER BOUND on training time. It excludes SB3's policy forward pass,
advantage computation and optimiser steps. Treat it as the floor the env sets, and
re-measure end-to-end once src/agent.py exists.

Usage:  .venv/bin/python tools/bench_env.py
"""

import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data import load_panel                      # noqa: E402
from env import MarketData, PortfolioEnv         # noqa: E402

TOTAL_STEPS_FULL_RUN = 50 * 7_500_000            # 50 agents x 7.5M
TRAIN_YEARS, DAYS_PER_YEAR = 5, 252


def _episode_window(md: MarketData) -> tuple[int, int]:
    """A realistic 5-year training window, as in the paper's protocol."""
    start = md.first_valid_t
    end = min(start + TRAIN_YEARS * DAYS_PER_YEAR, md.n_days - 1)
    return start, end


def bench_single(md: MarketData, n_steps: int = 300_000, seed: int = 0) -> float:
    start, end = _episode_window(md)
    env = PortfolioEnv(md, start=start, end=end)
    rng = np.random.default_rng(seed)
    actions = rng.normal(size=(4096, md.n_assets + 1))

    env.reset()
    for i in range(2000):                        # warm up
        if env.step(actions[i & 4095])[3]:
            env.reset()

    env.reset()
    done_count = 0
    t0 = time.perf_counter()
    for i in range(n_steps):
        if env.step(actions[i & 4095])[3]:
            env.reset()
            done_count += 1
    elapsed = time.perf_counter() - t0
    rate = n_steps / elapsed
    print(f"  single core : {rate:>10,.0f} steps/s   "
          f"({n_steps:,} steps in {elapsed:.2f}s, {done_count} episode resets)")
    return rate


def _worker(args):
    seed, n_steps, payload = args
    md = MarketData(prices=payload["prices"], log_returns=payload["log_returns"],
                    features=payload["features"], dates=payload["dates"])
    start, end = _episode_window(md)
    env = PortfolioEnv(md, start=start, end=end)
    rng = np.random.default_rng(seed)
    actions = rng.normal(size=(4096, md.n_assets + 1))
    env.reset()
    for i in range(500):
        if env.step(actions[i & 4095])[3]:
            env.reset()
    env.reset()
    t0 = time.perf_counter()
    for i in range(n_steps):
        if env.step(actions[i & 4095])[3]:
            env.reset()
    return n_steps / (time.perf_counter() - t0)


def bench_parallel(panel: dict, n_procs: int, n_steps: int = 120_000) -> float:
    payload = {k: panel[k] for k in ("prices", "log_returns", "features", "dates")}
    with mp.get_context("spawn").Pool(n_procs) as pool:
        rates = pool.map(_worker, [(s, n_steps, payload) for s in range(n_procs)])
    total = float(sum(rates))
    print(f"  {n_procs:>2} processes: {total:>10,.0f} steps/s aggregate   "
          f"({total/n_procs:,.0f}/proc, {100*total/n_procs/rates[0]:.0f}% of proc-0 solo)")
    return total


def _fmt(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds/60:.1f} min"
    return f"{seconds/3600:.2f} h"


def main() -> int:
    panel = load_panel(quiet=True)
    md = MarketData.from_panel(panel)
    cores = os.cpu_count() or 1
    print(f"panel: {md.n_days} days x {md.n_assets} assets, lookback {md.lookback}, "
          f"{cores} logical cores")
    print(f"ret_windows is a view: {md.ret_windows.base is not None}  "
          f"(would be {md.ret_windows.nbytes/1e6:.0f} MB if copied)\n")

    print("Throughput (raw environment stepping, no policy):")
    single = bench_single(md)

    n_procs = max(1, min(6, cores - 2))
    par = bench_parallel(panel, n_procs)

    print(f"\nExtrapolated full run — {TOTAL_STEPS_FULL_RUN:,} env steps "
          f"(50 agents x 7.5M):")
    print(f"  at single-core rate      : {_fmt(TOTAL_STEPS_FULL_RUN/single)}")
    print(f"  at {n_procs}-process aggregate : {_fmt(TOTAL_STEPS_FULL_RUN/par)}")
    print(f"\n  Initial estimate was 'under 2 h across 6 cores' for a precomputed-numpy")
    print(f"  env (~20k steps/s/core) vs ~35 h for pandas-in-the-loop (~500 steps/s/core).")
    print(f"  Measured here: {single:,.0f} steps/s/core.")
    print("\n  NOTE: env stepping ONLY. This is a LOWER BOUND on training wall-clock --")
    print("  it excludes the policy forward pass, GAE and optimiser steps that SB3 adds.")
    print("  Re-measure end-to-end once src/agent.py exists.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
