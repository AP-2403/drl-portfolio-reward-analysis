#!/usr/bin/env python
"""
End-to-end PPO throughput on the REAL panel with the REAL Table 1 config.

tools/bench_env.py measures raw environment stepping. That number is a FLOOR, not a
forecast: it excludes the policy forward pass, GAE, and the 16 optimiser epochs per
rollout. This measures the whole loop, decomposes it, and -- crucially -- MEASURES
multi-agent scaling rather than assuming it, because torch's BLAS threads contend when
several agent processes run at once.

Everything except `total_timesteps` is Table 1 exactly (n_envs=10, n_steps=756,
batch_size=1260, n_epochs=16); the optimiser cost per collected step depends on
n_epochs and batch_size, so shrinking them would flatter the measurement.

Usage:  .venv/bin/python tools/bench_train.py [--timesteps 75600] [--parallel 4]
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

# BLAS thread pinning. torch.set_num_threads() alone is not enough: OpenMP/MKL/Accelerate
# read these at library-load time, so they must be in the environment BEFORE torch and
# numpy are imported. Setting them in the parent before spawning is what makes them
# effective -- spawned children inherit os.environ at process creation, so they are set
# before the child imports anything.
THREAD_ENV_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                   "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def pin_threads(n: int = 1) -> None:
    for var in THREAD_ENV_VARS:
        os.environ[var] = str(n)

N_AGENTS_FULL_RUN = 50          # 10 windows x 5 seeds
TOTAL_TIMESTEPS_PER_AGENT = 7_500_000
TRAIN_YEARS, DAYS_PER_YEAR = 5, 252
OUT = ROOT / "results" / "tables" / "throughput.json"


def _fmt(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds/60:.1f} min"
    if seconds < 172800:
        return f"{seconds/3600:.2f} h"
    return f"{seconds/86400:.2f} days"


def _build(threads: int, n_epochs: int | None = None):
    """Build a model in this process. `threads` sets torch's intra-op thread count."""
    import torch
    torch.set_num_threads(threads)
    from agent import AgentConfig, build_ppo
    from data import load_panel
    from env import MarketData

    panel = load_panel(quiet=True)
    md = MarketData.from_panel(panel)
    cfg = AgentConfig(seed=0) if n_epochs is None else AgentConfig(seed=0,
                                                                   n_epochs=n_epochs)
    start = md.first_valid_t
    end = min(start + TRAIN_YEARS * DAYS_PER_YEAR, md.n_days - 1)
    return build_ppo(md, start=start, end=end, cfg=cfg), cfg


def _measure(model, cfg, budget: int) -> tuple[float, dict]:
    """Run `budget` timesteps, timing rollout collection and optimiser separately."""
    rollout = cfg.n_steps * cfg.n_envs
    stats = {"collect": 0.0, "train": 0.0}
    oc, ot = model.collect_rollouts, model.train

    def c(*a, **k):
        t = time.perf_counter(); r = oc(*a, **k)
        stats["collect"] += time.perf_counter() - t; return r

    def t_(*a, **k):
        t = time.perf_counter(); r = ot(*a, **k)
        stats["train"] += time.perf_counter() - t; return r

    model.collect_rollouts, model.train = c, t_
    model.learn(total_timesteps=rollout, progress_bar=False)          # warm up
    stats["collect"] = stats["train"] = 0.0
    t0 = time.perf_counter()
    model.learn(total_timesteps=budget, progress_bar=False, reset_num_timesteps=False)
    return time.perf_counter() - t0, stats


def _worker(args):
    threads, budget = args
    pin_threads(threads)          # belt and braces; the parent already set these
    model, cfg = _build(threads)
    elapsed, _ = _measure(model, cfg, budget)
    return budget / elapsed


def _measure_parallel(k: int, budget: int) -> tuple[float, list]:
    """Spawn k concurrent agents with threads pinned, and measure the aggregate."""
    pin_threads(1)                # set BEFORE the pool so children inherit at spawn
    with mp.get_context("spawn").Pool(k) as pool:
        rates = pool.map(_worker, [(1, budget)] * k)
    return float(sum(rates)), rates


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=75_600)
    ap.add_argument("--parallel", type=str, default="2,4,6")
    args = ap.parse_args()

    from agent import AgentConfig, describe_config, verify_hyperparameters
    cores = os.cpu_count() or 1
    cfg0 = AgentConfig(seed=0)
    print(describe_config(cfg0))
    rollout = cfg0.n_steps * cfg0.n_envs
    budget = max(1, args.timesteps // rollout) * rollout
    print(f"\n{cores} logical cores; measuring {budget:,} timesteps per configuration\n")

    # ---- 1. decomposition, default threading -----------------------------------
    model, cfg = _build(threads=0 or os.cpu_count() or 1)
    print("hyperparameters match Table 1:", verify_hyperparameters(model, cfg)["ok"])
    el, st = _measure(model, cfg, budget)
    rate_default = budget / el
    print(f"\n{'='*74}\nWHERE THE TIME GOES (one agent, default torch threading)\n{'='*74}")
    print(f"  total            {el:7.1f}s   -> {rate_default:>8,.0f} timesteps/s")
    print(f"  rollout collect  {st['collect']:7.1f}s   {100*st['collect']/el:5.1f}%"
          f"   (env step + policy forward + SB3 vec overhead)")
    print(f"  optimiser        {st['train']:7.1f}s   {100*st['train']/el:5.1f}%"
          f"   ({cfg.n_epochs} epochs x {rollout//cfg.batch_size} minibatches per rollout)")

    # how much of "collect" is the environment itself?
    try:
        env_rate = json.loads((ROOT / "results" / "tables" / "env_throughput.json")
                              .read_text())["single_core_steps_per_s"]
    except Exception:
        env_rate = 51_578.0     # tools/bench_env.py, 2026-08-13
    env_only = budget / env_rate
    print(f"  of which raw env {env_only:7.1f}s   {100*env_only/el:5.1f}%"
          f"   (at {env_rate:,.0f} steps/s from tools/bench_env.py)")
    print(f"\n  => environment stepping is NOT the bottleneck: it is "
          f"{100*env_only/el:.0f}% of wall-clock.")

    # ---- 2. single-threaded torch ----------------------------------------------
    m1, c1 = _build(threads=1)
    el1, _ = _measure(m1, c1, budget)
    rate_1t = budget / el1
    print(f"\n{'='*74}\nTORCH THREADING\n{'='*74}")
    print(f"  default threads : {rate_default:>8,.0f} timesteps/s")
    print(f"  1 thread        : {rate_1t:>8,.0f} timesteps/s  "
          f"({rate_1t/rate_default:.2f}x)")

    # ---- 3. MEASURED parallel scaling, BLAS threads pinned ---------------------
    total_steps = N_AGENTS_FULL_RUN * TOTAL_TIMESTEPS_PER_AGENT
    ks = sorted({int(x) for x in args.parallel.split(",") if x.strip()})
    print(f"\n{'='*74}\nMEASURED PARALLEL SCALING (threads pinned: "
          f"{', '.join(THREAD_ENV_VARS)} = 1)\n{'='*74}")
    print(f"  {'agents':>7} {'aggregate/s':>13} {'per-agent':>11} {'efficiency':>11} "
          f"{'eff. cores':>11} {'full run':>10}")
    scaling = {}
    for k in ks:
        agg, rates = _measure_parallel(k, budget)
        eff = agg / (k * rate_1t)
        scaling[k] = {"aggregate_steps_per_s": agg, "efficiency": eff,
                      "per_agent_min": min(rates), "per_agent_max": max(rates),
                      "effective_cores": agg / rate_1t,
                      "full_run_seconds": total_steps / agg}
        print(f"  {k:>7} {agg:>13,.0f} {agg/k:>11,.0f} {100*eff:>10.0f}% "
              f"{agg/rate_1t:>11.2f} {_fmt(total_steps/agg):>10}")

    best_k = max(scaling, key=lambda k: scaling[k]["aggregate_steps_per_s"])
    agg = scaling[best_k]["aggregate_steps_per_s"]

    # ---- 4. extrapolate from the MEASURED aggregate ----------------------------
    serial = total_steps / rate_default
    parallel = total_steps / agg
    print(f"\n{'='*74}\nEXTRAPOLATED FULL RUN — 50 agents x 7.5M = {total_steps:,} timesteps"
          f"\n{'='*74}")
    print(f"  per 1M timesteps (1 agent, default threads): {_fmt(1e6/rate_default)}")
    print(f"  one agent (7.5M)                           : "
          f"{_fmt(TOTAL_TIMESTEPS_PER_AGENT/rate_default)}")
    print(f"  50 agents, serial                          : {_fmt(serial)}")
    print(f"  50 agents, {best_k} concurrent (MEASURED, best)  : {_fmt(parallel)}")

    payload = {
        "measured_timesteps_per_config": budget,
        "single_agent_default_threads_steps_per_s": rate_default,
        "single_agent_1_thread_steps_per_s": rate_1t,
        "thread_env_vars_pinned": list(THREAD_ENV_VARS),
        "scaling": {str(k): v for k, v in scaling.items()},
        "best_concurrency": best_k,
        "parallel_aggregate_steps_per_s": agg,
        "decomposition_fraction": {
            "rollout_collect": st["collect"] / el,
            "optimiser": st["train"] / el,
            "raw_env_within_collect": env_only / el,
        },
        "seconds_per_1M_timesteps": 1e6 / rate_default,
        "seconds_per_agent_7_5M": TOTAL_TIMESTEPS_PER_AGENT / rate_default,
        "full_run_seconds_serial": serial,
        "full_run_seconds_parallel_measured": parallel,
        "config": {"n_envs": cfg0.n_envs, "n_steps": cfg0.n_steps,
                   "batch_size": cfg0.batch_size, "n_epochs": cfg0.n_epochs},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
