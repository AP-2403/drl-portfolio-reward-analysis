#!/usr/bin/env python
"""
Reward warm-up pilot — warm-up sensitivity curve plus the variance-floor alternative.

Window 8 only (test year 2020), 5 seeds per arm, reference hyperparameters otherwise
untouched. Reports POLICY-HEALTH criteria, fixed before the run:

    cash weight       -> same order as the untrained control's 0.083
    at-bound %        -> ~0
    |raw action| max  -> below the +/-10 bound

KILL CONDITION (pre-registered): if the cash collapse survives every warm-up value AND
the floor, the pathology is not the initialisation and the project stops there.

Usage:  .venv/bin/python tools/pilot_a6.py [--timesteps 7500000] [--seeds 5]
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

OUT = ROOT / "results" / "tables" / "pilot_a6.json"
CKPT = ROOT / "results" / "checkpoints" / "pilot_a6"
VAR_FLOOR = 5.538e-07          # (in-sample 1/N daily sd / 10)^2
UNTRAINED_CASH = 0.083         # the control's value, the health target

ARMS = [
    {"name": "W1",     "dsr_warmup": 1,   "dsr_var_floor": 0.0,       "carry": False},
    {"name": "W5",     "dsr_warmup": 5,   "dsr_var_floor": 0.0,       "carry": False},
    {"name": "W60",    "dsr_warmup": 60,  "dsr_var_floor": 0.0,       "carry": False},
    {"name": "W252",   "dsr_warmup": 252, "dsr_var_floor": 0.0,       "carry": False},
    {"name": "FLOOR",  "dsr_warmup": 1,   "dsr_var_floor": VAR_FLOOR, "carry": False},
]

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def pin(n=1):
    for v in THREAD_VARS:
        os.environ[v] = str(n)


def _worker(job):
    pin(1)
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, str(ROOT / "src"))
    from agent import AgentConfig, build_ppo
    from data import load_panel
    from env import ACTION_BOUND, MarketData, PortfolioEnv
    from stable_baselines3 import PPO

    panel = load_panel(quiet=True)
    md = MarketData.from_panel(panel)
    dates = np.array([str(d.date()) for d in panel["dates"]])
    tr0 = int(np.flatnonzero(dates >= "2014-01-01")[0])
    tr1 = int(np.flatnonzero(dates <= "2018-12-31")[-1])
    te0 = int(np.flatnonzero(dates >= "2020-01-01")[0])
    te1 = int(np.flatnonzero(dates <= "2020-12-31")[-1])

    ck = CKPT / f"{job['name']}_s{job['seed']}.zip"
    cfg = AgentConfig(seed=job["seed"], dsr_warmup=job["dsr_warmup"],
                      dsr_var_floor=job["dsr_var_floor"], carry_moments=job["carry"])
    if ck.exists():
        model = PPO.load(str(ck), device="cpu")
    else:
        model = build_ppo(md, start=tr0, end=tr1, cfg=cfg)
        model.learn(total_timesteps=job["timesteps"], progress_bar=False)
        ck.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(ck))

    # evaluate on the gate year, recording policy health
    env = PortfolioEnv(md, start=te0, end=te1, dsr_warmup=job["dsr_warmup"],
                       dsr_var_floor=job["dsr_var_floor"])
    obs, _ = env.reset()
    W, V, raws = [], [env.port_val], []
    while True:
        t, _ = model.policy.obs_to_tensor(obs)
        with torch.no_grad():
            raw = model.policy.get_distribution(t).distribution.mean.cpu().numpy().ravel()
        raws.append(raw)
        obs, _, _, trunc, info = env.step(np.clip(raw, -ACTION_BOUND, ACTION_BOUND))
        W.append(info["weights"]); V.append(info["portfolio_value"])
        if trunc:
            break
    W = np.array(W); V = np.array(V); raws = np.array(raws)
    r = V[1:] / V[:-1] - 1.0
    from metrics import delta_pw
    return {"arm": job["name"], "seed": job["seed"],
            "cash": float(W[:, -1].mean()),
            "at_bound": float(100 * np.mean(np.abs(raws) >= ACTION_BOUND - 1e-6)),
            "raw_max": float(np.abs(raws).max()),
            "sharpe": float(r.mean() / r.std(ddof=1) * np.sqrt(252)),
            "dpw": float(delta_pw(W).mean()),
            "final": float(V[-1])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=7_500_000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=5)
    args = ap.parse_args()

    jobs = [dict(a, seed=s, timesteps=args.timesteps)
            for a in ARMS for s in range(args.seeds)]
    total = len(jobs) * args.timesteps
    rate = 7539.0        # measured aggregate, 5 concurrent
    print(f"A6 PILOT — {len(ARMS)} arms x {args.seeds} seeds = {len(jobs)} agents")
    print(f"  arms: {[a['name'] for a in ARMS]}")
    print(f"  window: gate window (train 2014-2018, test 2020)")
    print(f"  COST BOUND: {total:,} timesteps at {rate:,.0f}/s measured "
          f"= {total/rate/3600:.1f} h\n")

    pin(1)
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        res = pool.map(_worker, jobs)
    el = time.perf_counter() - t0

    print(f"completed in {el/3600:.2f} h\n")
    print(f"  {'arm':<7} {'cash':>7} {'at-bound':>9} {'|raw|max':>9} {'Sharpe':>8} "
          f"{'dPw':>7}  health")
    summary = {}
    for a in ARMS:
        rs = [x for x in res if x["arm"] == a["name"]]
        c = float(np.mean([x["cash"] for x in rs]))
        ab = float(np.mean([x["at_bound"] for x in rs]))
        rm = float(np.max([x["raw_max"] for x in rs]))
        sh = float(np.mean([x["sharpe"] for x in rs]))
        dp = float(np.mean([x["dpw"] for x in rs]))
        ok_cash = c < 3 * UNTRAINED_CASH
        ok_bound = ab < 1.0
        ok_raw = rm < 10.0
        healthy = ok_cash and ok_bound and ok_raw
        summary[a["name"]] = {"cash": c, "at_bound": ab, "raw_max": rm, "sharpe": sh,
                              "dpw": dp, "passes_health": healthy,
                              "ok_cash": ok_cash, "ok_bound": ok_bound, "ok_raw": ok_raw}
        print(f"  {a['name']:<7} {c:>7.3f} {ab:>8.2f}% {rm:>9.2f} {sh:>8.3f} {dp:>7.4f}"
              f"  {'PASS' if healthy else 'fail'}")
    print(f"  {'untrained control':<7}  {UNTRAINED_CASH:>6.3f} {0.00:>8.2f}% {0.01:>9.2f}")

    n_pass = sum(v["passes_health"] for v in summary.values())
    print(f"\n  arms clearing all three health criteria: {n_pass}/{len(ARMS)}")
    if n_pass == 0:
        print("  *** KILL CONDITION MET — the cash collapse survives every warm-up value")
        print("      and the floor. The pathology is NOT the initialisation. STOP. ***")
    elif n_pass == 1:
        print("  *** FRAGILITY — health restored at exactly one setting. Label as such. ***")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"summary": summary, "per_seed": res,
                               "hours": el / 3600, "timesteps": args.timesteps}, indent=2))
    print(f"\nwrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
