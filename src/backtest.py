#!/usr/bin/env python
"""
The replication protocol: 10 sliding windows x 5 seeds, chained.

Their protocol (section 5.2), preserved including its asymmetry:
  * 10 window groups, each shifted 1 year: 5y train -> 1y validation -> 1y held-out test
  * window 0 trains [2006-2011), validates 2011, tests 2012; window 9 tests 2021
  * 5 agents per window (different seeds)
  * SELECTION uses best-of-5 by mean episode validation reward
  * REPORTING uses mean-of-5
  * the best agent seeds the next window's 5 agents
That selection/reporting asymmetry is theirs. It is not a bug to fix.

Crash safety: every agent is checkpointed to disk the moment it finishes, and the run
skips any agent whose checkpoint already exists. A crash costs one agent, not the run.

Instrumentation that must exist BEFORE the run (C13): MVO's per-day fallback flag is
recorded alongside its weights, so 2020 turnover can be decomposed into
optimiser-to-optimiser days and fallback-transition days. Without it, Task 3 cannot
distinguish Michaud error-maximization from a regime-switching artefact of the fallback
rule, and the whole run would need repeating.

Usage:
    .venv/bin/python src/backtest.py                    # full run
    .venv/bin/python src/backtest.py --windows 0,1      # subset
    .venv/bin/python src/backtest.py --timesteps 100000 # pilot
"""

from __future__ import annotations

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

RESULTS = ROOT / "results"
CKPT_DIR = RESULTS / "checkpoints"
BT_DIR = RESULTS / "backtests"

N_SEEDS = 5
N_WINDOWS = 10
FIRST_TRAIN_YEAR = 2006
TRAIN_YEARS = 5


# ------------------------------------------------------------------- windowing
def year_bounds(dates: np.ndarray, year: int) -> tuple[int, int]:
    """[start, end) index range covering a calendar year."""
    y = np.array([int(str(d)[:4]) for d in dates])
    idx = np.flatnonzero(y == year)
    if idx.size == 0:
        raise ValueError(f"no trading days found for {year}")
    return int(idx[0]), int(idx[-1]) + 1


def build_windows(dates: np.ndarray, first_valid_t: int, n_days: int) -> list[dict]:
    """The 10 groups. Window w: train [2006+w, 2011+w), validate 2011+w, test 2012+w."""
    out = []
    for w in range(N_WINDOWS):
        t0 = FIRST_TRAIN_YEAR + w
        train_start, _ = year_bounds(dates, t0)
        _, train_end = year_bounds(dates, t0 + TRAIN_YEARS - 1)
        val_start, val_end = year_bounds(dates, t0 + TRAIN_YEARS)
        test_start, test_end = year_bounds(dates, t0 + TRAIN_YEARS + 1)
        if train_start < first_valid_t:
            raise ValueError(
                f"window {w}: train start index {train_start} precedes the first index "
                f"with a full lookback ({first_valid_t}); the panel needs more warm-up")
        out.append({
            "window": w,
            "train_years": f"{t0}-{t0+TRAIN_YEARS-1}",
            "validation_year": t0 + TRAIN_YEARS,
            "test_year": t0 + TRAIN_YEARS + 1,
            "train": (train_start, min(train_end, n_days - 1)),
            "validation": (val_start, min(val_end, n_days - 1)),
            "test": (test_start, min(test_end, n_days - 1)),
        })
    return out


# ---------------------------------------------------------------- deterministic roll
def run_policy(model, market, start: int, end: int) -> dict:
    """Deterministic rollout over [start, end). Records weights actually held."""
    from env import PortfolioEnv

    env = PortfolioEnv(market, start=start, end=end)
    obs, _ = env.reset()
    weights, values, rewards = [], [env.port_val], []
    while True:
        action, _ = model.predict(obs, deterministic=True)   # their evaluation mode
        obs, reward, _, trunc, info = env.step(action)
        weights.append(info["weights"])
        values.append(info["portfolio_value"])
        rewards.append(reward)
        if trunc:
            break
    return {"weights": np.asarray(weights), "values": np.asarray(values),
            "rewards": np.asarray(rewards)}


def validation_score(model, market, start: int, end: int) -> float:
    """Mean episode reward on the validation year — their selection criterion."""
    return float(run_policy(model, market, start, end)["rewards"].mean())


def run_mvo(panel: dict, start: int, end: int, lookback: int = 60) -> dict:
    """MVO over [start, end), recording the A10 fallback flag per day (C13)."""
    from mvo import mvo_weights

    simple = np.exp(panel["log_returns"]) - 1.0        # A9: MVO uses simple returns
    prices = panel["prices"]
    n = prices.shape[1]

    w_hist, fb_hist, shrink_hist, npos_hist = [], [], [], []
    shares = np.zeros(n)
    cash = 100_000.0
    port_val = 100_000.0
    values = [port_val]

    for t in range(start, end):
        mu_window = simple[t - lookback:t]
        w, info = mvo_weights(mu_window)
        w_hist.append(w)
        fb_hist.append(info["fallback"] is not None)
        shrink_hist.append(info["shrinkage"])
        npos_hist.append(int((info["mu"] > 0).sum()))

        target = w * port_val
        shares = np.floor_divide(target, prices[t])
        cash = port_val - float(shares @ prices[t])
        port_val = float(shares @ prices[t + 1]) + cash
        values.append(port_val)

    return {"weights": np.asarray(w_hist), "fallback": np.asarray(fb_hist, dtype=bool),
            "shrinkage": np.asarray(shrink_hist), "n_positive_means": np.asarray(npos_hist),
            "values": np.asarray(values)}


# ------------------------------------------------------------------------- run
THREAD_ENV_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                   "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def pin_threads(n: int = 1) -> None:
    """Must be set before torch/numpy load, so the parent sets it before spawning."""
    for var in THREAD_ENV_VARS:
        os.environ[var] = str(n)


def _train_worker(payload: dict) -> dict:
    """Train ONE seed in its own process and checkpoint it.

    The 5 seeds within a window are independent -- they all start from the same
    seed policy -- so they parallelise cleanly. Windows cannot: each is chained to the
    previous window's best agent.
    """
    pin_threads(1)
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, str(ROOT / "src"))

    import env as env_mod
    if payload["action_bound"] is not None:
        env_mod.ACTION_BOUND = float(payload["action_bound"])

    from agent import AgentConfig, build_ppo
    from data import load_panel
    from env import MarketData
    from stable_baselines3 import PPO

    ckpt = Path(payload["ckpt"])
    if ckpt.exists():
        return {"seed": payload["seed"], "cached": True, "elapsed": 0.0}

    market = MarketData.from_panel(load_panel(quiet=True))
    cfg = AgentConfig(seed=payload["cfg_seed"])
    parent = (PPO.load(payload["seed_policy"], device="cpu")
              if payload["seed_policy"] else None)

    t0 = time.perf_counter()
    model = build_ppo(market, start=payload["train"][0], end=payload["train"][1],
                      cfg=cfg, seed_policy=parent, verbose=0)
    model.learn(total_timesteps=payload["timesteps"], progress_bar=False)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(ckpt))
    return {"seed": payload["seed"], "cached": False,
            "elapsed": time.perf_counter() - t0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--timesteps", type=int, default=None,
                    help="override total timesteps per agent (default: Table 1's 7.5M)")
    ap.add_argument("--windows", type=str, default=None, help="e.g. 0,1,2")
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--action-bound", type=float, default=None,
                    help="A11 sensitivity arm; default uses env.ACTION_BOUND")
    ap.add_argument("--tag", type=str, default="main", help="run label for artifact paths")
    ap.add_argument("--jobs", type=int, default=3,
                    help="seeds trained concurrently (max 5; windows are chained)")
    ap.add_argument("--verbose", type=int, default=0)
    args = ap.parse_args()

    import env as env_mod
    if args.action_bound is not None:
        env_mod.ACTION_BOUND = float(args.action_bound)      # A11 arm

    from agent import AgentConfig, TOTAL_TIMESTEPS, describe_config
    from data import load_panel
    from env import MarketData

    timesteps = args.timesteps or TOTAL_TIMESTEPS
    panel = load_panel()
    market = MarketData.from_panel(panel)
    dates = np.array([str(d.date()) for d in panel["dates"]])
    windows = build_windows(dates, market.first_valid_t, market.n_days)
    if args.windows:
        keep = {int(x) for x in args.windows.split(",")}
        windows = [w for w in windows if w["window"] in keep]

    ckpt_root = CKPT_DIR / args.tag
    bt_root = BT_DIR / args.tag
    ckpt_root.mkdir(parents=True, exist_ok=True)
    bt_root.mkdir(parents=True, exist_ok=True)

    print(describe_config(AgentConfig(seed=0)))
    print(f"\nrun tag        : {args.tag}")
    print(f"action bound   : +/-{env_mod.ACTION_BOUND}  (A11)")
    print(f"timesteps/agent: {timesteps:,}")
    print(f"windows        : {[w['window'] for w in windows]}")
    print(f"seeds/window   : {args.seeds}   (concurrent: {min(args.jobs, args.seeds)})")
    print(f"total agents   : {len(windows) * args.seeds}\n")
    for w in windows:
        print(f"  window {w['window']}: train {w['train_years']} "
              f"({w['train'][1]-w['train'][0]} days)  val {w['validation_year']}  "
              f"test {w['test_year']}")

    seed_policy_path = None
    t_start = time.perf_counter()
    manifest = []

    for win in windows:
        w = win["window"]
        print(f"\n{'='*74}\nWINDOW {w}  train {win['train_years']} | "
              f"val {win['validation_year']} | test {win['test_year']}\n{'='*74}")
        ckpts = [ckpt_root / f"w{w:02d}_s{s}.zip" for s in range(args.seeds)]
        jobs = [{"seed": s, "cfg_seed": 1000 * w + s, "ckpt": str(ckpts[s]),
                 "train": win["train"], "timesteps": timesteps,
                 "seed_policy": str(seed_policy_path) if seed_policy_path else None,
                 "action_bound": args.action_bound}
                for s in range(args.seeds)]

        t_win = time.perf_counter()
        pin_threads(1)                       # before the pool, so children inherit
        if args.jobs > 1:
            with mp.get_context("spawn").Pool(min(args.jobs, args.seeds)) as pool:
                res = pool.map(_train_worker, jobs)
        else:
            res = [_train_worker(j) for j in jobs]
        for r in sorted(res, key=lambda x: x["seed"]):
            how = ("loaded from checkpoint" if r["cached"]
                   else f"trained in {r['elapsed']/60:.1f} min")
            print(f"  seed {r['seed']}: {how}")
        print(f"  window training wall-clock {(time.perf_counter()-t_win)/60:.1f} min")

        from stable_baselines3 import PPO
        models = [PPO.load(str(c), device="cpu") for c in ckpts]
        scores = [validation_score(m, market, *win["validation"]) for m in models]
        for s, sc in enumerate(scores):
            print(f"  seed {s}: val_reward {sc:+.6f}")

        best = int(np.argmax(scores))
        print(f"  best-of-5 -> seed {best} (val {scores[best]:+.6f})  [selection]")

        # ---- deterministic backtest on the held-out test year, all 5 agents -------
        ts0, ts1 = win["test"]
        rolls = [run_policy(m, market, ts0, ts1) for m in models]
        mvo = run_mvo(panel, ts0, ts1)

        drl_weights = np.stack([r["weights"] for r in rolls])        # (5, T, n+1)
        out = bt_root / f"window_{w:02d}_test_{win['test_year']}.npz"
        np.savez_compressed(
            out,
            dates=dates[ts0:ts1],
            drl_weights=drl_weights,
            drl_values=np.stack([r["values"] for r in rolls]),
            drl_rewards=np.stack([r["rewards"] for r in rolls]),
            validation_scores=np.asarray(scores),
            best_seed=best,
            mvo_weights=mvo["weights"],
            mvo_fallback=mvo["fallback"],              # C13 instrumentation
            mvo_shrinkage=mvo["shrinkage"],
            mvo_n_positive_means=mvo["n_positive_means"],
            mvo_values=mvo["values"],
        )
        fb_rate = float(mvo["fallback"].mean())
        print(f"  MVO fallback fired on {fb_rate*100:.1f}% of {win['test_year']} days"
              f"  [C13 instrumentation recorded]")
        print(f"  saved {out.relative_to(ROOT)}")

        manifest.append({"window": w, "test_year": win["test_year"],
                         "validation_scores": scores, "best_seed": best,
                         "mvo_fallback_rate": fb_rate,
                         "artifact": str(out.relative_to(ROOT))})
        (bt_root / "manifest.json").write_text(json.dumps(manifest, indent=2))

        seed_policy_path = ckpts[best]      # chain: best agent seeds the next window

    print(f"\nTOTAL WALL-CLOCK {(time.perf_counter()-t_start)/3600:.2f} h")
    print(f"artifacts in {bt_root.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
