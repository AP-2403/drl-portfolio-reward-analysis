#!/usr/bin/env python
"""
Regenerate the README numbers that no other script prints.

Every figure in README.md must come from a script in this repo. Most come from
gate_repro.py, four_checks.py, audit_reward.py and pilot_a6.py. This script covers the rest:

  1. environment accounting checked against ground truth computed outside the env
  2. all-cash vs 1/N under the DSR reward, every calendar year 2006-2021
  3. how large |D| gets on real rollouts, and how much one step can dominate
  4. DRL cash allocation in the Feb-Mar 2020 crash window vs the rest of 2020
  5. MVO turnover in non-2020 years: ours vs the reference's digitised figure

Usage:  .venv/bin/python tools/verify_readme_numbers.py
Runs in about a minute on CPU; no training.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from backtest import year_bounds                       # noqa: E402
from data import load_panel                            # noqa: E402
from env import ETA, MarketData, PortfolioEnv          # noqa: E402

panel = load_panel(quiet=True)
md = MarketData.from_panel(panel)
dates = np.array([str(d.date()) for d in panel["dates"]])
n = md.n_assets
EQ = np.log(np.array([1.0 / n] * n + [1e-12]))         # 1/N, ~zero cash target


def hdr(s):
    print("\n" + "=" * 78 + f"\n{s}\n" + "=" * 78)


# ======================================================================== 1
hdr("1. Environment accounting vs ground truth computed OUTSIDE the env (2012-2021)")
i0 = int(np.flatnonzero(dates >= "2012-01-01")[0])
i1 = int(np.flatnonzero(dates <= "2021-12-31")[-1])

# (a) 1/N daily rebalancing, independent re-implementation of the stated mechanics
pv, shares = 100_000.0, np.zeros(n)
w = np.exp(EQ) / np.exp(EQ).sum()
ref = [pv]
for t in range(i0, i1):
    shares = np.floor(w[:n] * pv / md.prices[t])
    cash = pv - shares @ md.prices[t]
    pv = shares @ md.prices[t + 1] + cash
    ref.append(pv)
env = PortfolioEnv(md, start=i0, end=i1)
env.reset()
got, cons = [env.port_val], []
while True:
    _, _, _, trunc, info = env.step(EQ)
    got.append(info["portfolio_value"])
    cons.append(abs(info["portfolio_value"] - (env._shares @ md.prices[env.t] + env.cash)))
    if trunc:
        break
ref, got = np.array(ref), np.array(got)
print(f"  1/N daily, env vs independent re-implementation: max |diff| = "
      f"{np.abs(ref - got).max():.3e}  over {len(ref)} values")
print(f"  value conservation (pv == shares.P + cash) each step: max |err| = {max(cons):.3e}")

# (b) buy-and-hold: request the CURRENT book each day so no trade should occur.
# A naive harness passes w = shares*P/pv; the softmax/float round-trip can leave
# w*pv/P a hair below an integer and floor() then sells one share. That is a harness
# artefact, not an env bug, so the request is padded by 1e-9 shares (far below one share).
P0 = md.prices[i0]
shares0 = np.floor((100_000.0 / n) / P0)
resid0 = 100_000.0 - shares0 @ P0
truth = np.array([shares0 @ md.prices[t] + resid0 for t in range(i0, i1 + 1)])
env = PortfolioEnv(md, start=i0, end=i1)
env.reset()
env._shares[:] = shares0
env.cash, env.port_val = resid0, float(shares0 @ P0 + resid0)
vals = [env.port_val]
while True:
    wn = np.empty(n + 1)
    wn[:n] = (env._shares + 1e-9) * md.prices[env.t] / env.port_val
    wn[n] = 1.0 - wn[:n].sum()
    _, _, _, trunc, info = env.step(np.log(wn))
    vals.append(info["portfolio_value"])
    if trunc:
        break
rel = np.abs(np.array(vals) - truth) / truth
print(f"  buy-and-hold, env vs direct panel computation: max relative diff = {rel.max():.3e}")

# ======================================================================== 2
hdr("2. All-cash vs 1/N: cumulative DSR reward per calendar year (eta=1/252, A0=B0=0)")


def dsr_total(returns):
    A = B = 0.0
    tot, mx = 0.0, 0.0
    for i, R in enumerate(returns):
        dA, dB, var = R - A, R * R - B, B - A * A
        d = 0.0 if (i == 0 or var <= 0.0) else (B * dA - 0.5 * A * dB) / var ** 1.5
        tot += d
        mx = max(mx, abs(d))
        A, B = A + ETA * dA, B + ETA * dB
    return tot, mx


years, cash_wins = list(range(2006, 2022)), []
print(f"  {'year':>6} {'1/N cum. reward':>16}   all-cash = 0.000 exactly (var stays 0)")
for y in years:
    s, e = year_bounds(dates, y)
    s, e = max(s, md.first_valid_t), min(e, md.n_days - 1)   # final step needs a next-day price
    ev = PortfolioEnv(md, start=s, end=e)
    ev.reset()
    rets = []
    while True:
        _, _, _, trunc, info = ev.step(EQ)
        rets.append(info["return"])
        if trunc:
            break
    tot, _ = dsr_total(np.array(rets))
    flag = "  <-- all-cash scores higher" if tot < 0 else ""
    if tot < 0:
        cash_wins.append(y)
    print(f"  {y:>6} {tot:>16.3f}{flag}")
print(f"  => all-cash out-scores 1/N in {len(cash_wins)} of {len(years)} years: {cash_wins}")

# ======================================================================== 3
hdr("3. Largest single-step |D| on saved test rollouts (50 agents, 2012-2021)")
mx_all, where = 0.0, None
typical = []
for f in sorted((ROOT / "results/backtests/main").glob("window_*_test_*.npz")):
    d = np.load(f, allow_pickle=True)
    r = np.abs(d["drl_rewards"])
    typical.append(np.median(r))
    k = np.unravel_index(np.argmax(r), r.shape)
    if r[k] > mx_all:
        mx_all, where = float(r[k]), (f.name, int(k[0]), int(k[1]))
print(f"  max |D| = {mx_all:,.1f}  at {where[0]} seed {where[1]} step {where[2]}")
print(f"  median |D| per window: {np.round(typical, 3).tolist()}")

# how much of each agent's cumulative test reward comes from its first rewarded step
shares, w08 = [], []
for f in sorted((ROOT / "results/backtests/main").glob("window_*_test_*.npz")):
    rw = np.load(f, allow_pickle=True)["drl_rewards"]
    for k in range(rw.shape[0]):
        tot = np.abs(rw[k]).sum()
        sh = abs(rw[k, 1]) / tot if tot > 0 else 0.0      # step 0 is suppressed (D_1 = 0/0)
        shares.append(sh)
        if "window_08" in f.name:
            w08.append(sh)
shares = np.array(shares)
print(f"  share of |cumulative reward| from the first rewarded step, 50 agents:")
print(f"    median {np.median(shares):.1%}   agents above 50%: {(shares > 0.5).sum()}/50   "
      f"window 08 median {np.median(w08):.1%}")

# ======================================================================== 4
hdr("4. DRL cash allocation: 2020-02-19..2020-03-23 crash window vs rest of 2020")
d = np.load(ROOT / "results/backtests/main/window_08_test_2020.npz", allow_pickle=True)
dd = np.array([str(x)[:10] for x in d["dates"]])
cash = d["drl_weights"][:, :, -1]                       # (5 seeds, T) softmax cash output
win = (dd >= "2020-02-19") & (dd <= "2020-03-23")
print(f"  steps in window: {win.sum()}")
print(f"  ensemble mean cash  window {cash[:, win].mean():.3f}   rest {cash[:, ~win].mean():.3f}")
print(f"  per seed (window): {np.round(cash[:, win].mean(axis=1), 3).tolist()}")

# ======================================================================== 5
hdr("5. MVO turnover outside 2020: ours vs reference (digitised Figure 2)")
g = json.load(open(ROOT / "results/tables/g_repro_main.json"))
p = json.load(open(ROOT / "results/tables/paper_targets.json"))
yrs = p["figure2_digitized"]["years"]
ref_mvo = dict(zip(yrs, p["figure2_digitized"]["avg_daily_dpw"]["MVO"]))
ours = {r["year"]: r["mvo_dpw"] for r in g["per_year"]}
o = [ours[y] for y in yrs if y != 2020]
r = [ref_mvo[y] for y in yrs if y != 2020]
print(f"  ours      range {min(o):.3f}-{max(o):.3f}  mean {np.mean(o):.3f}")
print(f"  reference range {min(r):.3f}-{max(r):.3f}  mean {np.mean(r):.3f}")
