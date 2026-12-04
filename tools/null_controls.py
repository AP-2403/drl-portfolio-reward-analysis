#!/usr/bin/env python
"""
Null-model controls. No training; minutes on the existing panel.

CHECK 1  environment validated against ground truth computed OUTSIDE the env
CHECK 2  three null policies vs a pre-registered benchmark
CHECK 3  where cash actually comes from, traced line by line

Expectations are PRE-REGISTERED in EXPECT below and printed before any result.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data import load_panel                                    # noqa: E402
from env import ACTION_BOUND, MarketData, PortfolioEnv, softmax  # noqa: E402
from metrics import delta_pw                                   # noqa: E402

EXPECT = """
PRE-REGISTERED EXPECTATIONS (stated before the numbers)
  CHECK 1  env buy-and-hold == direct panel computation to < 1e-6 relative.
           Feeding current weights as the action makes floor(shares*price/price)
           == shares exactly, so no trading occurs. A larger gap = accounting bug.
  CHECK 2  benchmark = the market's realized Sharpe over the identical window.
           1/N daily      : Sharpe ~ market (mildly above), dPw small, cash ~0,   maxw ~0.091
           uniform +-10   : Sharpe ~ 0,                     dPw very high, cash ~0.083, maxw high
           untrained init : Sharpe ~ 1/N,                   dPw ~ 0,       cash ~0.083, maxw ~0.083
           SB3 initialises the action head with orthogonal gain 0.01, so an untrained
           net outputs near-zero logits -> near-uniform softmax.
           IF the untrained control ALSO saturates and ALSO sits near 32% cash, then
           saturation and cash are STRUCTURAL and nothing about "what the agent learned"
           can be read from them.
"""

panel = load_panel(quiet=True)
md = MarketData.from_panel(panel)
dates = np.array([str(d.date()) for d in panel["dates"]])
i0 = int(np.flatnonzero(dates >= "2012-01-01")[0])
i1 = int(np.flatnonzero(dates <= "2021-12-31")[-1])
n = md.n_assets
print(EXPECT)
print(f"span: {dates[i0]} -> {dates[i1]}  ({i1-i0} steps, {n} assets)")

# ---------------------------------------------------------------- benchmark
mkt = panel["market_log_returns"][i0 + 1:i1 + 1]
mkt_simple = np.exp(mkt) - 1.0
mkt_sharpe = mkt_simple.mean() / mkt_simple.std(ddof=1) * np.sqrt(252)
print(f"\nPRE-REGISTERED BENCHMARK: market (S&P 500) Sharpe over this window = "
      f"{mkt_sharpe:.3f}")

# ================================================================ CHECK 1
print("\n" + "=" * 78)
print("CHECK 1 — environment validated against ground truth computed OUTSIDE it")
print("=" * 78)

# ground truth: buy 1/N at t=i0 with whole shares, then NEVER trade
P0 = md.prices[i0]
cash0 = 100_000.0
tgt = cash0 / n
shares0 = np.floor(tgt / P0)
resid0 = cash0 - float(shares0 @ P0)
truth = np.array([float(shares0 @ md.prices[t]) + resid0 for t in range(i0, i1 + 1)])
print(f"  ground truth (outside env): buy {n} indices equally at {dates[i0]}, never trade")
print(f"    initial shares {shares0.astype(int)}")
print(f"    uninvested residual at t0: ${resid0:,.2f}")
print(f"    final value ${truth[-1]:,.2f}   total return {truth[-1]/truth[0]-1:+.4%}")

# same thing THROUGH the env: feed current actual weights so nothing trades.
# The requested book is padded by 1e-9 shares: without it, the softmax/float round-trip
# can leave w*pv/P a hair below an integer and floor() sells one share a day. That is
# a harness artefact (it once produced a spurious 67% "failure"), not an env bug.
env = PortfolioEnv(md, start=i0, end=i1)
obs, _ = env.reset()
env._shares[:] = shares0                 # seed the identical starting book
env.cash = resid0
env.port_val = float(shares0 @ P0) + resid0
env_vals = [env.port_val]
while True:
    w_now = np.empty(n + 1)
    w_now[:n] = (env._shares + 1e-9) * md.prices[env.t] / env.port_val
    w_now[n] = 1.0 - w_now[:n].sum()
    obs, _, _, trunc, info = env.step(np.log(np.clip(w_now, 1e-300, None)))
    env_vals.append(info["portfolio_value"])
    if trunc:
        break
env_vals = np.array(env_vals)
rel = np.abs(env_vals - truth) / truth
print(f"  through env.py:            final value ${env_vals[-1]:,.2f}")
print(f"  max relative difference over {len(truth)} days: {rel.max():.3e}")
ok1 = rel.max() < 1e-6
print(f"  => {'PASS' if ok1 else '*** FAIL — STOP, every number in this project is invalid ***'}")

# ================================================================ CHECK 2
print("\n" + "=" * 78)
print("CHECK 2 — three null policies")
print("=" * 78)


def run(action_fn, label):
    e = PortfolioEnv(md, start=i0, end=i1)
    obs, _ = e.reset()
    W, V, raws = [], [e.port_val], []
    while True:
        a = action_fn(obs)
        raws.append(a)
        obs, _, _, trunc, info = e.step(a)
        W.append(info["weights"]); V.append(info["portfolio_value"])
        if trunc:
            break
    W = np.array(W); V = np.array(V); raws = np.array(raws)
    r = V[1:] / V[:-1] - 1.0
    sh = r.mean() / r.std(ddof=1) * np.sqrt(252)
    return {"label": label, "sharpe": sh, "dpw": delta_pw(W).mean(),
            "cash": W[:, -1].mean(), "maxw": W[:, :-1].max(axis=1).mean(),
            "at_bound": 100 * np.mean(np.abs(raws) >= ACTION_BOUND - 1e-6),
            "raw_max": np.abs(raws).max(),
            "final": V[-1]}


rng = np.random.default_rng(0)
eq = np.log(np.array([1.0 / n] * n + [1e-12]))
res = [run(lambda o: eq, "1/N daily rebalanced"),
       run(lambda o: rng.uniform(-ACTION_BOUND, ACTION_BOUND, n + 1), "uniform random +-10")]

from agent import AgentConfig, build_ppo                        # noqa: E402
import torch                                                    # noqa: E402
untrained = build_ppo(md, start=i0, end=i1, cfg=AgentConfig(seed=0, n_envs=1))


def untrained_action(o):
    t, _ = untrained.policy.obs_to_tensor(o)
    with torch.no_grad():
        return untrained.policy.get_distribution(t).distribution.mean.cpu().numpy().ravel()


res.append(run(untrained_action, "UNTRAINED (random init)"))

print(f"  {'policy':<24} {'Sharpe':>7} {'dPw':>7} {'cash':>7} {'maxw':>7} "
      f"{'at-bound':>9} {'|raw|max':>9}")
for r in res:
    print(f"  {r['label']:<24} {r['sharpe']:>7.3f} {r['dpw']:>7.4f} {r['cash']:>7.3f} "
          f"{r['maxw']:>7.3f} {r['at_bound']:>8.2f}% {r['raw_max']:>9.2f}")
print(f"  {'market benchmark':<24} {mkt_sharpe:>7.3f}")
print(f"  {'TRAINED (2020 window 8)':<24} {'-0.257':>7} {'0.9506':>7} {'0.365':>7} "
      f"{'0.537':>7} {'14.17%':>9} {'32.96':>9}")

# ================================================================ CHECK 3
print("\n" + "=" * 78)
print("CHECK 3 — where cash comes from: one rebalance day, line by line")
print("=" * 78)
print("  SOURCE: env.step does  target = w[:n] * port_val ;  cash = port_val - invested")
print("  w has n+1 = 12 entries. w[n] (the 'cash' output) is NEVER indexed -- but")
print("  sum(w[:n]) = 1 - w[n], so w[n] directly sets the UNALLOCATED fraction.")
print("  => cash = w[n]*port_val  +  whole-share flooring residual.  EXPLICIT, not rounding.\n")

from stable_baselines3 import PPO                               # noqa: E402
m = PPO.load(str(ROOT / "results/checkpoints/main/w08_s0.zip"), device="cpu")
z = np.load(ROOT / "results/backtests/main/window_08_test_2020.npz", allow_pickle=True)
d0 = str(z["dates"][0])
s = int(np.flatnonzero(dates == d0)[0])
crisis = int(np.flatnonzero(dates == "2020-03-16")[0])
e = PortfolioEnv(md, start=s, end=s + 253)
obs, _ = e.reset()
while e.t < crisis:
    a, _ = m.predict(obs, deterministic=True)
    obs, *_ = e.step(a)
a, _ = m.predict(obs, deterministic=True)
w = softmax(a.astype(np.float64))
pv, pr = e.port_val, md.prices[e.t]
tgt = w[:n] * pv
sh = np.floor(tgt / pr)
inv = float(sh @ pr)
print(f"  date {dates[e.t]}   portfolio value ${pv:,.2f}")
print(f"  {'asset':<26} {'w_i':>8} {'target $':>12} {'price':>9} {'shares':>7} {'invested $':>12}")
for i, lab in enumerate(panel["labels"]):
    print(f"  {lab:<26} {w[i]:>8.5f} {tgt[i]:>12,.2f} {pr[i]:>9.2f} {sh[i]:>7.0f} "
          f"{sh[i]*pr[i]:>12,.2f}")
print(f"  {'CASH OUTPUT w[n]':<26} {w[n]:>8.5f}   <-- never indexed, but sets the unallocated share")
print(f"\n  sum(w[:n])              = {w[:n].sum():.5f}   (= 1 - w[n] = {1-w[n]:.5f})")
print(f"  total invested          = ${inv:,.2f}")
print(f"  cash = port_val - inv   = ${pv-inv:,.2f}   ({(pv-inv)/pv:.3%} of book)")
print(f"    explicit  w[n]*pv     = ${w[n]*pv:,.2f}   ({w[n]:.3%})")
print(f"    flooring residual     = ${pv-inv-w[n]*pv:,.2f}   "
       f"({(pv-inv-w[n]*pv)/pv:.3%})")
print(f"\n  => cash is {100*w[n]*pv/(pv-inv):.1f}% EXPLICIT policy choice, "
      f"{100*(pv-inv-w[n]*pv)/(pv-inv):.1f}% rounding.")
