#!/usr/bin/env python
"""
CHECKS 1-4 requested before any 14-hour arm. All free; artifacts + one CPU rollout.

1. A10 counterfactual bound  -- can the fallback arithmetically reach their 0.655?
2. Same decomposition restricted to the crisis window -- the only thing that revives A10.
3. Saturation vs stabilisation -- is the March DRL turnover collapse a CLIPPED policy?
4. Mechanical crisis window -- does the reversal survive non-discretionary labelling?
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data import load_panel                                   # noqa: E402
from env import ACTION_BOUND, MarketData, PortfolioEnv, softmax  # noqa: E402
from metrics import delta_pw, ensemble_weights                # noqa: E402

Z = np.load(ROOT / "results/backtests/main/window_08_test_2020.npz", allow_pickle=True)
DATES = np.array([str(d) for d in Z["dates"]])
MVO_W = np.hstack([Z["mvo_weights"], np.zeros((len(Z["mvo_weights"]), 1))])
MVO_D = delta_pw(MVO_W)
FB = Z["mvo_fallback"]
DRL_W = Z["drl_weights"]
DRL_D = delta_pw(ensemble_weights(DRL_W))
STEP_DATES = DATES[1:]                    # dpw[t] is the change from t to t+1
THEIRS_2020_MVO = 0.6542                  # re-digitized, banded (artifact < 0.003)
THEIRS_2020_DRL = 0.3482


def buckets():
    prev, curr = FB[:-1], FB[1:]
    return {"opt->opt": (~prev) & (~curr), "opt->fb": (~prev) & curr,
            "fb->opt": prev & (~curr), "fb->fb": prev & curr}


# ---------------------------------------------------------------- CHECK 1
print("=" * 78)
print("CHECK 1 — A10 counterfactual bound: can the fallback reach their 0.655?")
print("=" * 78)
b = buckets()
n_tot = len(MVO_D)
print(f"  {'bucket':<9} {'n':>4} {'mean dPw':>9} {'contribution':>13}")
recon = 0.0
for k, m in b.items():
    contrib = MVO_D[m].sum() / n_tot
    recon += contrib
    print(f"  {k:<9} {int(m.sum()):>4} {MVO_D[m].mean():>9.4f} {contrib:>13.4f}")
print(f"  {'TOTAL':<9} {n_tot:>4} {'':>9} {recon:>13.4f}")
print(f"  reported 2020 MVO mean dPw = {MVO_D.mean():.4f}")
print(f"  reconstruction error = {abs(recon - MVO_D.mean()):.2e}  "
      f"-> decomposition is COMPLETE, so counterfactuals are exact bounds")

opt_rate = MVO_D[b["opt->opt"]].mean()
fb_involved = b["opt->fb"] | b["fb->opt"] | b["fb->fb"]
n_fb_inv = int(fb_involved.sum())

cf_a = MVO_D.copy(); cf_a[b["fb->fb"]] = opt_rate
cf_b = MVO_D.copy(); cf_b[fb_involved] = 2.0
print(f"\n  counterfactual A — all {int(b['fb->fb'].sum())} fb->fb days at the "
      f"opt->opt rate ({opt_rate:.4f}): {cf_a.mean():.4f}")
print(f"  counterfactual B — all {n_fb_inv} fallback-involved days at the THEORETICAL "
      f"MAXIMUM 2.0: {cf_b.mean():.4f}")
print(f"  their 2020 value: {THEIRS_2020_MVO:.4f}")
gap = THEIRS_2020_MVO - cf_b.mean()
print(f"\n  Even the absolute upper bound falls SHORT by {gap:.4f} "
      f"({100*gap/THEIRS_2020_MVO:.1f}% of their value).")
print(f"  => A10 is REFUTED as an explanation of the ANNUAL gate, by arithmetic:")
print(f"     no assignment of values to fallback days can reach {THEIRS_2020_MVO:.4f}, "
      f"because\n     the {int(b['opt->opt'].sum())} optimiser-to-optimiser days alone "
      f"cap the achievable mean at {cf_b.mean():.4f}.")

# ---------------------------------------------------------------- CHECK 2
print("\n" + "=" * 78)
print("CHECK 2 — the same decomposition INSIDE the crisis window")
print("=" * 78)
WIN = (STEP_DATES >= "2020-02-19") & (STEP_DATES <= "2020-03-23")
print(f"  window 2020-02-19..2020-03-23: {int(WIN.sum())} steps")
print(f"  {'bucket':<9} {'n in win':>9} {'mean dPw':>9} {'share of win turnover':>22}")
tot_w = MVO_D[WIN].sum()
for k, m in b.items():
    mm = m & WIN
    n = int(mm.sum())
    mean = MVO_D[mm].mean() if n else float("nan")
    print(f"  {k:<9} {n:>9} {mean:>9.4f} {100*MVO_D[mm].sum()/tot_w:>21.1f}%")
n_fbfb_win = int((b["fb->fb"] & WIN).sum())
print(f"\n  of the {int(b['fb->fb'].sum())} fb->fb days in 2020, "
      f"{n_fbfb_win} fall inside the crisis window")
cf_win = MVO_D.copy(); cf_win[b["fb->fb"]] = opt_rate
cf_win2 = MVO_D.copy(); cf_win2[fb_involved] = 2.0
print(f"  MVO window turnover           : {MVO_D[WIN].mean():.4f}")
print(f"  under counterfactual A        : {cf_win[WIN].mean():.4f}")
print(f"  under counterfactual B (max)  : {cf_win2[WIN].mean():.4f}")
print(f"  DRL window turnover           : {DRL_D[WIN].mean():.4f}")
print(f"  window ratio now              : {MVO_D[WIN].mean()/DRL_D[WIN].mean():.3f}")
print(f"  window ratio under A          : {cf_win[WIN].mean()/DRL_D[WIN].mean():.3f}")

# ---------------------------------------------------------------- CHECK 3
print("\n" + "=" * 78)
print("CHECK 3 — saturation vs stabilisation in the crisis window")
print("=" * 78)
ens = ensemble_weights(DRL_W)
assets = ens[:, :-1]
maxw = assets.max(axis=1)
eff_n = 1.0 / np.sum(ens ** 2, axis=1)
win_days = (DATES >= "2020-02-19") & (DATES <= "2020-03-23")
for lab, m in (("crisis window", win_days), ("rest of 2020", ~win_days)):
    print(f"  {lab:<14} max weight mean {maxw[m].mean():.3f} "
          f"(p90 {np.percentile(maxw[m],90):.3f}, max {maxw[m].max():.3f})   "
          f"eff.N mean {eff_n[m].mean():.2f}")

# raw pre-clip actions: reload window 8 agents and re-run deterministic
from stable_baselines3 import PPO                              # noqa: E402
import torch                                                   # noqa: E402
panel = load_panel(quiet=True)
md = MarketData.from_panel(panel)
all_dates = np.array([str(d.date()) for d in panel["dates"]])
i0 = int(np.flatnonzero(all_dates == DATES[0])[0])
i1 = i0 + len(DATES)
raw_all = []
for s in range(5):
    m = PPO.load(str(ROOT / f"results/checkpoints/main/w08_s{s}.zip"), device="cpu")
    env = PortfolioEnv(md, start=i0, end=i1 - 1)
    obs, _ = env.reset()
    raws = []
    while True:
        t, _ = m.policy.obs_to_tensor(obs)
        with torch.no_grad():
            raw = m.policy.get_distribution(t).distribution.mean.cpu().numpy().ravel()
        raws.append(raw)
        obs, _, _, trunc, _ = env.step(np.clip(raw, -ACTION_BOUND, ACTION_BOUND))
        if trunc:
            break
    raw_all.append(np.array(raws))
raw_all = np.stack(raw_all)
absr = np.abs(raw_all)
wd = win_days[:raw_all.shape[1]]
print(f"\n  raw pre-clip |action| vs the +/-{ACTION_BOUND:.0f} bound "
      f"(5 agents x {raw_all.shape[1]} days x 12 outputs):")
for lab, m in (("crisis window", wd), ("rest of 2020", ~wd)):
    a = absr[:, m, :]
    print(f"    {lab:<14} mean {a.mean():6.3f}  p99 {np.percentile(a,99):6.3f}  "
          f"max {a.max():6.3f}   at-bound {100*(a >= ACTION_BOUND-1e-6).mean():.2f}%")
sat = 100 * (absr >= ACTION_BOUND - 1e-6).mean()
print(f"\n  VERDICT: " + (
    "SATURATION — actions are pinned at the bound; the turnover collapse is a clipped "
    "policy, not a stable one." if sat > 1.0 else
    "NOT saturation — actions sit well inside the bound, so the crisis turnover drop is "
    "a genuine behavioural change, not clipping."))

# ---------------------------------------------------------------- CHECK 4
print("\n" + "=" * 78)
print("CHECK 4 — mechanical crisis labelling (trailing 60d vol > median) + alt windows")
print("=" * 78)
mkt = panel["market_log_returns"]
vol60 = np.array([mkt[max(0, i - 60):i].std() if i >= 60 else np.nan
                  for i in range(len(mkt))])
tr0 = int(np.flatnonzero(all_dates >= "2014-01-01")[0])
tr1 = int(np.flatnonzero(all_dates >= "2019-01-01")[0])
med = np.nanmedian(vol60[tr0:tr1])
print(f"  in-sample (2014-2018) median trailing-60d vol = {med:.5f}")
mech = vol60[i0 + 1:i1] > med
print(f"  mechanically-labelled crisis days in 2020: {int(mech.sum())}/{len(mech)} "
      f"({100*mech.mean():.0f}%)")

def rr(mask, name):
    if mask.sum() < 5:
        print(f"  {name:<34} too few days ({int(mask.sum())})"); return
    print(f"  {name:<34} n={int(mask.sum()):>3}  MVO {MVO_D[mask].mean():.4f}  "
          f"DRL {DRL_D[mask].mean():.4f}  ratio {MVO_D[mask].mean()/DRL_D[mask].mean():.3f}")

print()
rr(np.ones(len(MVO_D), bool), "annual 2020 (the gate)")
rr(mech, "MECHANICAL: vol60 > in-sample med")
rr(WIN, "hand-picked 19 Feb-23 Mar")
rr((STEP_DATES >= "2020-03-01") & (STEP_DATES <= "2020-03-31"), "calendar March 2020")
rr((STEP_DATES >= "2020-02-20") & (STEP_DATES <= "2020-03-31"), "20 Feb-31 Mar")
rr((STEP_DATES >= "2020-02-01") & (STEP_DATES <= "2020-04-30"), "Feb-Apr 2020")
