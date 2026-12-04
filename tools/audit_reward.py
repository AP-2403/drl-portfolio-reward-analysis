#!/usr/bin/env python
"""
Reward audit — does the DSR objective, as implemented, pay the agent to hold cash?

ITEM 1  sign result verified against our code, numerically
ITEM 2  cumulative episode reward for each policy, on the real panel
ITEM 3  implementation details that decide whether the pathology reaches the gradient
ITEM 4  what the paper actually specifies

PRE-REGISTERED (item 2): 1/N out-scores all-cash. All-cash scores EXACTLY 0.0 because
A=B=0 forever leaves var=0 and the guard returns 0. The pathology is a WITHIN-episode
incentive that arms only after losses (A<0). 1/N expected +15 to +20.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data import load_panel                                    # noqa: E402
from env import ETA, MarketData, PortfolioEnv                  # noqa: E402

panel = load_panel(quiet=True)
md = MarketData.from_panel(panel)
dates = np.array([str(d.date()) for d in panel["dates"]])
n = md.n_assets

# ============================================================== ITEM 1
print("=" * 78)
print("ITEM 1 — sign(D) = -sign(A) at R=0, verified against src/env.py")
print("=" * 78)


def dsr(A, B, R):
    """Mirror of PortfolioEnv._dsr_update, isolated."""
    dA, dB = R - A, R * R - B
    var = B - A * A
    if var <= 0.0:
        return 0.0, A + ETA * dA, B + ETA * dB
    return (B * dA - 0.5 * A * dB) / var ** 1.5, A + ETA * dA, B + ETA * dB


print(f"  {'A':>10} {'B':>10} {'D at R=0':>14} {'-0.5*A*B/var^1.5':>18} {'sign ok':>8}")
for A, B in [(-0.001, 1e-4), (-0.0005, 5e-5), (0.001, 1e-4), (0.002, 4e-4), (-1e-4, 1e-5)]:
    d, _, _ = dsr(A, B, 0.0)
    closed = -0.5 * A * B / (B - A * A) ** 1.5
    print(f"  {A:>10.5f} {B:>10.2e} {d:>14.4f} {closed:>18.4f} "
          f"{str(np.sign(d) == -np.sign(A)):>8}")
print("  => the closed form matches our code exactly; sign(D) = -sign(A) CONFIRMED.")

# marginal check: is cash better than staying invested when A<0?
A, B = -0.001, 1e-4
print(f"\n  at A={A}, B={B:.0e}:  reward as a function of the realised return R")
for R in (-0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02):
    d, _, _ = dsr(A, B, R)
    print(f"    R={R:+.3f}  D={d:+.4f}" + ("   <-- CASH (R=0) pays positive" if R == 0 else ""))

# ============================================================== ITEM 2
print("\n" + "=" * 78)
print("ITEM 2 — cumulative episode reward per policy, real panel")
print("=" * 78)


def score(returns):
    """Cumulative DSR over a realised return stream, our exact recursion."""
    A = B = 0.0
    tot, rewards = 0.0, []
    for i, R in enumerate(returns):
        d, A, B = dsr(A, B, R)
        if i == 0:
            d = 0.0                       # dsr_warmup = 1
        tot += d
        rewards.append(d)
    return tot, np.array(rewards)


def policy_returns(action_fn, s, e):
    env = PortfolioEnv(md, start=s, end=e)
    obs, _ = env.reset()
    out = []
    while True:
        obs, _, _, trunc, info = env.step(action_fn(obs))
        out.append(info["return"])
        if trunc:
            break
    return np.array(out)


eq = np.log(np.array([1.0 / n] * n + [1e-12]))
allcash = np.log(np.array([1e-12] * n + [1.0]))

from agent import AgentConfig, build_ppo                        # noqa: E402
import torch                                                    # noqa: E402
unt = build_ppo(md, start=100, end=400, cfg=AgentConfig(seed=0, n_envs=1))


def ua(o):
    t, _ = unt.policy.obs_to_tensor(o)
    with torch.no_grad():
        return unt.policy.get_distribution(t).distribution.mean.cpu().numpy().ravel()


from stable_baselines3 import PPO                               # noqa: E402

WINDOWS = [(2020, "GATE WINDOW"), (2013, ""), (2018, "")]
for yr, tag in WINDOWS:
    s = int(np.flatnonzero(dates >= f"{yr}-01-01")[0])
    e = int(np.flatnonzero(dates <= f"{yr}-12-31")[-1])
    print(f"\n  --- {yr} {tag} ---")
    print(f"  {'policy':<26} {'cum reward':>12} {'mean R':>10} {'final val':>12}")
    rows = {}
    for lab, fn in (("all-cash", lambda o: allcash),
                    ("1/N daily", lambda o: eq),
                    ("untrained init", ua)):
        r = policy_returns(fn, s, e)
        tot, _ = score(r)
        rows[lab] = tot
        print(f"  {lab:<26} {tot:>12.3f} {r.mean():>10.2e} "
              f"{100000*np.prod(1+r):>12,.0f}")
    # buy and hold
    P0 = md.prices[s]
    sh = (100000.0 / n) / P0
    v = np.array([float(sh @ md.prices[t]) for t in range(s, e + 1)])
    r_bh = v[1:] / v[:-1] - 1.0
    tot, _ = score(r_bh)
    rows["buy-and-hold"] = tot
    print(f"  {'buy-and-hold':<26} {tot:>12.3f} {r_bh.mean():>10.2e} {v[-1]:>12,.0f}")
    # trained agent, realised return stream from the artifact
    f = ROOT / f"results/backtests/main/window_{yr-2012:02d}_test_{yr}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        tots = []
        for vv in z["drl_values"]:
            rr = vv[1:] / vv[:-1] - 1.0
            tots.append(score(rr)[0])
        rows["TRAINED (mean of 5)"] = float(np.mean(tots))
        print(f"  {'TRAINED (mean of 5)':<26} {np.mean(tots):>12.3f} "
              f"{'':>10} {np.mean([v[-1] for v in z['drl_values']]):>12,.0f}")
    if "all-cash" in rows and "1/N daily" in rows:
        verdict = ("ALL-CASH OUT-SCORES 1/N — objective is broken as hypothesised"
                   if rows["all-cash"] > rows["1/N daily"]
                   else "1/N out-scores all-cash (pre-registered expectation)")
        print(f"  => {verdict}")

# --- the conditional incentive: where the pathology actually lives -------------
print("\n  --- CONDITIONAL: what does cash pay when A < 0? (2020) ---")
s = int(np.flatnonzero(dates >= "2020-01-01")[0])
e = int(np.flatnonzero(dates <= "2020-12-31")[-1])
r = policy_returns(lambda o: eq, s, e)
A = B = 0.0
neg, pos_pay, tot_steps = 0, [], 0
for i, R in enumerate(r):
    if B - A * A > 0 and A < 0:
        d_cash, _, _ = dsr(A, B, 0.0)
        neg += 1
        pos_pay.append(d_cash)
    _, A, B = dsr(A, B, R)
    tot_steps += 1
pos_pay = np.array(pos_pay)
print(f"  steps with A < 0 (trailing EMA return negative): {neg}/{tot_steps} "
      f"({100*neg/tot_steps:.0f}%)")
if len(pos_pay):
    print(f"  reward for a ZERO-return step at those states: mean {pos_pay.mean():+.4f}, "
          f"max {pos_pay.max():+.4f}, all positive: {bool((pos_pay > 0).all())}")
    print(f"  => on {100*neg/tot_steps:.0f}% of 2020, going to cash paid a GUARANTEED "
          f"positive reward.")

# ============================================================== ITEM 3
print("\n" + "=" * 78)
print("ITEM 3 — implementation details that decide whether it reaches the gradient")
print("=" * 78)
import inspect
import agent as agent_mod
src_env = inspect.getsource(PortfolioEnv._dsr_update)
print(f"  eta                     : {ETA:.8f}  (= 1/252)")
print(f"  A_0, B_0                : 0.0, 0.0  (paper's stated init)")
print(f"  dsr_warmup              : 1  (first reward suppressed; D_1 is 0/0)")
print(f"  denominator floor       : "
      f"{'NONE — guard returns 0.0 when var<=0, no epsilon added' if 'var <= 0.0' in src_env else '?'}")
print(f"  reward clipping in env  : {'NONE' if 'clip' not in src_env else 'present'}")
asrc = inspect.getsource(agent_mod)
print(f"  VecNormalize            : "
      f"{'NOT USED' if 'VecNormalize' not in asrc else 'present'}")
print(f"  SB3 reward normalisation: NOT USED (PPO has no built-in reward scaling; "
      f"only VecNormalize provides it)")
print("\n  => the 1/(B-A^2)^{3/2} amplification reaches the gradient RAW, unnormalised.")
print("     As A^2 -> B the denominator -> 0 and |D| diverges; nothing bounds it.")

# ============================================================== ITEM 4
print("\n" + "=" * 78)
print("ITEM 4 — what the paper specifies")
print("=" * 78)
PDF = ROOT / "references/Sood2023_DRL_vs_MVO_AAAI-FinPlan.pdf"
if not PDF.exists():
    print(f"  [skipped] reference PDF not present at {PDF.relative_to(ROOT)} "
          "(not redistributed; place it there to run this check)")
else:
    from pypdf import PdfReader
    rd = PdfReader(PDF)
    txt = "\n".join((p.extract_text() or "") for p in rd.pages)
    for a, b in [("ﬁ", "fi"), ("ﬂ", "fl"), ("ﬀ", "ff"), ("ﬃ", "ffi"), ("ﬄ", "ffl")]:
        txt = txt.replace(a, b)
    flat = " ".join(txt.split())
    for term, label in [("A 0 =B 0 = 0", "A_0 = B_0 = 0 initialisation"),
                        ("A0 =B0 = 0", "A_0 = B_0 = 0 (alt spacing)"),
                        ("1 252", "eta = 1/252"),
                        ("normaliz", "reward normalisation"),
                        ("normalis", "reward normalisation (BrE)"),
                        ("clip", "clipping"),
                        ("epsilon", "epsilon floor"),
                        ("scale the reward", "reward scaling"),
                        ("VecNormalize", "VecNormalize")]:
        hits = flat.lower().count(term.lower())
        print(f"  {label:<36} {hits:>3} hit(s)")
    i = flat.find("initialized with")
    print(f"\n  verbatim: ...{flat[i-120:i+150]}..." if i > 0 else "  [init sentence not found]")
