# DRL vs Mean-Variance Portfolio Allocation: a replication and reward-function analysis

An analysis project. We rebuilt a deep-reinforcement-learning (PPO) portfolio agent and a
mean-variance optimizer (MVO) on the 11 S&P 500 sectors, tested whether a reported
"DRL trades less than MVO in a crisis" result holds up, and traced why it didn't in our
implementation.

**Short version:** in our implementation, the agent traded about **3× more** than MVO,
not less, and lost to it on Sharpe ratio. The most likely cause is the reward function. The
**differential Sharpe ratio** reward, in the form specified, pays a positive reward for
holding cash after losses and can blow up without bound. The trained agent moved heavily
into cash and saturated its action space.

---

## Reference implementation

The setup follows **Sood et al. (2023), "Deep Reinforcement Learning for Optimal Portfolio
Allocation: A Comparative Study with Mean-Variance Optimization"** (FinPlan'23 workshop,
ICAPS 2023; [arXiv:2602.17098](https://arxiv.org/abs/2602.17098)), which we used as the
reference specification. Its reward is the **differential Sharpe ratio**, which it attributes
to **Moody et al. (1998)**. We took the formula, starting values and η = 1/252 from the
reference itself, not from Moody et al. directly. From the reference we took:

- the universe (11 S&P 500 sector indices) and the period, 2006–2021;
- the environment design: softmax weights, whole shares, cash remainder, long-only;
- the PPO hyperparameters and network (`[64,64]`, tanh, `log_std_init = −1`);
- the MVO baseline (Ledoit-Wolf covariance, Sharpe maximisation, 60-day lookback);
- the protocol: 10 sliding windows (5 y train → 1 y validation → 1 y test), 5 seeds each, best seed carried into the next window;
- the turnover metric Δp_w, the daily change in portfolio weights excluding cash, range [0, 2];
- the reported figures we compared against. The text states that MVO's portfolio change was
  "nearly double" DRL's in the 2020 downturn. The turnover values are plotted per test year
  (not tabulated), so we digitised them from the figure: for 2020, MVO ≈ 0.65–0.66 and
  DRL ≈ 0.35, a ratio of **≈ 1.89**.

Where the reference leaves a detail unspecified, the choice we made is listed in
[§6](#6-choices-we-had-to-make).

The reference PDF is not included in this repo; it is available from
[arXiv:2602.17098](https://arxiv.org/abs/2602.17098). The reference figures we compare
against are already extracted to `results/tables/paper_targets.json`. To re-extract them
(`tools/extract_paper_targets.py`, `tools/redigitize_dpw.py`), download the PDF and save it
as `references/Sood2023_DRL_vs_MVO_AAAI-FinPlan.pdf`.

---

## 1. What we set out to analyse

The starting observation was counterintuitive. For 2020, the reference reports that MVO's
portfolio changed **nearly twice as much per day** as the DRL agent's. A neural policy was
more stable than classical optimisation exactly when markets were least stable.

The plan had two stages:

1. **Reproduce the turnover result first.** There is no point explaining an effect that
   isn't there.
2. **Then explain it.** Measure how sensitive each method is to noise in its inputs (MVO is
   known to amplify estimation error). Check whether the agent's weights load on known
   factors such as value, momentum or low volatility. Check how all of this changes with
   rebalancing horizon.

Stage 2 only ran if stage 1 passed. **Stage 1 failed, so stage 2 was never run.** Everything
below is about stage 1 and the investigation into why it failed.

---

## 2. What we built

| Component | What it does | How we checked it |
|---|---|---|
| [`src/data.py`](src/data.py) | Downloads 11 sector indices, the S&P 500 and VIX from Yahoo Finance (2005–2021). Aligns them on common trading days (4,277 rows) and writes a provenance file beside each series | provenance asserted on every load; no silent fallbacks |
| [`src/env.py`](src/env.py) | Market-replay environment with the reward; all arrays precomputed so a step is pure indexing | hand-computed 3-asset episode (unit test); on 2012–2021 real data, value conservation, an independent re-implementation of 1/N, and buy-and-hold all match to 0.0 (`tools/verify_readme_numbers.py`) |
| [`src/mvo.py`](src/mvo.py) | Mean-variance optimiser (Ledoit-Wolf, Sharpe maximisation, long-only) | hand-solved 2-asset and 3-asset cases, brute-force search, fallback behaviour (unit tests) |
| [`src/agent.py`](src/agent.py) | PPO via Stable-Baselines3 with the reference hyperparameters | unit tests check each hyperparameter is actually carried by the model |
| [`src/backtest.py`](src/backtest.py) | The 10-window × 5-seed protocol, run in parallel | no dedicated unit test; window layout and per-window best seed are recorded in `results/backtests/main/manifest.json` |
| [`src/metrics.py`](src/metrics.py) | Turnover (Δp_w), seed-ensembling options, turnover breakdown | synthetic cases with known answers |
| [`tests/`](tests/) | **53 tests, all passing** | — |
| [`tools/`](tools/) | One script per analysis; each regenerates the figures it reports (see §6b) | — |

---

## 3. What we found

### 3.1 The turnover result did not reproduce

| 2020 | Reference | **Ours** |
|---|---|---|
| MVO turnover (Δp_w) | 0.65–0.66 (digitised) | **0.325** |
| DRL turnover (Δp_w) | 0.35 (digitised) | **0.951** |
| Ratio MVO / DRL | **≈ 1.89** | **0.342**, 95% CI [0.260, 0.494] (paired block bootstrap over days, 20-day blocks) |

The direction is reversed. Our agent trades more than MVO in **every** test year, and its
turnover averages about **3.3×** the reference's DRL values (range 2.4–4.4× by year):

| Year | MVO Δp_w | DRL Δp_w | DRL Sharpe | MVO Sharpe |
|---|---|---|---|---|
| 2012 | 0.343 | 0.837 | 0.18 | 0.89 |
| 2013 | 0.362 | 1.107 | −0.22 | 1.55 |
| 2014 | 0.248 | 1.086 | 0.55 | 0.85 |
| 2015 | 0.379 | 1.049 | −1.11 | −0.28 |
| 2016 | 0.283 | 1.086 | 1.33 | 1.43 |
| 2017 | 0.203 | 0.648 | 0.21 | 1.46 |
| 2018 | 0.312 | 1.036 | −1.41 | −1.13 |
| 2019 | 0.327 | 1.071 | −0.15 | 1.44 |
| **2020** | **0.325** | **0.951** | −0.26 | 0.05 |
| 2021 | 0.277 | 1.010 | 0.76 | 1.15 |

Outside 2020, our MVO turnover (0.20–0.38, mean 0.30) is at a similar level to the
reference's (0.25–0.46, mean 0.34). Together with the exact environment checks in §2, this
suggests the MVO side is broadly faithful and the divergence is in the agent. Note that our
MVO shows **no 2020 spike** (0.325), where the reference's does (≈ 0.65).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/turnover_by_year-dark.png">
  <img alt="Mean daily turnover by test year, 2012–2021: our DRL around 0.65–1.1, our MVO and both reference series around 0.2–0.4, with the reference MVO spiking to 0.66 in 2020" src="results/figures/turnover_by_year-light.png" width="800">
</picture>

### 3.2 The agent also lost on performance

| Mean over 2012–2021 | DRL | MVO |
|---|---|---|
| Sharpe ratio | **−0.010** | **0.742** |
| Annual return (mean of per-year returns) | −0.8% | 7.6% |
| Years where DRL had the smaller drawdown | 4 / 10 | — |

The paired Sharpe gap (DRL − MVO), over the 10 test years, is −0.752, 95% CI [−1.177, −0.327].
The interval excludes zero: in our run MVO is better. (The reference reports DRL 1.17 vs
MVO 0.68.)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/sharpe_by_year-dark.png">
  <img alt="Sharpe ratio by test year for our DRL and MVO; MVO is higher in every year" src="results/figures/sharpe_by_year-light.png" width="800">
</picture>

### 3.3 What the agent was actually doing: saturated and in cash

The agent wasn't "stable". In the 2020 test year it had collapsed into corner solutions:

- the policy's raw (pre-clip) actions reached **33.6** against a ±10 clipping bound. **19.0%**
  of action values were pinned at the bound in the 19 Feb–23 Mar 2020 crash window, and 14.2%
  in the rest of 2020;
- in that crash window the agents allocated **81.8%** to cash on average (31.7% for the rest of
  2020), consistently across all 5 seeds (79.8–83.1%). For comparison, an untrained agent
  allocates 8.3%. Tracing one crash day (16 Mar 2020) line by line, 99.4% of the cash came
  from the policy's explicit cash output and 0.6% from rounding to whole shares.

Because Δp_w ignores cash, a portfolio that is mostly cash *looks* stable on this metric even
when it isn't doing anything useful.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/cash_2020-dark.png">
  <img alt="Daily cash share of the DRL agent in 2020, averaged over 5 seeds: near 100% through the crash window, then swinging between 0% and 100% for the rest of the year; an untrained agent holds 8.3%" src="results/figures/cash_2020-light.png" width="800">
</picture>

### 3.4 Why: the reward function pays for holding cash

The differential Sharpe ratio, in the form specified (starting moments `A₀ = B₀ = 0`,
`η ≈ 1/252`), has four problems. We derived each and checked it numerically on this data
([`tools/audit_reward.py`](tools/audit_reward.py),
[`tools/verify_readme_numbers.py`](tools/verify_readme_numbers.py)):

1. **Undefined on the first step.** The starting values make the first reward `0/0`.
2. **Unbounded.** The reward scales with `(variance estimate)^(−3/2)` and has no floor. In one
   2020 test rollout (seed 0, its first rewarded step) a single reward was **191,374**, where
   the median step is 0.65–1.0 in magnitude.
3. **Cash is rewarded after losses.** With a zero return, the reward equals
   `−½·A·B / (B − A²)^{3/2}`, so its sign is the opposite of the running mean return `A`.
   After any losing stretch, holding cash earns a **positive** reward. Along an equal-weight
   portfolio's 2020 returns this held on **88 of 252 days (35%)**.
4. **All-cash beats equal-weight in 4 of 16 years** on this data (2006, 2010, 2016, 2018).
   All-cash scores exactly 0 while an equal-weight portfolio scores negative.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/reward_by_year-dark.png">
  <img alt="Total reward per calendar year for an equal-weight portfolio, 2006–2021; it is negative, so below all-cash, in 2006, 2010, 2016 and 2018" src="results/figures/reward_by_year-light.png" width="800">
</picture>

**The reward pays for exactly the behaviour we observed.** Moving to cash after losses is
directly rewarded, and huge single-step rewards are available when the variance estimate is
small. This is our best explanation of the agent's behaviour, but it is **not proven by
intervention**. The fixes we tried (§3.5) address problems 1 and 2, and none removes
problem 3. The agent is also not a perfect optimiser of this reward out of sample: in 2013
it collected *less* reward than an equal-weight portfolio.

### 3.5 Things we tried that didn't fix it

Each idea was tested with the cheapest check that could rule it out:

| Idea | Check | Result | Cost |
|---|---|---|---|
| Our MVO fallback rule (min-variance when no asset has a positive expected return; 14.6% of 2020 days) hides MVO's crisis turnover | Set every one of the 41 fallback-involved days to the *maximum possible* turnover, 2.0 | Upper bound 0.582, still below the reference's ≈ 0.65: **can't be the cause** | seconds |
| We measure turnover differently (e.g. one-way vs two-way, a factor of 2) | Re-read the definition and re-digitised the reference figure | Definition matches ours verbatim (two-way, cash excluded, range [0, 2]), and doubling doesn't fit either series: **ruled out** | seconds |
| The asymmetry appears inside the crash itself | Labelled crisis days by a fixed rule (trailing 60-day volatility above its 2014–2018 median) | Ratio 0.397. Across plausible windows it ranges 0.34–3.5 depending on dates: **not a robust effect** | seconds |
| A warm-up period or variance floor on the reward fixes the agent | 5 variants × 5 seeds on 2020 | **0 of 5** restored healthy behaviour. Best: 30% cash vs the 8% of an untrained agent | 7.2 h |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/fallback_bound-dark.png">
  <img alt="MVO 2020 turnover: observed 0.325, fallback days at normal rate 0.351, at maximum 0.582, reference 0.660" src="results/figures/fallback_bound-light.png" width="800">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/crisis_windows-dark.png">
  <img alt="MVO-to-DRL turnover ratio for six 2020 windows: 0.34 annual, 0.40 by the fixed volatility rule, 1.17, 1.40 and 3.50 for short March windows, 0.42 for Feb–Apr; the reference annual value is 1.89" src="results/figures/crisis_windows-light.png" width="800">
</picture>

The warm-up helped a little: cash fell 52% → 44% → 34% → 30% as warm-up grew (1, 5, 60, 252
steps). But saturation got *worse* than with no warm-up (2.2% vs 0.15% of actions at the
bound), and no variant reached the pre-set health threshold (cash below 25%; best was 30%). We stopped
there, as planned in advance.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/pilot_cash-dark.png">
  <img alt="Mean 2020 cash share for five reward variants, from 51.8% down to 30.2%, all above the 24.9% health threshold" src="results/figures/pilot_cash-light.png" width="800">
</picture>

---

## 4. What we learnt

1. **Check the reward before trusting the behaviour.** Every behavioural measurement of this
   agent (turnover, concentration, what it holds) is confounded with the reward function.
   Auditing the objective took minutes and gave the best explanation we have. We did it last,
   when it should have come first.
2. **"Stable" can be an artefact of the metric.** A turnover measure that excludes cash rewards
   an agent for leaving the market. Always look at what the portfolio actually holds.
3. **Bound a hypothesis before spending compute on it.** Three of the four candidate
   explanations were ruled out in seconds, by arithmetic on existing results or by re-reading
   the specification. Two proposed training runs of about 14 hours each were never needed.
4. **Sharpe ratios are noisy.** Over 10 years of daily data the standard error of an annualised
   Sharpe is about **±0.32** (Monte Carlo 0.319; analytic approximation 0.317). For two strategies
   with return correlation 0.9, the gap needs to be about **0.40** to be detected with 80% power
   (about 0.28 at correlation 0.95). Turnover, a daily series, is a far more powerful thing to
   compare.
5. **Unspecified details matter.** Several implementation choices aren't fixed by the
   reference (§6). Any of them could explain why our agent behaves differently, so this
   analysis doesn't show the reference result is wrong. It shows the result doesn't come out
   of the specification alone.
6. **Compute estimates need measuring.** We first assumed the environment would be the
   bottleneck. In fact PPO's gradient updates take about **64%** of the time and raw environment
   stepping about 8%, and the full run took **18.8 h**, not the 2 h first estimated.

### Things we got wrong along the way (and caught)

- We nearly declared the environment broken because of a bug in our own test harness.
- One "finding" (a first-step reward exploit) came from one window. Across all 50 agents the
  median share of reward from the first rewarded step is 1.9%, and only 2 of 50 exceed 50%
  (window 8 median: 47.8%), so it wasn't general.
- A turnover reversal in March 2020 looked interesting, but it only held for hand-picked dates
  and was dropped.
- One trained-vs-untrained comparison ("training made it worse than random") was dropped,
  because it was measuring the broken reward, not the learning.

---

## 5. Compute

| | |
|---|---|
| Machine | Intel i5-8500 (6 cores), 8 GB RAM, **no GPU** |
| Full run | 50 agents, 375 M environment steps: **18.8 h** |
| Reward pilot | 25 agents: **7.2 h** |
| Parallelism | at most 5 agents at once, because each window starts from the previous window's best agent |
| Where the time goes | PPO optimiser ~64%, rollout collection ~29%, raw env stepping ~8% (one agent, measured while another job was using the machine) |

---

## 6. Choices we had to make

These details aren't fixed by the reference specification, so the choice is ours:

| Detail | Our choice | Why it matters |
|---|---|---|
| Sector series | Sector **indices**, with `^GSPE` for Energy (`^SP500-10` returned HTTP 404 from Yahoo when the data was built, Aug 2026) | ETFs don't cover Real Estate and Telecom back to 2006 |
| Action clipping bound | ±10 | Sets how concentrated the agent can get (±1 would cap any weight at 40%) |
| The undefined first reward | Set it to 0 while still updating the moments (then tested 4 warm-ups and a floor) | Problem 1 in §3.4 |
| Combining the 5 seeds | Average their weights (averaging turnovers reported too) | Didn't change the result: 0.342 vs 0.328 |
| MVO when no asset has a positive expected return | Fall back to minimum variance | Ruled out as a cause (§3.5) |
| Returns for MVO | Simple returns | Portfolio returns only add up across assets in simple form |

---

## 6b. Where every number comes from

Each figure in this README is regenerated by a script in this repo, from the saved backtest
artifacts. None is hand-typed from memory.

| Figures | Script → output |
|---|---|
| §3.1–3.2 turnover, ratio and CI, Sharpe, returns, drawdowns, seed-convention check | `tools/gate_repro.py` → `results/tables/g_repro_main.json` |
| Reference values (digitised) | `tools/extract_paper_targets.py` → `results/tables/paper_targets.json` (needs the reference PDF) |
| §3.1 DRL ≈ 3.3× reference; §3.5 definition / factor-of-2 check | `tools/redigitize_dpw.py` (needs the reference PDF) |
| §3.3 saturation; §3.5 fallback bound and crisis windows | `tools/four_checks.py` |
| §3.3 untrained-agent cash, one-day cash trace; §2 buy-and-hold check | `tools/null_controls.py` |
| §3.4 sign result, the 35% of 2020 | `tools/audit_reward.py` |
| §2 env checks; §3.3 cash by seed; §3.4 the 191,374 reward, 4-of-16 years; §3.1 MVO ranges; first-step reward shares | `tools/verify_readme_numbers.py` |
| §3.5 pilot table | `tools/pilot_a6.py` → `results/tables/pilot_a6.json` |
| §4 Sharpe standard error and detectable gap | `tools/verify_reward_and_power.py` → `results/tables/reward_and_power_checks.json` |
| §5 timing | `results/tables/throughput.json`, `results/tables/throughput_clean.json` |
| Charts in this README | `tools/export_visual_data.py` → `results/figures/data/*.json`, then `tools/make_readme_figures.py` → `results/figures/*.png` |

---

## 7. Repository layout

```
README.md               this file

data/raw, processed/    Yahoo series + provenance files
src/                    data, env, mvo, agent, backtest, metrics
tests/                  53 tests
tools/                  analysis scripts
results/
  tables/               result files (g_repro_main.json, pilot_a6.json, …)
  figures/              README charts (light and dark) and the data behind them
  backtests/main/       per-year test outputs + run provenance
  checkpoints/          trained agents (50 main-run + pilot)
  logs/                 run logs
```

## 8. Running it

```bash
python3.11 -m venv .venv && .venv/bin/pip install stable-baselines3 torch numpy pandas \
    scipy scikit-learn yfinance pypdf pillow matplotlib markdown pytest
.venv/bin/python -m pytest -q                       # 53 tests

# full backtest, ~19 h on 6 cores
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 .venv/bin/python src/backtest.py --jobs 5 --tag main

.venv/bin/python tools/gate_repro.py                # turnover + performance comparison
.venv/bin/python tools/audit_reward.py              # the reward-function analysis (§3.4)
.venv/bin/python tools/four_checks.py               # saturation, fallback bound, crisis window
.venv/bin/python tools/null_controls.py             # env vs ground truth, null policies, cash trace
.venv/bin/python tools/verify_readme_numbers.py     # remaining README figures (~1 min)
.venv/bin/python tools/pilot_a6.py                  # reward warm-up pilot, ~7 h
.venv/bin/python tools/export_visual_data.py        # chart data → results/figures/data/
.venv/bin/python tools/make_readme_figures.py       # README charts → results/figures/*.png
```

## 9. Possible next steps

- **Train with a fixed reward** (bounded, no payment for cash) and see whether a healthy agent
  shows any turnover advantage over MVO at all. This is also the intervention that would
  confirm or refute the reward as the cause (§3.4).
- **Then run the original second-stage questions** on that agent: input-noise sensitivity,
  factor exposures, and horizon effects.
- **Count cash in the turnover metric**, or report cash weight beside it, so that leaving the
  market can't look like stability.
