#!/usr/bin/env python
"""
Market-replay portfolio environment (Sood et al. 2023, sections 4.1-4.5).

Performance is a design constraint. The full replication is 375M environment steps,
and a pandas-in-the-loop env (~500 steps/s/core) would take ~35 h for stepping alone.
(Measured later: this precomputed env runs ~51k steps/s and is only ~7% of training
wall-clock; the PPO optimiser dominates.) So:

  * every array the env reads is precomputed once, before the first step;
  * the lookback windows are a strided VIEW (np.lib.stride_tricks), not a copy, so
    the env adds no memory beyond the panel itself;
  * `step()` is pure indexing and arithmetic -- no pandas, no allocation in the hot
    path beyond one small observation buffer that is reused in place.

Mechanics, verbatim from the paper (section 4.5):
    port_val_t = sum_i P_{i,t} * shares_{i,t-1} + c_{t-1}
  then "it rebalances the portfolio weights w_i to w_i_reb by multiplying w_i with the
  current portfolio value, rounding down the number of shares and converting the
  remaining shares into cash."

Observation (section 4.2) is an [(n+1) x T] matrix:
    row i < n : [ w_i, r_{i,t-1}, ..., r_{i,t-T+1} ]
    row n     : [ w_cash, vol20, vol20/vol60, VIX, 0, ... ]
The paper prints the last row as "w_c  vol20  vol20/vol60  VIX_t ..." and does not say
what fills the remaining T-4 entries; they are zero-padded here (our choice).

Reward is R_t = D_t, the Differential Sharpe Ratio (Moody et al. 1998; verified
numerically in tools/verify_reward_and_power.py). D_1 is 0/0 at the paper's stated
A_0 = B_0 = 0 initialisation; `dsr_warmup` controls how many opening steps are
suppressed while the moments warm up. Default 1 = suppress only the undefined one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.lib.stride_tricks import sliding_window_view

LOOKBACK = 60          # T, paper section 4.2
ETA = 1.0 / 252.0      # DSR time scale, paper section 4.3
INITIAL_CASH = 100_000.0   # paper section 5.4
N_FEATURES = 3         # vol20, vol20/vol60, VIX

# The paper applies softmax to "an agent's continuous actions" and states no bound, but
# SB3 requires a finite Box. The bound is therefore OURS, and it is not
# cosmetic: it caps how concentrated a portfolio the softmax can express. At +/-1 the
# largest reachable weight over 12 outputs is only e/(e + 11/e) = 0.40, which would
# impose a diversification constraint the paper never states. At +/-10 the softmax can
# reach ~1.0, so the bound is effectively non-binding and the action space stays as
# close to "unbounded continuous" as SB3 permits.
ACTION_BOUND = 10.0


# --------------------------------------------------------------------- precompute
@dataclass
class MarketData:
    """Everything the env needs, precomputed once and shared read-only across envs."""

    prices: np.ndarray            # (D, n) adjusted close
    log_returns: np.ndarray       # (D, n)
    features: np.ndarray          # (D, 3) standardised market-regime features
    dates: np.ndarray             # (D,) for reporting only -- never touched in step()
    lookback: int = LOOKBACK
    ret_windows: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        p, r, f = self.prices, self.log_returns, self.features
        if not (p.shape == r.shape and f.shape[0] == p.shape[0]):
            raise ValueError(f"shape mismatch: prices {p.shape}, returns {r.shape}, "
                             f"features {f.shape}")
        if self.lookback < 1 + N_FEATURES:
            raise ValueError(
                f"lookback {self.lookback} too small: the observation's last row is "
                f"[w_cash, vol20, vol20/vol60, VIX, ...] and needs at least "
                f"{1 + N_FEATURES} columns")
        if f.shape[1] != N_FEATURES:
            raise ValueError(f"expected {N_FEATURES} market features, got {f.shape[1]}")
        if np.isnan(p).any() or np.isnan(r).any() or np.isnan(f).any():
            raise ValueError("MarketData contains NaN; clean it in src/data.py")
        if (p <= 0).any():
            raise ValueError("MarketData contains non-positive prices")
        for a in (p, r, f):
            a.setflags(write=False)

        # windows[t - (T-1)][j][k] == log_returns[t-1-k, j], as a VIEW (no copy).
        # sliding_window_view(a, w, axis=0)[i,j,k] == a[i+k, j]; reversing the last
        # axis gives a[i+w-1-k, j], so index i = t-w maps k -> a[t-1-k, j].
        w = self.lookback - 1
        self.ret_windows = sliding_window_view(r, w, axis=0)[..., ::-1]

    @property
    def n_assets(self) -> int:
        return self.prices.shape[1]

    @property
    def n_days(self) -> int:
        return self.prices.shape[0]

    @property
    def first_valid_t(self) -> int:
        """Earliest step index with a full lookback behind it."""
        return self.lookback - 1

    @classmethod
    def from_panel(cls, panel: dict) -> "MarketData":
        return cls(prices=np.ascontiguousarray(panel["prices"], dtype=np.float64),
                   log_returns=np.ascontiguousarray(panel["log_returns"], dtype=np.float64),
                   features=np.ascontiguousarray(panel["features"], dtype=np.float64),
                   dates=np.asarray(panel["dates"]))


def softmax(x: np.ndarray) -> np.ndarray:
    """Paper section 4.1: long-only, fully-invested constraints enforced by softmax."""
    z = x - x.max()
    e = np.exp(z)
    return e / e.sum()


# --------------------------------------------------------------------------- env
class PortfolioEnv(gym.Env):
    """One market-replay episode over [start, end) of the precomputed panel."""

    metadata = {"render_modes": []}

    def __init__(self, market: MarketData, start: int, end: int,
                 initial_cash: float = INITIAL_CASH, dsr_warmup: int = 1,
                 whole_shares: bool = True, dsr_var_floor: float = 0.0,
                 carry_moments: bool = False):
        super().__init__()
        self.md = market
        self.n = market.n_assets
        self.T = market.lookback

        if start < market.first_valid_t:
            raise ValueError(f"start {start} precedes first valid index "
                             f"{market.first_valid_t} (needs a full {self.T}-day lookback)")
        if end > market.n_days - 1:
            raise ValueError(f"end {end} leaves no next-day price for the final step")
        if end <= start:
            raise ValueError(f"empty window: start {start}, end {end}")

        self.start, self.end = int(start), int(end)
        self.initial_cash = float(initial_cash)
        self.dsr_warmup = int(dsr_warmup)
        self.whole_shares = bool(whole_shares)
        # A6 (re-derived 2026-08-15). The EWMA holds weight mass 1-(1-eta)^t; before
        # ~1/eta steps (B - A^2) is dominated by the A_0=B_0=0 initialisation, not by
        # data, and D diverges as the denominator collapses. Two legal regularisations:
        #   dsr_warmup    suppress reward until the estimator has accumulated data
        #   dsr_var_floor bound the denominator from below
        self.dsr_var_floor = float(dsr_var_floor)
        # Carrying (A,B) across episode boundaries makes the warm-up a one-time cost per
        # WINDOW rather than per episode. A and B estimate the strategy's return moments;
        # the episode boundary is an artifact of chunking a fixed price history.
        self.carry_moments = bool(carry_moments)

        self.action_space = spaces.Box(-ACTION_BOUND, ACTION_BOUND,
                                       shape=(self.n + 1,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(self.n + 1, self.T),
                                            dtype=np.float32)

        # reused in place; step() allocates nothing else of consequence
        self._obs = np.zeros((self.n + 1, self.T), dtype=np.float32)
        self._shares = np.zeros(self.n, dtype=np.float64)

        self.t = self.start
        self.cash = self.initial_cash
        self.port_val = self.initial_cash
        self.A = 0.0
        self.B = 0.0
        self._steps_taken = 0

    # -------------------------------------------------------------- observation
    def _write_obs(self) -> np.ndarray:
        """Fill the reusable observation buffer for the current t. Pure indexing."""
        o, n, t = self._obs, self.n, self.t
        pos = self._shares * self.md.prices[t]
        inv = 1.0 / self.port_val if self.port_val > 0.0 else 0.0
        o[:n, 0] = pos * inv
        o[n, 0] = self.cash * inv
        o[:n, 1:] = self.md.ret_windows[t - (self.T - 1)]
        o[n, 1:1 + N_FEATURES] = self.md.features[t]
        return o

    # ------------------------------------------------------------------- reset
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.t = self.start
        self.cash = self.initial_cash
        self.port_val = self.initial_cash
        self._shares[:] = 0.0
        if not self.carry_moments:
            self.A = 0.0
            self.B = 0.0
            self._steps_taken = 0
        return self._write_obs().copy(), {}

    # -------------------------------------------------------------------- step
    def step(self, action: np.ndarray):
        n, t = self.n, self.t
        prices_t = self.md.prices[t]

        # 1. actions -> long-only fully-invested weights over n assets + cash
        w = softmax(np.asarray(action, dtype=np.float64))

        # 2. rebalance at today's prices; whole shares only, remainder to cash
        target = w[:n] * self.port_val
        if self.whole_shares:
            np.floor_divide(target, prices_t, out=self._shares)
        else:
            np.divide(target, prices_t, out=self._shares)
        invested = float(self._shares @ prices_t)
        self.cash = self.port_val - invested

        # 3. advance one trading day and mark to market
        self.t = t + 1
        prev_val = self.port_val
        self.port_val = float(self._shares @ self.md.prices[self.t]) + self.cash

        # 4. reward: differential Sharpe on the realised simple return
        ret = (self.port_val / prev_val) - 1.0 if prev_val > 0.0 else 0.0
        reward = self._dsr_update(ret)

        self._steps_taken += 1
        terminated = False
        truncated = self.t >= self.end
        info = {"portfolio_value": self.port_val, "return": ret,
                "cash": self.cash, "weights": w}
        return self._write_obs().copy(), reward, terminated, truncated, info

    def _dsr_update(self, ret: float) -> float:
        """D_t = [B_{t-1} dA - 0.5 A_{t-1} dB] / (B_{t-1} - A_{t-1}^2)^{3/2}."""
        dA = ret - self.A
        dB = ret * ret - self.B
        var = self.B - self.A * self.A
        if self.dsr_var_floor > 0.0:
            var = max(var, self.dsr_var_floor)
        if self._steps_taken < self.dsr_warmup or var <= 0.0:
            reward = 0.0          # D_1 is 0/0 at the paper's A_0 = B_0 = 0
        else:
            reward = (self.B * dA - 0.5 * self.A * dB) / var ** 1.5
        self.A += ETA * dA
        self.B += ETA * dB
        return float(reward)
