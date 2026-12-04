"""
Environment accounting tests.

The first test is the gate: a 3-asset, 3-step episode worked out BY HAND, with every
share count, cash balance and portfolio value written down independently of the code.
Nothing may be built on this environment until it passes.

Worked example (prices chosen so no division lands near an integer boundary, so the
floor() results cannot flip under floating-point noise):

  prices      t=3          t=4          t=5          t=6
  asset A     11           12           13           14
  asset B     23           22           21           20
  asset C     37           40           38           39

  (t=0..2 are lookback padding and are never traded. LOOKBACK=4 here, the smallest
  value the observation layout permits, since its last row is
  [w_cash, vol20, vol20/vol60, VIX].)

  STEP 1  at t=3, port_val = 1000 (all cash), w = [.50, .30, .15 | cash .05]
      targets      500        300        150
      shares    floor(500/11)=45   floor(300/23)=13   floor(150/37)=4
      invested  45*11=495  + 13*23=299  + 4*37=148   = 942
      cash      1000 - 942 = 58          <- flooring remainder joins cash, not the .05
      mark at t=4: 45*12 + 13*22 + 4*40 + 58 = 540+286+160+58 = 1044
      R_0 = 1044/1000 - 1 = 0.044

  STEP 2  at t=4, port_val = 1044, w = [.25, .25, .25 | cash .25]
      targets      261        261        261
      shares    floor(261/12)=21   floor(261/22)=11   floor(261/40)=6
      invested  252 + 242 + 240 = 734
      cash      1044 - 734 = 310
      mark at t=5: 21*13 + 11*21 + 6*38 + 310 = 273+231+228+310 = 1042
      R_1 = 1042/1044 - 1

  STEP 3  at t=5, port_val = 1042, w = [.60, .10, .10 | cash .20]
      targets      625.2      104.2      104.2
      shares    floor(625.2/13)=48  floor(104.2/21)=4  floor(104.2/38)=2
      invested  624 + 84 + 76 = 784
      cash      1042 - 784 = 258
      mark at t=6: 48*14 + 4*20 + 2*39 + 258 = 672+80+78+258 = 1088
      R_2 = 1088/1042 - 1
      t == end -> truncated
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from env import ETA, MarketData, PortfolioEnv, softmax  # noqa: E402

PRICES = np.array([
    [8.0, 26.0, 34.0],    # t=0  padding, never traded
    [9.0, 25.0, 35.0],    # t=1  padding
    [10.0, 24.0, 36.0],   # t=2  padding
    [11.0, 23.0, 37.0],   # t=3  <- episode starts here
    [12.0, 22.0, 40.0],   # t=4
    [13.0, 21.0, 38.0],   # t=5
    [14.0, 20.0, 39.0],   # t=6  <- episode ends here
])
LOOKBACK = 4
START, END = 3, 6


def _market(prices=PRICES, log_returns=None, features=None, lookback=LOOKBACK):
    d, n = prices.shape
    if log_returns is None:
        log_returns = np.zeros_like(prices)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_returns[1:] = np.log(prices[1:] / prices[:-1])
        log_returns = np.nan_to_num(log_returns, nan=0.0, posinf=0.0, neginf=0.0)
    if features is None:
        features = np.zeros((d, 3))
    return MarketData(prices=prices.copy(), log_returns=log_returns.copy(),
                      features=features.copy(), dates=np.arange(d), lookback=lookback)


def _action(weights):
    """softmax(log w) == w exactly, so the test drives the env with known weights."""
    return np.log(np.asarray(weights, dtype=np.float64))


# --------------------------------------------------------------- THE GATE TEST
def test_accounting_matches_hand_computation():
    env = PortfolioEnv(_market(), start=START, end=END, initial_cash=1000.0)
    obs, _ = env.reset()

    # at reset the portfolio is entirely cash
    assert env.port_val == 1000.0
    assert env.cash == 1000.0
    np.testing.assert_array_equal(env._shares, [0.0, 0.0, 0.0])
    np.testing.assert_allclose(obs[:3, 0], [0.0, 0.0, 0.0], atol=0)
    assert obs[3, 0] == pytest.approx(1.0)

    # ---- STEP 1 -------------------------------------------------------------
    obs, reward, term, trunc, info = env.step(_action([0.50, 0.30, 0.15, 0.05]))
    np.testing.assert_array_equal(env._shares, [45.0, 13.0, 4.0])
    assert env.cash == pytest.approx(58.0)
    assert env.port_val == pytest.approx(1044.0)
    assert info["return"] == pytest.approx(1044.0 / 1000.0 - 1.0)
    assert (term, trunc) == (False, False)
    # weights as they ENTER t=3, after whole-share conversion
    np.testing.assert_allclose(obs[:3, 0], np.array([540.0, 286.0, 160.0]) / 1044.0,
                               rtol=1e-6)
    assert obs[3, 0] == pytest.approx(58.0 / 1044.0, rel=1e-6)

    # ---- STEP 2 -------------------------------------------------------------
    obs, reward, term, trunc, info = env.step(_action([0.25, 0.25, 0.25, 0.25]))
    np.testing.assert_array_equal(env._shares, [21.0, 11.0, 6.0])
    assert env.cash == pytest.approx(310.0)
    assert env.port_val == pytest.approx(1042.0)
    assert info["return"] == pytest.approx(1042.0 / 1044.0 - 1.0)
    assert (term, trunc) == (False, False)

    # ---- STEP 3 -------------------------------------------------------------
    obs, reward, term, trunc, info = env.step(_action([0.60, 0.10, 0.10, 0.20]))
    np.testing.assert_array_equal(env._shares, [48.0, 4.0, 2.0])
    assert env.cash == pytest.approx(258.0)
    assert env.port_val == pytest.approx(1088.0)
    assert info["return"] == pytest.approx(1088.0 / 1042.0 - 1.0)
    assert term is False and trunc is True, "episode must end when t reaches `end`"


def test_value_is_conserved_across_rebalancing():
    """Rebalancing moves value between shares and cash; it must never create or destroy."""
    env = PortfolioEnv(_market(), start=START, end=END, initial_cash=1000.0)
    env.reset()
    for w in ([0.50, 0.30, 0.15, 0.05], [0.25, 0.25, 0.25, 0.25], [0.60, 0.10, 0.10, 0.20]):
        before = env.port_val
        t_before = env.t
        env.step(_action(w))
        invested_at_trade = float(env._shares @ env.md.prices[t_before])
        assert invested_at_trade + env.cash == pytest.approx(before, rel=1e-12), \
            "shares bought at t plus leftover cash must equal the pre-trade value"
        assert env.cash >= 0.0, "flooring can never produce negative cash"


def test_whole_shares_never_overspend():
    """Randomised: invested value must never exceed the portfolio, and cash stays >= 0."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        env = PortfolioEnv(_market(), start=START, end=END,
                           initial_cash=float(rng.uniform(500, 50_000)))
        env.reset()
        while True:
            t, value_before_trade = env.t, env.port_val
            _, _, _, trunc, _ = env.step(rng.normal(size=4))
            invested = float(env._shares @ env.md.prices[t])
            assert invested <= value_before_trade + 1e-9, "spent more than the portfolio"
            assert env.cash >= -1e-9, "flooring produced negative cash"
            assert np.all(env._shares == np.floor(env._shares)), "fractional shares"
            if trunc:
                break


# ------------------------------------------------------------------ observation
def test_observation_layout_and_return_window_ordering():
    """obs[:n, 1:] must be [r_{t-1}, r_{t-2}, ...] -- most recent FIRST."""
    d, n, T = 8, 3, 4
    prices = np.full((d, n), 10.0)
    # marker values: log_returns[day, asset] = day + asset/100, all distinct
    lr = np.array([[day + a / 100.0 for a in range(n)] for day in range(d)])
    feats = np.array([[100.0 + day, 200.0 + day, 300.0 + day] for day in range(d)])
    env = PortfolioEnv(_market(prices, lr, feats, lookback=T), start=T - 1, end=d - 1,
                       initial_cash=1000.0)
    obs, _ = env.reset()

    assert obs.shape == (n + 1, T)
    t = T - 1
    for a in range(n):
        for k in range(T - 1):
            assert obs[a, 1 + k] == pytest.approx(lr[t - 1 - k, a]), \
                f"asset {a} slot {k} should hold r_(t-{k+1})"
    # last row: cash weight, then the three market features, then zero padding
    np.testing.assert_allclose(obs[n, 1:4], feats[t], rtol=1e-6)
    np.testing.assert_array_equal(obs[n, 4:], np.zeros(T - 4) if T > 4 else np.array([]))

    # the window must track t as the episode advances
    obs, *_ = env.step(np.zeros(n + 1))
    t = T
    for a in range(n):
        for k in range(T - 1):
            assert obs[a, 1 + k] == pytest.approx(lr[t - 1 - k, a])
    np.testing.assert_allclose(obs[n, 1:4], feats[t], rtol=1e-6)


def test_return_windows_are_a_view_not_a_copy():
    """The lookback windows must add no memory -- 375M steps depend on it."""
    md = _market()
    assert md.ret_windows.base is not None, "ret_windows should be a strided view"


def test_observations_are_independent_copies():
    """A returned observation must not mutate when the env steps again."""
    env = PortfolioEnv(_market(), start=START, end=END, initial_cash=1000.0)
    obs0, _ = env.reset()
    snapshot = obs0.copy()
    env.step(_action([0.5, 0.3, 0.15, 0.05]))
    np.testing.assert_array_equal(obs0, snapshot)


# ---------------------------------------------------------------------- weights
def test_softmax_enforces_long_only_fully_invested():
    rng = np.random.default_rng(1)
    for _ in range(1000):
        w = softmax(rng.normal(scale=10.0, size=12))
        assert w.sum() == pytest.approx(1.0)
        assert (w >= 0.0).all()
    assert np.isfinite(softmax(np.array([1e4, -1e4, 0.0]))).all(), "must not overflow"


# ------------------------------------------------------------------------ reward
def test_dsr_matches_independent_reference():
    """Reward must equal a straightforward reference DSR implementation."""
    env = PortfolioEnv(_market(), start=START, end=END, initial_cash=1000.0)
    env.reset()
    rng = np.random.default_rng(2)

    A = B = 0.0
    step_i = 0
    while True:
        _, reward, _, trunc, info = env.step(rng.normal(size=4))
        r = info["return"]
        var = B - A * A
        expected = 0.0 if (step_i < env.dsr_warmup or var <= 0.0) else \
            (B * (r - A) - 0.5 * A * (r * r - B)) / var ** 1.5
        assert reward == pytest.approx(expected, rel=1e-12, abs=1e-15)
        A += ETA * (r - A)
        B += ETA * (r * r - B)
        step_i += 1
        if trunc:
            break


def test_first_reward_suppressed_because_D1_is_undefined():
    """A_0 = B_0 = 0 makes D_1 exactly 0/0; the env must not emit NaN or inf."""
    env = PortfolioEnv(_market(), start=START, end=END, initial_cash=1000.0)
    env.reset()
    _, reward, *_ = env.step(_action([0.50, 0.30, 0.15, 0.05]))
    assert reward == 0.0
    assert np.isfinite(reward)


def test_reset_clears_dsr_moments():
    """(A, B) are per-episode state; leaking them across episodes would corrupt reward."""
    env = PortfolioEnv(_market(), start=START, end=END, initial_cash=1000.0)
    env.reset()
    for _ in range(3):
        env.step(_action([0.5, 0.3, 0.15, 0.05]))
    assert env.A != 0.0 and env.B != 0.0
    env.reset()
    assert env.A == 0.0 and env.B == 0.0
    assert env.port_val == 1000.0 and env.cash == 1000.0


# ------------------------------------------------------------------- guardrails
def test_rejects_windows_without_full_lookback():
    md = _market()
    with pytest.raises(ValueError, match="precedes first valid index"):
        PortfolioEnv(md, start=md.first_valid_t - 1, end=5)


def test_rejects_end_without_next_day_price():
    md = _market()
    with pytest.raises(ValueError, match="no next-day price"):
        PortfolioEnv(md, start=START, end=md.n_days)


def test_rejects_nan_and_nonpositive_prices():
    bad = PRICES.copy()
    bad[3, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        _market(bad)
    bad = PRICES.copy()
    bad[3, 1] = 0.0
    with pytest.raises(ValueError, match="non-positive"):
        _market(bad)


def test_market_arrays_are_read_only():
    """Shared across envs -- an accidental write would corrupt every other env."""
    md = _market()
    with pytest.raises(ValueError):
        md.prices[0, 0] = 1.0
