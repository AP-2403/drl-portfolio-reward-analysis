#!/usr/bin/env python
"""
Mean-variance baseline, as Sood et al. implement it (their section 5.3).

CRITICAL, and a corrected error in this project's earlier spec: their MVO solves
**Sharpe maximization**, NOT min-variance-subject-to-a-return-target. The min-variance
program appears in their section 3.1 as background exposition only. They state the
choice twice -- "We choose the Sharpe Ratio as our desired objective function for this
study" (3.1) and "we then optimize for the Sharpe Maximization problem and obtain the
weights at every timestep" (5.3). Building the min-variance form
would be the wrong baseline.

Their specification, verbatim where quoted:
  * 60-day lookback, "same as DRL"
  * "Asset means are simply the sample means over the lookback period"
  * covariance by "the Ledoit-Wolf Shrinkage operator (Ledoit and Wolf 2004)", because
    the sample covariance "has been shown to be subject to estimation error that is
    incompatible with MVO"
  * PSD enforced by "setting negative eigenvalues to 0, and then rebuilding the
    non-compliant matrices"
  * long-only, fully invested; risk-free rate "approximated by 0.0%"

Solution method
---------------
Long-only max-Sharpe is not convex as written, but the standard variable substitution
(Cornuejols and Tutuncu 2006, which the paper cites for exactly this) makes it a convex
QP. With r_f = 0:

    maximize   mu'w / sqrt(w'Sw)   s.t.  w >= 0, sum w = 1
    <=>
    minimize   y'Sy               s.t.  mu'y = 1, y >= 0,     then  w = y / sum(y)

Feasibility requires some mu_i > 0. When every asset's estimated mean is non-positive --
which WILL happen with 60-day sample means in 2008 and 2020 -- no positive-Sharpe
portfolio exists and the program is infeasible. That case falls back to long-only
minimum variance, is counted, and is reported. It is never silent.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

__all__ = ["sample_means", "ledoit_wolf_cov", "enforce_psd", "max_sharpe_weights",
           "min_variance_weights", "mvo_weights", "sharpe_of"]

RISK_FREE = 0.0        # paper: "approximated by 0.0% in recent history"


# ------------------------------------------------------------------- estimation
def sample_means(window: np.ndarray) -> np.ndarray:
    """Plain sample means over the lookback. Verbatim: "simply the sample means"."""
    w = np.asarray(window, dtype=np.float64)
    if w.ndim != 2 or w.shape[0] < 2:
        raise ValueError(f"expected (T, n) window with T >= 2, got {w.shape}")
    return w.mean(axis=0)


def ledoit_wolf_cov(window: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf shrinkage covariance. Returns (cov, shrinkage_coefficient)."""
    w = np.asarray(window, dtype=np.float64)
    if w.ndim != 2 or w.shape[0] < 2:
        raise ValueError(f"expected (T, n) window with T >= 2, got {w.shape}")
    lw = LedoitWolf(assume_centered=False).fit(w)
    return np.asarray(lw.covariance_, dtype=np.float64), float(lw.shrinkage_)


def enforce_psd(cov: np.ndarray) -> tuple[np.ndarray, int]:
    """Clip negative eigenvalues to 0 and rebuild, as the paper describes.

    Returns (psd_cov, n_eigenvalues_clipped). Usually a no-op on Ledoit-Wolf output,
    which is PSD by construction -- but the paper states the step, so it is performed
    and the count is reported rather than assumed to be zero.
    """
    c = np.asarray(cov, dtype=np.float64)
    c = 0.5 * (c + c.T)                       # symmetrise before eigendecomposition
    vals, vecs = np.linalg.eigh(c)
    n_clipped = int((vals < 0).sum())
    if n_clipped:
        vals = np.clip(vals, 0.0, None)
        c = (vecs * vals) @ vecs.T
        c = 0.5 * (c + c.T)
    return c, n_clipped


# -------------------------------------------------------------------- optimizers
def sharpe_of(w: np.ndarray, mu: np.ndarray, cov: np.ndarray,
              risk_free: float = RISK_FREE) -> float:
    """Portfolio Sharpe. Returns -inf for a zero-variance portfolio."""
    var = float(w @ cov @ w)
    if var <= 0.0:
        return -np.inf
    return float((w @ mu - risk_free) / np.sqrt(var))


def min_variance_weights(cov: np.ndarray) -> np.ndarray:
    """Long-only, fully-invested minimum variance. Used only as the A10 fallback."""
    c, _ = enforce_psd(cov)
    n = c.shape[0]
    scale = float(np.mean(np.diag(c))) or 1.0
    cs = c / scale
    res = minimize(lambda w: w @ cs @ w, np.full(n, 1.0 / n), jac=lambda w: 2 * cs @ w,
                   method="SLSQP", bounds=[(0.0, 1.0)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0,
                                 "jac": lambda w: np.ones(n)}],
                   options={"maxiter": 500, "ftol": 1e-12})
    w = np.clip(res.x, 0.0, None)
    return w / w.sum()


def max_sharpe_weights(mu: np.ndarray, cov: np.ndarray,
                       risk_free: float = RISK_FREE) -> tuple[np.ndarray, dict]:
    """Long-only, fully-invested maximum-Sharpe weights via the convex substitution.

    Returns (weights, info). info["fallback"] is None on the normal path, or
    "min_variance" when no asset has an excess mean above the risk-free rate.
    """
    mu = np.asarray(mu, dtype=np.float64).ravel()
    cov, n_clipped = enforce_psd(cov)
    n = mu.size
    if cov.shape != (n, n):
        raise ValueError(f"mu has {n} assets but cov is {cov.shape}")

    excess = mu - risk_free
    if not np.any(excess > 0):
        # No long-only portfolio can achieve a positive Sharpe. Infeasible, not an error.
        w = min_variance_weights(cov)
        return w, {"fallback": "min_variance", "eigenvalues_clipped": n_clipped,
                   "sharpe": sharpe_of(w, mu, cov, risk_free), "success": True,
                   "reason": "no asset had an estimated mean above the risk-free rate"}

    # Rescale for conditioning. Scaling mu by a scales y by a, and scaling cov by b
    # scales the objective by b; the argmin -- and therefore w = y/sum(y) -- is
    # unchanged by either. Verified in tests/test_mvo.py.
    #
    # Scale by the largest POSITIVE excess, not by max|excess|. Real 60-day windows are
    # routinely dominated by a large negative mean; scaling by that leaves the binding
    # positive entry at ~0.05, forcing y ~ 20 and an objective ~1e2, on which SLSQP
    # stalls with "positive directional derivative for linesearch". Scaling by the
    # positive maximum keeps the constraint row O(1) and y O(1).
    a = float(np.max(excess[excess > 0]))
    b = float(np.mean(np.diag(cov))) or 1.0
    e_s, c_s = excess / a, cov / b

    cons = [{"type": "eq", "fun": lambda y: e_s @ y - 1.0, "jac": lambda y: e_s}]
    bounds = [(0.0, None)] * n

    starts = []
    j = int(np.argmax(e_s))
    y0 = np.zeros(n); y0[j] = 1.0 / e_s[j]          # feasible vertex
    starts.append(y0)
    pos = e_s > 0                                    # spread across all positive-mean assets
    if pos.sum() > 1:
        y1 = np.zeros(n)
        y1[pos] = 1.0 / (e_s[pos] * pos.sum())
        starts.append(y1)

    # Accept a candidate on VERIFIED FEASIBILITY, not on the solver's status flag.
    # SLSQP reports failure on a line-search stall even when it has already landed on a
    # feasible optimum, so trusting `res.success` discards good answers; trusting it
    # blindly the other way would accept infeasible ones. Feasibility is checked here.
    best, best_obj = None, np.inf
    for y_init in starts:
        res = minimize(lambda y: y @ c_s @ y, y_init, jac=lambda y: 2 * c_s @ y,
                       method="SLSQP", bounds=bounds, constraints=cons,
                       options={"maxiter": 1000, "ftol": 1e-12})
        y = np.clip(res.x, 0.0, None)
        feasible = (np.isfinite(res.fun) and y.sum() > 0
                    and abs(float(e_s @ res.x) - 1.0) < 1e-8
                    and res.x.min() > -1e-10)
        if feasible and float(res.fun) < best_obj:
            best, best_obj = y, float(res.fun)

    if best is None:
        raise RuntimeError(
            "max-Sharpe QP produced no feasible point from any start; refusing to "
            "return unverified weights. Inspect mu/cov rather than accepting a "
            "fallback silently.")

    w = np.clip(best / best.sum(), 0.0, None)
    w /= w.sum()

    # Guaranteed floor: the optimum cannot be worse than the best single-asset
    # portfolio, which is always feasible. If the solver ever underperforms a vertex,
    # take the vertex -- so a solver wobble can degrade precision but never quality.
    best_w, best_s = w, sharpe_of(w, mu, cov, risk_free)
    for i in np.flatnonzero(excess > 0):
        v = np.zeros(n); v[i] = 1.0
        s = sharpe_of(v, mu, cov, risk_free)
        if s > best_s:
            best_w, best_s = v, s

    return best_w, {"fallback": None, "eigenvalues_clipped": n_clipped,
                    "sharpe": best_s, "success": True, "reason": None,
                    "used_vertex": best_w is not w}


# ------------------------------------------------------------------- entry point
def mvo_weights(window: np.ndarray, risk_free: float = RISK_FREE) -> tuple[np.ndarray, dict]:
    """Full pipeline on one lookback window of asset returns: (T, n) -> weights.

    `window` must be SIMPLE returns (our choice; unspecified in the reference): mean-variance optimisation is
    defined on simple returns, because a portfolio's simple return is the weighted
    average of its constituents' simple returns, whereas log returns are not additive
    across assets.
    """
    mu = sample_means(window)
    cov, shrinkage = ledoit_wolf_cov(window)
    w, info = max_sharpe_weights(mu, cov, risk_free)
    info["shrinkage"] = shrinkage
    info["mu"] = mu
    return w, info
