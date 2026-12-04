"""
MVO verification.

The gate test is `test_two_asset_hand_solved`: a 2-asset max-Sharpe problem solved
analytically on paper, with the optimum and its Sharpe both known in closed form.
Nothing may depend on src/mvo.py until it reproduces that.

HAND SOLUTION
-------------
    mu = [0.10, 0.05],  Sigma = diag(0.04, 0.01),  r_f = 0,  w >= 0, sum w = 1

Write w = [w, 1-w]. Then
    numerator   mu'w = 0.05 + 0.05w
    variance    w'Sw = 0.04w^2 + 0.01(1-w)^2 = 0.05w^2 - 0.02w + 0.01

Maximising the square of the ratio, with N = 0.0025(1+w)^2 and D = 0.05w^2-0.02w+0.01:
    N' = 0.005(1+w),   D' = 0.1w - 0.02
    N'D - ND' = 0
    =>  2(0.05w^2 - 0.02w + 0.01) - (1+w)(0.1w - 0.02) = 0
    =>  0.1w^2 - 0.04w + 0.02 - (0.1w^2 + 0.08w - 0.02) = 0
    =>  -0.12w + 0.04 = 0
    =>  w = 1/3

    w* = [1/3, 2/3]
    mu'w* = 0.10/3 + 0.05*2/3 = 1/15 = 0.0666667
    var   = 0.04/9 + 0.01*4/9 = 0.008888...,  sd = 0.0942809
    Sharpe* = (1/15) / 0.0942809 = 0.7071068 = 1/sqrt(2)

Cross-check: the constraint is inactive here, so the tangency formula must agree --
Sigma^-1 mu = [2.5, 5], normalised = [1/3, 2/3]. It does.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mvo import (enforce_psd, ledoit_wolf_cov, max_sharpe_weights,  # noqa: E402
                 min_variance_weights, mvo_weights, sample_means, sharpe_of)


def _grid_best(mu, cov, n_grid=200_001):
    """Brute-force optimum on the 2-asset simplex -- independent ground truth."""
    ws = np.linspace(0.0, 1.0, n_grid)
    best_w, best_s = None, -np.inf
    for a in ws:
        w = np.array([a, 1.0 - a])
        s = sharpe_of(w, mu, cov)
        if s > best_s:
            best_w, best_s = w, s
    return best_w, best_s


# ------------------------------------------------------------------- THE GATE
def test_two_asset_hand_solved():
    mu = np.array([0.10, 0.05])
    cov = np.diag([0.04, 0.01])

    w, info = max_sharpe_weights(mu, cov)

    np.testing.assert_allclose(w, [1.0 / 3.0, 2.0 / 3.0], atol=1e-6)
    assert info["sharpe"] == pytest.approx(1.0 / np.sqrt(2.0), abs=1e-8)
    assert info["fallback"] is None
    assert w.sum() == pytest.approx(1.0)
    assert (w >= 0).all()

    # and it must agree with the unconstrained tangency formula, the constraint
    # being inactive at this optimum
    tang = np.linalg.solve(cov, mu)
    np.testing.assert_allclose(w, tang / tang.sum(), atol=1e-6)


def test_two_asset_hand_solved_matches_brute_force():
    mu = np.array([0.10, 0.05])
    cov = np.diag([0.04, 0.01])
    w, info = max_sharpe_weights(mu, cov)
    gw, gs = _grid_best(mu, cov)
    np.testing.assert_allclose(w, gw, atol=1e-4)
    assert info["sharpe"] >= gs - 1e-9, "solver must not be beaten by a grid search"


def test_two_asset_with_active_long_only_constraint():
    """Negative-mean asset: the unconstrained tangency shorts it, long-only cannot."""
    mu = np.array([0.10, -0.02])
    cov = np.array([[0.04, 0.0], [0.0, 0.01]])
    tang = np.linalg.solve(cov, mu)
    assert (tang / tang.sum() < 0).any(), "test premise: tangency is not long-only"

    w, info = max_sharpe_weights(mu, cov)
    gw, gs = _grid_best(mu, cov)
    np.testing.assert_allclose(w, gw, atol=1e-4)
    assert info["sharpe"] >= gs - 1e-9
    assert (w >= -1e-12).all() and w.sum() == pytest.approx(1.0)


def test_correlated_three_asset_matches_dense_search():
    rng = np.random.default_rng(0)
    for _ in range(25):
        mu = rng.normal(0.02, 0.05, 3)
        if not (mu > 0).any():
            continue
        a = rng.normal(size=(3, 3))
        cov = a @ a.T / 10.0 + np.eye(3) * 0.01
        w, info = max_sharpe_weights(mu, cov)
        # dense simplex search
        best_s = -np.inf
        g = np.linspace(0, 1, 301)
        for x in g:
            for y in g:
                if x + y > 1.0:
                    continue
                cand = np.array([x, y, 1.0 - x - y])
                best_s = max(best_s, sharpe_of(cand, mu, cov))
        assert info["sharpe"] >= best_s - 1e-6, \
            f"solver Sharpe {info['sharpe']:.6f} below grid best {best_s:.6f}"


# --------------------------------------------------------------- scale invariance
def test_weights_are_invariant_to_rescaling_mu_and_cov():
    """The internal conditioning rescale must not move the optimum (mvo.py comment)."""
    rng = np.random.default_rng(1)
    mu = np.abs(rng.normal(0.01, 0.01, 5)) + 1e-4
    a = rng.normal(size=(5, 5))
    cov = a @ a.T / 100.0 + np.eye(5) * 1e-4
    w0, _ = max_sharpe_weights(mu, cov)
    for fm, fc in ((10.0, 1.0), (1.0, 1000.0), (0.01, 0.001)):
        w1, _ = max_sharpe_weights(mu * fm, cov * fc)
        np.testing.assert_allclose(w0, w1, atol=1e-5)


# ------------------------------------------------------------------- degenerate
def test_all_negative_means_falls_back_and_says_so():
    """Will happen with 60-day windows in 2008/2020. Must be explicit, never silent."""
    mu = np.array([-0.01, -0.02, -0.005])
    cov = np.diag([0.04, 0.01, 0.02])
    w, info = max_sharpe_weights(mu, cov)
    assert info["fallback"] == "min_variance"
    assert info["reason"] and "risk-free" in info["reason"]
    assert w.sum() == pytest.approx(1.0) and (w >= 0).all()
    # min-variance on a diagonal cov puts most weight on the lowest-variance asset
    assert int(np.argmax(w)) == 1


def test_min_variance_matches_closed_form_for_diagonal_cov():
    """Diagonal, interior optimum: w_i proportional to 1/sigma_i^2."""
    cov = np.diag([0.04, 0.01, 0.02])
    w = min_variance_weights(cov)
    inv = 1.0 / np.diag(cov)
    np.testing.assert_allclose(w, inv / inv.sum(), atol=1e-5)


# -------------------------------------------------------------------------- PSD
def test_enforce_psd_clips_negative_eigenvalues_and_counts_them():
    base = np.array([[1.0, 0.9], [0.9, 1.0]])
    vals, vecs = np.linalg.eigh(base)
    vals[0] = -0.5                                   # inject a negative eigenvalue
    bad = (vecs * vals) @ vecs.T
    assert np.linalg.eigvalsh(bad).min() < 0
    fixed, n = enforce_psd(bad)
    assert n == 1
    assert np.linalg.eigvalsh(fixed).min() >= -1e-12
    np.testing.assert_allclose(fixed, fixed.T, atol=1e-12)


def test_enforce_psd_is_a_noop_on_ledoit_wolf_output():
    rng = np.random.default_rng(2)
    cov, _ = ledoit_wolf_cov(rng.normal(0, 0.01, size=(60, 11)))
    _, n = enforce_psd(cov)
    assert n == 0, "Ledoit-Wolf output is PSD by construction"


# ------------------------------------------------------------------- estimation
def test_sample_means_are_plain_means():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(60, 11))
    np.testing.assert_allclose(sample_means(x), x.mean(axis=0), atol=1e-15)


def test_ledoit_wolf_shrinks_toward_a_scaled_identity():
    """Shrinkage must be in [0,1] and pull off-diagonals toward zero."""
    rng = np.random.default_rng(4)
    x = rng.normal(0, 0.01, size=(60, 11))
    cov, shrink = ledoit_wolf_cov(x)
    assert 0.0 <= shrink <= 1.0
    sample = np.cov(x, rowvar=False, bias=True)
    off = ~np.eye(11, dtype=bool)
    assert np.abs(cov[off]).mean() < np.abs(sample[off]).mean(), \
        "shrunk off-diagonals should be smaller in magnitude than the sample's"


def test_pipeline_end_to_end_on_a_window():
    rng = np.random.default_rng(5)
    window = rng.normal(0.0005, 0.01, size=(60, 11))
    w, info = mvo_weights(window)
    assert w.shape == (11,)
    assert w.sum() == pytest.approx(1.0) and (w >= 0).all()
    assert 0.0 <= info["shrinkage"] <= 1.0
    assert info["eigenvalues_clipped"] == 0


def test_rejects_malformed_windows():
    with pytest.raises(ValueError):
        sample_means(np.zeros((1, 5)))
    with pytest.raises(ValueError):
        ledoit_wolf_cov(np.zeros(5))
    with pytest.raises(ValueError, match="assets but cov"):
        max_sharpe_weights(np.array([0.1, 0.2]), np.eye(3))
