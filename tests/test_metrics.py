"""
Delta p_w and the two seed-ensemble conventions.

The key test here is `test_mean_of_weights_never_exceeds_mean_of_turnovers`: it verifies
numerically that averaging the seeds' weights can only LOWER measured turnover (triangle
inequality), rather than asserting it in prose. That bias is why the mean-of-turnovers
estimate is always reported beside the mean-of-weights one.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from metrics import (delta_pw, ensemble_weights, gate_ratio_report,  # noqa: E402
                     turnover_both_conventions)


def _simplex(rng, shape):
    """Random rows on the simplex (weights over n assets + cash summing to 1)."""
    x = rng.random(shape)
    return x / x.sum(axis=-1, keepdims=True)


# ----------------------------------------------------------------- delta_pw
def test_delta_pw_hand_computed():
    # 2 assets + cash. Cash column is excluded per the paper.
    w = np.array([
        [0.50, 0.30, 0.20],
        [0.60, 0.10, 0.30],   # |0.6-0.5| + |0.1-0.3| = 0.10 + 0.20 = 0.30
        [0.60, 0.10, 0.30],   # unchanged -> 0.0
        [0.00, 0.40, 0.60],   # |0-0.6| + |0.4-0.1| = 0.60 + 0.30 = 0.90
    ])
    np.testing.assert_allclose(delta_pw(w), [0.30, 0.00, 0.90], atol=1e-12)


def test_delta_pw_full_rotation_equals_two():
    """The paper's own worked example: all of A into all of B gives exactly 2.0."""
    w = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert delta_pw(w)[0] == pytest.approx(2.0)


def test_delta_pw_respects_stated_range():
    rng = np.random.default_rng(0)
    for _ in range(500):
        d = delta_pw(_simplex(rng, (2, 6)))
        assert 0.0 <= d[0] <= 2.0 + 1e-12, "paper states Delta p_w in [0, 2]"


def test_delta_pw_cash_inclusion_is_the_C8_S3_variant():
    w = np.array([[0.5, 0.3, 0.2], [0.6, 0.1, 0.3]])
    assert delta_pw(w, include_cash=False)[0] == pytest.approx(0.30)
    # including cash adds |0.3-0.2| = 0.10
    assert delta_pw(w, include_cash=True)[0] == pytest.approx(0.40)


def test_delta_pw_rejects_degenerate_input():
    with pytest.raises(ValueError, match="at least two"):
        delta_pw(np.array([[0.5, 0.5]]))
    with pytest.raises(ValueError, match="expected"):
        delta_pw(np.zeros((2, 2, 2)))


# --------------------------------------------------------------- A8 conventions
def test_ensemble_weights_stay_on_the_simplex():
    rng = np.random.default_rng(1)
    w = _simplex(rng, (5, 40, 12))
    blended = ensemble_weights(w)
    np.testing.assert_allclose(blended.sum(axis=1), 1.0, atol=1e-12)
    assert (blended >= 0.0).all()


def test_mean_of_weights_never_exceeds_mean_of_turnovers():
    """THE A8 BIAS CLAIM, verified rather than asserted.

    Triangle inequality: |mean_k x_k| <= mean_k |x_k|, applied elementwise and summed,
    gives Delta p_w(mean w) <= mean Delta p_w(w). So blending seeds can only lower
    measured DRL turnover -- inflating the MVO/DRL ratio the gate tests.
    """
    rng = np.random.default_rng(2)
    strict = 0
    for _ in range(300):
        w = _simplex(rng, (5, 30, 12))
        r = turnover_both_conventions(w)
        assert (r["convexity_slack"] >= -1e-12).all()
        assert r["mean_of_weights_avg"] <= r["mean_of_turnovers_avg"] + 1e-12
        if r["mean_of_weights_avg"] < r["mean_of_turnovers_avg"] - 1e-9:
            strict += 1
    assert strict > 250, ("the inequality should be strict for independent seeds; "
                          "near-equality everywhere would mean the bias is negligible "
                          "and A8 would not need shadow reporting")


def test_identical_seeds_make_the_conventions_agree():
    """Sanity on the bias: with zero seed disagreement the two conventions coincide."""
    rng = np.random.default_rng(3)
    one = _simplex(rng, (20, 12))
    w = np.stack([one] * 5)
    r = turnover_both_conventions(w)
    assert r["mean_of_weights_avg"] == pytest.approx(r["mean_of_turnovers_avg"])
    assert r["convexity_slack_avg"] == pytest.approx(0.0, abs=1e-12)


def test_bias_grows_with_seed_disagreement():
    """The more the seeds disagree, the more mean-of-weights understates turnover."""
    rng = np.random.default_rng(4)
    base = _simplex(rng, (30, 12))
    gaps = []
    for spread in (0.0, 0.05, 0.20, 0.50):
        seeds = []
        for k in range(5):
            noise = rng.normal(scale=spread, size=base.shape)
            w = np.clip(base + noise, 1e-9, None)
            seeds.append(w / w.sum(axis=1, keepdims=True))
        gaps.append(turnover_both_conventions(np.stack(seeds))["convexity_slack_avg"])
    assert all(a <= b + 1e-12 for a, b in zip(gaps, gaps[1:])), \
        f"bias should increase monotonically with seed spread, got {gaps}"
    assert gaps[0] == pytest.approx(0.0, abs=1e-12)


# ------------------------------------------------------------------ gate report
def test_gate_report_flags_when_A8_is_load_bearing():
    rng = np.random.default_rng(5)
    seeds = _simplex(rng, (5, 60, 12))
    # MVO turnover set high enough that BOTH conventions clear 1.25
    t = turnover_both_conventions(seeds)
    mvo_high = np.full(59, t["mean_of_turnovers_avg"] * 1.5)
    rep = gate_ratio_report(mvo_high, seeds)
    assert rep["clears_1.25_both"] is True
    assert rep["A8_load_bearing"] is False

    # MVO turnover set so only the (lower) mean-of-weights denominator clears
    mid = 0.5 * (t["mean_of_weights_avg"] + t["mean_of_turnovers_avg"])
    rep2 = gate_ratio_report(np.full(59, mid * 1.26), seeds)
    if rep2["mean_of_turnovers"]["ratio"] <= 1.25 < rep2["mean_of_weights"]["ratio"]:
        assert rep2["clears_1.25_primary_only"] is True
        assert rep2["A8_load_bearing"] is True


def test_gate_report_ratio_uses_the_right_denominators():
    rng = np.random.default_rng(6)
    seeds = _simplex(rng, (5, 25, 12))
    rep = gate_ratio_report(np.full(24, 0.8), seeds)
    t = turnover_both_conventions(seeds)
    assert rep["mean_of_weights"]["ratio"] == pytest.approx(0.8 / t["mean_of_weights_avg"])
    assert rep["mean_of_turnovers"]["ratio"] == pytest.approx(
        0.8 / t["mean_of_turnovers_avg"])
    # primary denominator is the smaller one -> primary ratio is the larger
    assert rep["mean_of_weights"]["ratio"] >= rep["mean_of_turnovers"]["ratio"]


# ------------------------------------------------- C13: fallback-transition decomposition
def test_decompose_turnover_isolates_fallback_transitions():
    """A synthetic case where ALL turnover comes from fallback switches.

    Weights are constant within each regime and jump only when the optimiser state
    flips. The decomposition must attribute every unit of turnover to transition days
    and report a fallback-free mean of exactly zero -- which is the signature C13 exists
    to detect.
    """
    from metrics import decompose_turnover_by_state
    a = np.array([1.0, 0.0, 0.0])       # optimiser regime portfolio
    b = np.array([0.0, 1.0, 0.0])       # fallback regime portfolio
    w = np.array([a, a, a, b, b, a, a])
    state = np.array([False, False, False, True, True, False, False])
    d = delta_pw(w)
    r = decompose_turnover_by_state(d, state)

    assert r["opt->opt"]["mean_dpw"] == pytest.approx(0.0)
    assert r["fb->fb"]["mean_dpw"] == pytest.approx(0.0)
    assert r["opt->fb"]["mean_dpw"] == pytest.approx(2.0)
    assert r["fb->opt"]["mean_dpw"] == pytest.approx(2.0)
    assert r["_summary"]["transition_share_of_turnover"] == pytest.approx(1.0)
    assert r["_summary"]["fallback_free_mean_dpw"] == pytest.approx(0.0)


def test_decompose_turnover_when_fallback_is_irrelevant():
    """Converse: turnover unrelated to the state must NOT be attributed to transitions."""
    from metrics import decompose_turnover_by_state
    rng = np.random.default_rng(11)
    w = rng.random((200, 4)); w /= w.sum(axis=1, keepdims=True)
    state = rng.random(200) < 0.15                      # independent of the weights
    r = decompose_turnover_by_state(delta_pw(w), state)
    ratio = r["_summary"]["ratio_overall_to_fallback_free"]
    assert 0.9 < ratio < 1.1, \
        f"state is independent of turnover, so the ratio should be ~1, got {ratio}"


def test_decompose_turnover_shares_sum_to_one():
    from metrics import decompose_turnover_by_state
    rng = np.random.default_rng(12)
    w = rng.random((120, 5)); w /= w.sum(axis=1, keepdims=True)
    state = rng.random(120) < 0.3
    r = decompose_turnover_by_state(delta_pw(w), state)
    keys = ["opt->opt", "opt->fb", "fb->opt", "fb->fb"]
    assert sum(r[k]["share_of_total_turnover"] for k in keys) == pytest.approx(1.0)
    assert sum(r[k]["n_days"] for k in keys) == 119


def test_decompose_rejects_mismatched_lengths():
    from metrics import decompose_turnover_by_state
    with pytest.raises(ValueError, match="expected len"):
        decompose_turnover_by_state(np.zeros(10), np.zeros(10, dtype=bool))


# ------------------------------------------------------- C8-B3 floors (stress test S1)
def test_degenerate_drl_fails_B3_despite_a_huge_ratio():
    """S1, observed for real on an undertrained pilot: dPw 0.0008 -> ratio 419.

    A near-static agent must NOT be able to pass Tier B on the ratio alone.
    """
    static = np.tile(np.array([0.3, 0.3, 0.2, 0.2]), (50, 1))
    seeds = np.stack([static] * 5)
    rep = gate_ratio_report(np.full(49, 0.34), seeds)
    assert rep["mean_of_weights"]["ratio"] == np.inf or rep["mean_of_weights"]["ratio"] > 100
    assert rep["B3_drl_non_degenerate"]["passes"] is False
    assert rep["tier_B_core_passes"] is False, "a static agent must not clear Tier B"
    assert "warning" in rep and "static" in rep["warning"]


def test_healthy_case_passes_all_three_B_checks():
    rng = np.random.default_rng(20)
    seeds = _simplex(rng, (5, 80, 12))          # active agent, dPw well above floors
    t = turnover_both_conventions(seeds)
    mvo = np.full(79, t["mean_of_weights_avg"] * 1.6)
    rep = gate_ratio_report(mvo, seeds)
    assert rep["B2_passes"] and rep["B3_absolute_gap"]["passes"]
    assert rep["B3_drl_non_degenerate"]["passes"] and rep["tier_B_core_passes"]
