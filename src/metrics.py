#!/usr/bin/env python
"""
Portfolio-change metric (Delta p_w) and the two seed-ensemble conventions.

Delta p_w, verbatim from the paper (section 6):
    "Delta p_w is the absolute value of the element-wise difference between two
     allocations (ignoring the cash component). As buying and selling are treated as
     individual transactions, Delta p_w in [0.0, 2.0]."

How to aggregate the 5 seed agents is NOT SPECIFIED by the reference. The two readings
give different numbers for exactly the turnover comparison this project tests, so both are
computed everywhere and neither is hidden:

  mean-of-weights (primary)  : blend the 5 agents' weights into ONE portfolio, then
                               measure its turnover. This is the deployable object -- a
                               5-seed ensemble holds one blended book and pays turnover
                               once.
  mean-of-turnovers (shadow) : measure each agent's turnover separately, then average.
                               This is the literal reading of "we average the performance
                               across the 5 agents".

**Known bias, stated up front.** By the triangle inequality,
    Delta p_w(mean_k w^k) <= mean_k Delta p_w(w^k)
so mean-of-weights can only LOWER measured DRL turnover, which INFLATES the MVO/DRL
ratio that C8-B2 tests -- the direction that flatters the project's premise. That is why
the primary estimator is the one that must not be trusted alone. The inequality is
verified numerically in tests/test_metrics.py rather than asserted.
"""

from __future__ import annotations

import numpy as np

__all__ = ["delta_pw", "ensemble_weights", "turnover_both_conventions",
           "decompose_turnover_by_state", "gate_ratio_report"]


def delta_pw(weights: np.ndarray, include_cash: bool = False) -> np.ndarray:
    """Per-step portfolio change.

    Args:
        weights: (T, n+1) allocations over time; column -1 is cash.
        include_cash: paper excludes cash. True is the C8-S3 substitute test.

    Returns:
        (T-1,) array; element t is the change from step t to step t+1.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError(f"expected (T, n+1) weights, got shape {w.shape}")
    if w.shape[0] < 2:
        raise ValueError("need at least two allocations to measure a change")
    part = w if include_cash else w[:, :-1]
    return np.abs(np.diff(part, axis=0)).sum(axis=1)


def ensemble_weights(seed_weights: np.ndarray) -> np.ndarray:
    """Blend K seed agents into the single portfolio an ensemble would actually hold.

    Args:
        seed_weights: (K, T, n+1)
    Returns:
        (T, n+1) mean over seeds. Rows still sum to 1 because the mean of points on the
        simplex stays on the simplex.
    """
    w = np.asarray(seed_weights, dtype=np.float64)
    if w.ndim != 3:
        raise ValueError(f"expected (K, T, n+1) seed weights, got shape {w.shape}")
    return w.mean(axis=0)


def turnover_both_conventions(seed_weights: np.ndarray,
                              include_cash: bool = False) -> dict:
    """Compute Delta p_w under BOTH A8 conventions. Never report one alone.

    Args:
        seed_weights: (K, T, n+1) allocations for each of the K seed agents.

    Returns:
        dict with per-step series and means for each convention, plus the gap. A
        negative `convexity_slack` would mean the triangle inequality was violated and
        something is wrong.
    """
    w = np.asarray(seed_weights, dtype=np.float64)
    if w.ndim != 3:
        raise ValueError(f"expected (K, T, n+1) seed weights, got shape {w.shape}")

    per_seed = np.stack([delta_pw(w[k], include_cash) for k in range(w.shape[0])])
    mean_of_turnovers = per_seed.mean(axis=0)
    mean_of_weights = delta_pw(ensemble_weights(w), include_cash)

    slack = mean_of_turnovers - mean_of_weights
    if slack.min() < -1e-9:
        raise AssertionError(
            f"Delta p_w(mean w) exceeded mean Delta p_w(w) by {-slack.min():.3e}; the "
            f"triangle inequality forbids this -- the weights are malformed")

    return {
        "mean_of_weights": mean_of_weights,          # primary (A8)
        "mean_of_turnovers": mean_of_turnovers,      # shadow (literal reading)
        "per_seed": per_seed,
        "mean_of_weights_avg": float(mean_of_weights.mean()),
        "mean_of_turnovers_avg": float(mean_of_turnovers.mean()),
        "convexity_slack": slack,
        "convexity_slack_avg": float(slack.mean()),
        "include_cash": include_cash,
    }


def decompose_turnover_by_state(dpw: np.ndarray, state: np.ndarray) -> dict:
    """Split a Delta p_w series by whether a binary optimiser state changed (C13).

    The motivating case: MVO falls back to minimum variance whenever no asset has a
    positive estimated mean, and that fires on 14.6% of 2020 -- exactly the year the
    turnover comparison turns on. Each switch between optimiser output and
    fallback output is a change of OBJECTIVE, which can move the whole portfolio at
    once. So a 2020 turnover spike could be an artefact of the fallback RULE rather than
    the Michaud error-maximization that C4 hypothesises.

    This decomposition is what distinguishes them. If MVO's crisis turnover survives
    when restricted to optimiser-to-optimiser days, the fallback is not the explanation.
    If it does not, C4's mechanism is not what Figure 2 shows.

    Args:
        dpw:   (T-1,) per-step portfolio change, element t = change from t to t+1.
        state: (T,) bool, True where the FALLBACK was used on that day.

    Returns:
        dict keyed by transition ("opt->opt", "opt->fb", "fb->opt", "fb->fb") with the
        count, mean Delta p_w, and share of total turnover for each, plus the
        fallback-free ("opt->opt") mean that C13 is judged on.
    """
    d = np.asarray(dpw, dtype=np.float64)
    s = np.asarray(state, dtype=bool)
    if s.size != d.size + 1:
        raise ValueError(f"state has {s.size} days but dpw has {d.size} steps; "
                         f"expected len(state) == len(dpw) + 1")

    prev, curr = s[:-1], s[1:]
    labels = {"opt->opt": (~prev) & (~curr), "opt->fb": (~prev) & curr,
              "fb->opt": prev & (~curr), "fb->fb": prev & curr}
    total = float(d.sum())
    out = {}
    for name, mask in labels.items():
        n = int(mask.sum())
        out[name] = {
            "n_days": n,
            "mean_dpw": float(d[mask].mean()) if n else float("nan"),
            "sum_dpw": float(d[mask].sum()),
            "share_of_total_turnover": float(d[mask].sum() / total) if total > 0 else 0.0,
            "share_of_days": n / d.size if d.size else 0.0,
        }
    transition = labels["opt->fb"] | labels["fb->opt"]
    out["_summary"] = {
        "overall_mean_dpw": float(d.mean()),
        "fallback_free_mean_dpw": out["opt->opt"]["mean_dpw"],
        "transition_days": int(transition.sum()),
        "transition_share_of_turnover": (float(d[transition].sum() / total)
                                         if total > 0 else 0.0),
        "fallback_day_share": float(s.mean()),
        # If turnover restricted to optimiser-to-optimiser days is much lower than
        # overall, the fallback rule is doing the work rather than the optimiser.
        "ratio_overall_to_fallback_free": (float(d.mean() / out["opt->opt"]["mean_dpw"])
                                           if out["opt->opt"]["n_days"] else float("nan")),
    }
    return out


def gate_ratio_report(mvo_dpw: np.ndarray, drl_seed_weights: np.ndarray,
                      include_cash: bool = False) -> dict:
    """The C8-B2 ratio under both A8 conventions, side by side.

    C8-B2 requires the MVO/DRL ratio to clear 1.25. If it clears under BOTH
    conventions, A8 is not load-bearing and the gate says so explicitly. If it clears
    only under mean-of-weights, the result depends on ensembling -- which is itself a
    finding about where the stability comes from, not a detail.
    """
    t = turnover_both_conventions(drl_seed_weights, include_cash)
    mvo_mean = float(np.mean(mvo_dpw))
    out = {"mvo_mean_dpw": mvo_mean}
    for key in ("mean_of_weights", "mean_of_turnovers"):
        drl_mean = t[f"{key}_avg"]
        out[key] = {
            "drl_mean_dpw": drl_mean,
            "ratio": mvo_mean / drl_mean if drl_mean > 0 else np.inf,
            "abs_gap": mvo_mean - drl_mean,
        }
    r_w = out["mean_of_weights"]["ratio"]
    r_t = out["mean_of_turnovers"]["ratio"]
    out["clears_1.25_both"] = bool(min(r_w, r_t) > 1.25)
    out["clears_1.25_primary_only"] = bool(r_w > 1.25 >= r_t)
    out["A8_load_bearing"] = not out["clears_1.25_both"]

    # C8-B3 floors. B2 is a RATIO, so a DRL agent that collapsed to near-zero turnover
    # would pass it trivially while being worthless -- stress test S1. Observed for real
    # on an undertrained pilot: DRL dPw 0.0008 gave a ratio of 419 that "cleared" 1.25.
    # The ratio therefore may not be reported without these.
    primary_drl = out["mean_of_weights"]["drl_mean_dpw"]
    gap = out["mean_of_weights"]["abs_gap"]
    out["B3_absolute_gap"] = {"value": gap, "floor": 0.10, "passes": bool(gap >= 0.10)}
    out["B3_drl_non_degenerate"] = {"value": primary_drl, "floor": 0.05,
                                    "passes": bool(primary_drl >= 0.05)}
    out["B2_passes"] = bool(r_w > 1.25)
    out["tier_B_core_passes"] = bool(out["B2_passes"]
                                     and out["B3_absolute_gap"]["passes"]
                                     and out["B3_drl_non_degenerate"]["passes"])
    if not out["B3_drl_non_degenerate"]["passes"]:
        out["warning"] = (f"DRL mean dPw {primary_drl:.4f} is below the 0.05 "
                          f"non-degeneracy floor: the ratio is meaningless because the "
                          f"agent is effectively static (C8-S1). G-drift decides.")
    return out
