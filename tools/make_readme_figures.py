#!/usr/bin/env python
"""Render the README charts from the exported chart data.

Run from the project root with its venv, after tools/export_visual_data.py:
    .venv/bin/python tools/export_visual_data.py      # writes results/figures/data/*.json
    .venv/bin/python tools/make_readme_figures.py     # writes results/figures/*-{light,dark}.png

Every value plotted is read from results/figures/data/; nothing is typed in here except the
fixed reference lines, which are named where they are drawn (8.3% untrained-agent cash from
tools/null_controls.py; the 3 x 8.3% health threshold from tools/pilot_a6.py).
Each chart is drawn twice, for GitHub's light and dark themes.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
from matplotlib.ticker import FuncFormatter           # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "results" / "figures" / "data"
OUT = ROOT / "results" / "figures"

THEMES = {
    "light": dict(bg="#ffffff", text="#191919", muted="#666666", grid="#e6e6e6", axis="#bdbdbd",
                  mvo="#257de0", drl="#f47230", hi="#6a4ce2", neutral="#b3b3b3", shade="#f1f1f1"),
    "dark": dict(bg="#191919", text="#efefef", muted="#9c9c9c", grid="#2e2e2e", axis="#555555",
                 mvo="#338ced", drl="#e76624", hi="#9887ef", neutral="#6b6b6b", shade="#262626"),
}
UNTRAINED_CASH = 0.083          # tools/null_controls.py, untrained policy over 2012-2021
HEALTH = 3 * UNTRAINED_CASH     # tools/pilot_a6.py health criterion


def rows(name):
    return json.load(open(DATA / f"{name}.json"))["rows"]


def setup(t, w=8.0, h=4.0):
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans",
                         "axes.edgecolor": t["axis"], "axes.labelcolor": t["muted"],
                         "xtick.color": t["muted"], "ytick.color": t["muted"],
                         "text.color": t["text"], "axes.titlecolor": t["text"]})
    fig, ax = plt.subplots(figsize=(w, h), facecolor=t["bg"])
    ax.set_facecolor(t["bg"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    return fig, ax


def title(ax, main, sub):
    fig = ax.figure
    h = fig.get_figheight()
    fig.text(0.012, 1 - 0.12 / h, main, fontsize=12, fontweight="bold", va="top",
             color=plt.rcParams["text.color"])
    fig.text(0.012, 1 - 0.42 / h, sub, fontsize=9.5, va="top", color=ax.yaxis.label.get_color())
    fig._top = 1 - 0.72 / h


def ygrid(ax, t):
    ax.grid(axis="y", color=t["grid"], lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)


def xgrid(ax, t):
    ax.grid(axis="x", color=t["grid"], lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["bottom"].set_visible(False)


def legend(ax, t, **kw):
    lg = ax.legend(frameon=False, fontsize=9, labelcolor=t["text"], **kw)
    return lg


def save(fig, name, mode):
    fig.tight_layout(rect=(0, 0, 1, getattr(fig, "_top", 1)))
    fig.savefig(OUT / f"{name}-{mode}.png", dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


pct = FuncFormatter(lambda v, _: f"{v:.0%}")


# ------------------------------------------------------------------ 1. turnover by year
def turnover(t, mode):
    r = rows("per_year")
    y = [x["year"] for x in r]
    fig, ax = setup(t)
    series = [("ours_drl_dpw", t["drl"], "-", "DRL, ours"),
              ("ours_mvo_dpw", t["mvo"], "-", "MVO, ours"),
              ("ref_drl_dpw", t["drl"], "--", "DRL, reference"),
              ("ref_mvo_dpw", t["mvo"], "--", "MVO, reference")]
    for k, c, ls, lab in series:
        v = [x[k] for x in r]
        ax.plot(y, v, color=c, ls=ls, lw=2, marker="o" if ls == "-" else None, ms=5,
                mec=t["bg"], mew=1.2, label=lab, alpha=1 if ls == "-" else 0.85)
        dy = {"MVO, ours": -7, "DRL, reference": 7}.get(lab, 0)
        ax.annotate(lab, (y[-1], v[-1]), xytext=(8, dy), textcoords="offset points",
                    va="center", fontsize=9, color=t["text"])
    ax.axvspan(2019.6, 2020.4, color=t["shade"], zorder=0)
    ax.text(2020, 1.2, "2020", ha="center", fontsize=9, color=t["muted"])
    ax.set_xticks(y)
    ax.set_xlim(y[0] - 0.4, y[-1] + 2.2)
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("Mean daily turnover (Δp_w)")
    ygrid(ax, t)
    title(ax, "Daily turnover by test year",
          "Our agent trades far more than MVO every year; in the reference it was the other way in 2020")
    legend(ax, t, loc="upper left", ncol=2, bbox_to_anchor=(0, 0.6))
    save(fig, "turnover_by_year", mode)


# ------------------------------------------------------------------ 2. Sharpe dumbbell
def sharpe(t, mode):
    r = rows("per_year")
    y = np.array([x["year"] for x in r])
    d = np.array([x["ours_drl_sharpe"] for x in r])
    m = np.array([x["ours_mvo_sharpe"] for x in r])
    fig, ax = setup(t)
    ax.vlines(y, np.minimum(d, m), np.maximum(d, m), color=t["neutral"], lw=2, zorder=1)
    ax.scatter(y, m, s=60, color=t["mvo"], edgecolor=t["bg"], lw=1.5, zorder=3, label="MVO")
    ax.scatter(y, d, s=60, color=t["drl"], edgecolor=t["bg"], lw=1.5, zorder=3, label="DRL")
    ax.axhline(0, color=t["axis"], lw=1)
    ax.set_xticks(y)
    ax.set_ylabel("Annualised Sharpe ratio")
    ygrid(ax, t)
    sm = json.load(open(DATA / "summary.json"))["rows"][0]
    title(ax, "Sharpe ratio by test year, our run",
          f"MVO is ahead in {(m > d).sum()} of {len(y)} years; mean gap (DRL − MVO) "
          f"{sm['sharpe_gap']:.2f}, 95% CI [{sm['sharpe_gap_ci_lo']:.2f}, {sm['sharpe_gap_ci_hi']:.2f}]")
    legend(ax, t, loc="lower left")
    save(fig, "sharpe_by_year", mode)


# ------------------------------------------------------------------ 3. 2020 cash
def cash(t, mode):
    r = rows("daily_2020")
    dt = np.array([np.datetime64(x["date"]) for x in r])
    c = np.array([x["drl_cash"] for x in r])
    crash = np.array([x["crash_window"] for x in r])
    fig, ax = setup(t)
    ax.axvspan(dt[crash][0], dt[crash][-1], color=t["shade"], zorder=0)
    ax.text(dt[crash][0] + (dt[crash][-1] - dt[crash][0]) / 2, 1.04, "crash, 19 Feb – 23 Mar",
            ha="center", va="bottom", fontsize=9, color=t["muted"])
    ax.plot(dt, c, color=t["drl"], lw=2)
    ax.axhline(UNTRAINED_CASH, color=t["muted"], lw=1.2, ls="--")
    ax.text(dt[0], UNTRAINED_CASH + 0.015, "untrained agent: 8.3%", ha="left", va="bottom",
            fontsize=9, color=t["muted"])
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_major_formatter(pct)
    ax.set_ylabel("Share of portfolio in cash")
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ygrid(ax, t)
    title(ax, "How much of the portfolio the agent held in cash, 2020",
          f"Daily average over the 5 seeds. Mean {c[crash].mean():.1%} in the crash window, "
          f"{c[~crash].mean():.1%} in the rest of the year")
    save(fig, "cash_2020", mode)


# ------------------------------------------------------------------ 4. reward by year
def reward(t, mode):
    r = rows("reward_by_year")
    y = np.array([x["year"] for x in r])
    v = np.array([x["equal_weight_reward"] for x in r])
    neg = v < 0
    fig, ax = setup(t)
    ax.bar(y[~neg], v[~neg], width=0.7, color=t["neutral"], label="Equal weight beats cash")
    ax.bar(y[neg], v[neg], width=0.7, color=t["hi"], label="Cash beats equal weight")
    ax.set_yscale("symlog", linthresh=10)
    ax.axhline(0, color=t["axis"], lw=1)
    for yy, vv in zip(y[neg], v[neg]):
        ax.text(yy, vv * 1.6, f"{vv:.0f}".replace("-", "−"), ha="center", va="top", fontsize=8.5, color=t["text"])
    ax.set_ylim(-400, 4000)
    ax.set_yticks([-100, -10, 0, 10, 100, 1000])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xticks(y)
    ax.set_xticklabels([str(x)[2:] if i else str(x) for i, x in enumerate(y)])
    ax.set_ylabel("Total reward over the year (symlog)")
    ygrid(ax, t)
    title(ax, "Total reward for holding equal weights all year; all-cash scores exactly 0",
          f"All cash out-scores a fully invested equal-weight portfolio in {neg.sum()} of {len(y)} years")
    legend(ax, t, loc="upper right")
    save(fig, "reward_by_year", mode)


# ------------------------------------------------------------------ helpers for bar charts
def hbars(ax, t, labels, vals, colors, fmt="{:.3f}", hatch=None):
    yy = np.arange(len(labels))[::-1]
    bars = ax.barh(yy, vals, height=0.6, color=colors)
    if hatch:
        for b, h in zip(bars, hatch):
            if h:
                b.set_facecolor("none"); b.set_edgecolor(h); b.set_hatch("///"); b.set_linewidth(1.5)
    for b, v in zip(yy, vals):
        ax.text(v + 0.01, b, fmt.format(v), va="center", fontsize=9, color=t["text"])
    ax.set_yticks(yy)
    ax.set_yticklabels(labels, color=t["text"])
    xgrid(ax, t)
    ax.spines["left"].set_color(t["axis"])
    return yy


# ------------------------------------------------------------------ 5. fallback bound
def fallback(t, mode):
    r = rows("fallback_bound")
    fig, ax = setup(t, h=3.0)
    labels = [x["scenario"] for x in r]
    vals = [x["value"] for x in r]
    hbars(ax, t, labels, vals, [t["mvo"]] * len(r), hatch=[None] * 3 + [t["mvo"]])
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("MVO mean daily turnover, 2020")
    title(ax, "Could MVO's fallback days explain the missing 2020 spike?",
          "Even scoring every fallback day at the maximum possible turnover stays below the reference")
    save(fig, "fallback_bound", mode)


# ------------------------------------------------------------------ 6. crisis windows
def windows(t, mode):
    r = rows("crisis_windows")
    s = json.load(open(DATA / "summary.json"))["rows"][0]
    fig, ax = setup(t, h=3.4)
    yy = np.arange(len(r))[::-1]
    v = [x["ratio"] for x in r]
    ax.axvline(1, color=t["axis"], lw=1)
    ax.axvline(s["ref_ratio_2020"], color=t["muted"], lw=1.2, ls="--")
    ax.text(s["ref_ratio_2020"] * 1.04, len(r) - 0.45, f"reference, annual 2020: {s['ref_ratio_2020']:.2f}×",
            fontsize=9, color=t["muted"], ha="left", va="bottom")
    ax.text(0.97, len(r) - 0.45, "equal turnover", fontsize=9, color=t["muted"], ha="right", va="bottom")
    ax.hlines(yy, 1, v, color=t["neutral"], lw=2)
    ax.scatter(v, yy, s=60, color=t["mvo"], edgecolor=t["bg"], lw=1.5, zorder=3)
    for b, x in zip(yy, r):
        ax.text(x["ratio"] * (1.12 if x["ratio"] >= 1 else 1 / 1.12), b,
                f"{x['ratio']:.2f}×  ({x['days']} d)", va="center",
                ha="left" if x["ratio"] >= 1 else "right", fontsize=9, color=t["text"])
    ax.set_xscale("log")
    ax.set_xlim(0.12, 8)
    ax.set_xticks([0.25, 0.5, 1, 2, 4])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_yticks(yy)
    ax.set_yticklabels([x["window"] for x in r], color=t["text"])
    ax.set_ylim(-0.6, len(r))
    ax.set_xlabel("MVO turnover ÷ DRL turnover (log scale)")
    xgrid(ax, t)
    title(ax, "The 2020 turnover ratio depends on which days you pick",
          "Above 1×, MVO trades more. Only short windows around the March crash reverse our direction")
    save(fig, "crisis_windows", mode)


# ------------------------------------------------------------------ 7. pilot
def pilot(t, mode):
    r = rows("pilot")
    fig, ax = setup(t, h=3.0)
    hbars(ax, t, [x["arm"] for x in r], [x["cash"] for x in r], [t["drl"]] * len(r), fmt="{:.1%}")
    for x, lab, ls in [(HEALTH, f"healthy if below {HEALTH:.1%}", "-"),
                       (UNTRAINED_CASH, "untrained 8.3%", "--")]:
        ax.axvline(x, color=t["muted"], lw=1.2, ls=ls)
        ax.text(x + 0.005, len(r) - 0.45, lab, fontsize=9, color=t["muted"], ha="left", va="bottom")
    ax.set_xlim(0, 0.6)
    ax.set_ylim(-0.6, len(r) - 0.1)
    ax.xaxis.set_major_formatter(pct)
    ax.set_xlabel("Mean cash share, 2020 test year (5 seeds per arm)")
    title(ax, "Patching the reward's start-up did not restore a healthy agent",
          "None of the five variants got cash below the health threshold")
    save(fig, "pilot_cash", mode)


if __name__ == "__main__":
    for mode, t in THEMES.items():
        for f in (turnover, sharpe, cash, reward, fallback, windows, pilot):
            f(t, mode)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
