#!/usr/bin/env python
"""
Extract the reference figures from Sood et al. (2023), reproducibly.

Every reference number this project compares against is produced HERE and written to
results/tables/paper_targets.json. Nothing downstream hardcodes a target, so every
compared number has a script that regenerates it. Needs the reference PDF in
references/ (not redistributed with this repo).

Sources inside the PDF, and how each is obtained:

  Table 2 (p6)      -> PDF TEXT LAYER. Exact, transcribed by grep. No ambiguity.
  Figure 1 (p5)     -> RASTER IMAGE (/Im1, 2400x1800). The 11 sector names exist ONLY
                       as pixels: a ligature-normalised grep for every GICS sector name
                       returns 0 hits (asserted below). The names were read visually
                       from the legend and are hardcoded here with that provenance.
  Figure 2 (p7)     -> RASTER IMAGE (/Im2, 5000x1500). Digitized by tracing the plotted
                       polylines' pixel colours. This is the ONLY source for per-year
                       Sharpe / max-drawdown / turnover, and the only source for the
                       turnover claim this whole project rests on.

Digitization method and why it is trustworthy
---------------------------------------------
The three panels are piecewise-linear polylines with vertices exactly at the year
ticks. For each vertex we fit a line to the visible pixel centres on the LEFT segment
and on the RIGHT segment separately and extrapolate both to the vertex column, then
average. This is exact for a polyline and it survives the two failure modes of naive
column sampling: the 2012/2021 endpoints (clipped by the axes frame) and the spans
where one series is drawn over the other.

One artefact must be handled explicitly: the Sharpe panel draws a BLUE DASHED y=0
reference line in the SAME colour as the MVO series. Averaging all blue pixels in a
column mixes the curve with that line and drags every MVO Sharpe toward zero (it put
the MVO mean at 0.548 against Table 2's 0.678). Per column we therefore group blue
pixels into contiguous runs and, when a column holds more than one run, discard runs
centred on the y=0 row.

Accuracy is not asserted, it is MEASURED, against ground truth that does not come from
the figure -- Table 2's text layer:
    Table 2 "Sharpe ratio"  = mean across the 10 backtests  -> vs mean of digitized
    Table 2 "Max drawdown"  = "the maximum seen in any period" (its caption)
                                                            -> vs worst digitized year
Both series, both metrics. The residuals are the honest error bar on every digitized
number and are written into the JSON.

Usage:  .venv/bin/python tools/extract_paper_targets.py
"""

import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "references" / "Sood2023_DRL_vs_MVO_AAAI-FinPlan.pdf"
OUT_JSON = ROOT / "results" / "tables" / "paper_targets.json"
FIG_DIR = ROOT / "results" / "figures" / "paper_figures"

LIGATURES = [("ﬁ", "fi"), ("ﬂ", "fl"), ("ﬀ", "ff"),
             ("ﬃ", "ffi"), ("ﬄ", "ffl"), ("ﬅ", "ft"), ("ﬆ", "st")]

YEARS = list(range(2012, 2022))
BLUE = np.array([76, 114, 176])    # seaborn-deep C0 -> MVO
ORANGE = np.array([221, 132, 82])  # seaborn-deep C1 -> DRL

# Figure 1 legend, read visually from the rasterised legend (page 5 /Im1), in the
# order printed. NOT available in any text layer -- see assert_figure1_not_in_text().
FIG1_LEGEND = ["SP500", "Materials", "Industrials", "Consumer Discretionary",
               "Consumer Staples", "Health Care", "Financials",
               "Information Technology", "Telecommunication Services", "Utilities",
               "Real Estate", "Energy"]

# Table 2, transcribed from the PDF text layer (page 6).
TABLE2 = {
    "annual_return":   {"DRL": 0.1211,  "MVO": 0.0653},
    "cumulative_returns": {"DRL": 0.1195, "MVO": 0.0650},
    "annual_volatility": {"DRL": 0.1249, "MVO": 0.1460},
    "sharpe_ratio":    {"DRL": 1.1662,  "MVO": 0.6776},
    "calmar_ratio":    {"DRL": 2.3133,  "MVO": 1.1608},
    "stability":       {"DRL": 0.6234,  "MVO": 0.4841},
    "max_drawdown":    {"DRL": -0.3296, "MVO": -0.3303},
    "omega_ratio":     {"DRL": 1.2360,  "MVO": 1.1315},
    "sortino_ratio":   {"DRL": 1.7208,  "MVO": 1.0060},
    "skew":            {"DRL": -0.4063, "MVO": -0.3328},
    "kurtosis":        {"DRL": 2.7054,  "MVO": 2.6801},
    "tail_ratio":      {"DRL": 1.0423,  "MVO": 0.9448},
    "daily_value_at_risk": {"DRL": -0.0152, "MVO": -0.0181},
}


# --------------------------------------------------------------------------- text
def pdf_text():
    reader = PdfReader(str(PDF))
    pages = []
    for page in reader.pages:
        t = page.extract_text() or ""
        for lig, rep in LIGATURES:
            t = t.replace(lig, rep)
        pages.append(t)
    return pages


def assert_table2_in_text(pages):
    """Every Table 2 value must appear literally in the text layer."""
    txt = "\n".join(pages)
    missing = []
    for metric, vals in TABLE2.items():
        for who, v in vals.items():
            s = f"{abs(v):.4f}"
            if s not in txt:
                missing.append(f"{metric}/{who}={v}")
    if missing:
        raise AssertionError(f"Table 2 values absent from PDF text layer: {missing}")
    print(f"  Table 2: all {2*len(TABLE2)} values located verbatim in the text layer")


def assert_figure1_not_in_text(pages):
    """The sector names must NOT be greppable -- justifies the visual read."""
    txt = "\n".join(pages)
    found = [n for n in FIG1_LEGEND[1:] if re.search(re.escape(n), txt, re.I)]
    if found:
        raise AssertionError(
            f"Sector names ARE in the text layer ({found}) -- replace the visual "
            f"read in FIG1_LEGEND with a grep-based extraction.")
    print(f"  Figure 1: 0/{len(FIG1_LEGEND)-1} sector names in the text layer "
          f"(raster only) -> visual read is the only route, provenance recorded")


def verbatim_quotes(pages):
    """Pull the sentences the project's premise depends on, verbatim."""
    txt = " ".join(" ".join(p.split()) for p in pages)
    wanted = {
        "reward_definition": r"we\s*use the Differential Sharpe Ratio.{0,120}",
        "reward_assignment": r"computes the reward\s*R\s*t\s*=\s*D\s*t.{0,60}",
        "crisis_turnover": r"the average change in portfolio composi-?\s*tion is nearly "
                           r"double.{0,220}",
        "dpw_definition": r"∆p\s*w is the absolute value of the element-wise "
                          r"difference.{0,220}",
        "dpw_range": r"∆p\s*w\s*∈\s*\[0\.0,\s*2\.0\].{0,40}",
        "turnover_claim": r"more consistent returns and more stable port-?\s*folios with "
                          r"decreased turnover.{0,120}",
        "sharpe_ratio_claim": r"DRL annual returns and Sharpe ratio are.{0,180}",
        "mvo_means": r"Asset means are simply the sample means.{0,80}",
        "data_source": r"daily adjusted close price data.{0,220}",
        "policy_arch": r"we use a\s*\[64,64\]\s*fully-connected architecture.{0,140}",
    }
    out = {}
    for k, pat in wanted.items():
        m = re.search(pat, txt)
        out[k] = " ".join(m.group(0).split()) if m else None
        status = "OK " if out[k] else "MISS"
        print(f"  [{status}] {k}")
    return out


# ------------------------------------------------------------------------ figures
def dump_figures():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    reader = PdfReader(str(PDF))
    paths = {}
    for pno in (5, 7):
        for img in reader.pages[pno - 1].images:
            p = FIG_DIR / f"p{pno}_{img.name}"
            p.write_bytes(img.data)
            paths[p.name] = str(p.relative_to(ROOT))
    return paths


def _cluster(idx, gap=4):
    out, cur = [], [idx[0]]
    for k in idx[1:]:
        if k - cur[-1] <= gap:
            cur.append(k)
        else:
            out.append(int(round(np.mean(cur)))); cur = [k]
    out.append(int(round(np.mean(cur))))
    return out


def _runs(rows, gap=3):
    if not len(rows):
        return []
    g, cur = [], [rows[0]]
    for r in rows[1:]:
        if r - cur[-1] <= gap:
            cur.append(r)
        else:
            g.append(cur); cur = [r]
    g.append(cur)
    return g


def digitize_figure2(path):
    """Trace the three panels of Figure 2. Returns {panel: {'MVO': [...], 'DRL': [...]}}."""
    im = np.asarray(Image.open(path).convert("RGB")).astype(int)
    dark = im.sum(axis=2) < 250
    edges = _cluster(np.where(dark.sum(axis=0) > 0.5 * dark.sum(axis=0).max())[0])
    if len(edges) != 6:
        raise AssertionError(f"expected 3 panel frames (6 edges), found {edges}")
    panels = [(edges[0], edges[1]), (edges[2], edges[3]), (edges[4], edges[5])]
    # (name, value at frame top, value at frame bottom, panel has a dashed y=0 line)
    spec = [("sharpe_ratio", 2.5, -1.0, True),
            ("max_drawdown", 0.00, -0.40, False),
            ("avg_daily_dpw", 1.0, 0.0, False)]

    out = {}
    for (x0, x1), (name, vtop, vbot, has_zero) in zip(panels, spec):
        rws = _cluster(np.where(dark[:, x0 + 5:x1 - 5].mean(axis=1) > 0.9)[0])
        top, bot = rws[0], rws[-1]
        sl = (vbot - vtop) / (bot - top)
        zero_row = (0.0 - vtop) / sl if has_zero else None
        xs = np.linspace(x0, x1, len(YEARS))
        step = xs[1] - xs[0]

        def centres(ref, lo, hi, drop_zero):
            cols, vals = [], []
            for c in range(max(lo, x0 + 2), min(hi, x1 - 2) + 1):
                m = np.abs(im[top:bot + 1, c] - ref).sum(axis=1) < 90
                rr = _runs(np.where(m)[0])
                if drop_zero and len(rr) > 1:
                    keep = [g for g in rr if abs(np.mean(g) - zero_row) > 6]
                    if keep:
                        rr = keep
                if rr:
                    cols.append(c)
                    vals.append(vtop + sl * float(np.mean([np.mean(g) for g in rr])))
            return np.array(cols, float), np.array(vals, float)

        def vertex(ref, xc, drop_zero):
            ests = []
            for lo, hi in ((int(xc - 0.55 * step), int(xc - 0.10 * step)),
                           (int(xc + 0.10 * step), int(xc + 0.55 * step))):
                c, v = centres(ref, lo, hi, drop_zero)
                if len(c) >= 15:
                    a, b = np.polyfit(c, v, 1)
                    ests.append(a * xc + b)
            if not ests:
                raise AssertionError(f"{name}: no pixels for a series at x={xc}")
            return float(np.mean(ests))

        out[name] = {
            "MVO": [vertex(BLUE, xc, has_zero) for xc in xs],
            "DRL": [vertex(ORANGE, xc, False) for xc in xs],
        }
    return out


def validate_digitization(fig2):
    """Measure digitization error against Table 2 (independent of the figure)."""
    checks = {}
    s = fig2["sharpe_ratio"]
    for who in ("DRL", "MVO"):
        got = float(np.mean(s[who]))
        checks[f"sharpe_mean_{who}"] = {
            "from_figure": got, "from_table2": TABLE2["sharpe_ratio"][who],
            "abs_error": abs(got - TABLE2["sharpe_ratio"][who]),
            "basis": "Table 2 sharpe = mean across the 10 backtests (Sec 6 + caption)"}
    d = fig2["max_drawdown"]
    for who in ("DRL", "MVO"):
        got = float(np.min(d[who]))
        checks[f"mdd_worst_{who}"] = {
            "from_figure": got, "from_table2": TABLE2["max_drawdown"][who],
            "abs_error": abs(got - TABLE2["max_drawdown"][who]),
            "basis": "Table 2 caption: max drawdown is 'the maximum seen in any period'"}
    worst = max(c["abs_error"] for c in checks.values())
    print(f"  digitization validated against Table 2; worst abs error = {worst:.4f}")
    if worst > 0.05:
        raise AssertionError(f"digitization error {worst:.4f} too large to rely on")
    return checks, worst


# --------------------------------------------------------------------------- main
def main():
    print(f"Reading {PDF.relative_to(ROOT)}")
    pages = pdf_text()
    print(f"  {len(pages)} pages, {sum(len(p) for p in pages)} chars (ligature-normalised)")

    print("\nText-layer assertions:")
    assert_table2_in_text(pages)
    assert_figure1_not_in_text(pages)

    print("\nVerbatim quotes:")
    quotes = verbatim_quotes(pages)

    print("\nFigures:")
    figs = dump_figures()
    fig2 = digitize_figure2(FIG_DIR / "p7_Im2.png")
    checks, worst = validate_digitization(fig2)

    dpw = fig2["avg_daily_dpw"]
    ratios = [m / d for m, d in zip(dpw["MVO"], dpw["DRL"])]
    i2020 = YEARS.index(2020)

    payload = {
        "source": {
            "citation": ("Sood, S.; Papasotiriou, K.; Vaiciulis, M.; Balch, T. (2023). "
                         "Deep Reinforcement Learning for Optimal Portfolio Allocation: "
                         "A Comparative Study with Mean-Variance Optimization. "
                         "FinPlan'23 Workshop, ICAPS 2023."),
            "pdf": str(PDF.relative_to(ROOT)),
            "arxiv_stamp_on_page1": "arXiv:2602.17098v1 [q-fin.PM] 19 Feb 2026",
        },
        "assets": {
            "figure1_legend_verbatim": FIG1_LEGEND,
            "n_sectors": len(FIG1_LEGEND) - 1,
            "figure1_caption": "S&P 500 and its 11 sector indices between 2006 and 2021.",
            "figure1_title": "S&P500 and 11 subsectors: 2006 - 2021",
            "provenance": ("read visually from the rasterised legend of Figure 1 "
                           "(page 5, /Im1, 2400x1800); absent from the PDF text layer, "
                           "asserted by assert_figure1_not_in_text()"),
        },
        "table2_text_layer": TABLE2,
        "table2_caption": ("Statistics for the DRL and MVO approaches. All metrics are "
                           "averaged across 10 backtests (backtesting period: "
                           "[2012-2021]), except Max Drawdown which is reported as the "
                           "maximum seen in any period."),
        "figure2_digitized": {
            "years": YEARS,
            **{k: {"MVO": [float(x) for x in v["MVO"]],
                   "DRL": [float(x) for x in v["DRL"]]} for k, v in fig2.items()},
        },
        "figure2_validation": checks,
        "figure2_worst_abs_error": worst,
        "turnover": {
            "dpw_ratio_MVO_over_DRL_by_year": dict(zip(map(str, YEARS),
                                                       [float(r) for r in ratios])),
            "ratio_2020": float(ratios[i2020]),
            "mean_ratio_all_years": float(np.mean(ratios)),
            "mean_ratio_excluding_2020": float(np.mean(np.delete(ratios, i2020))),
            "years_MVO_turnover_higher": int(sum(r > 1 for r in ratios)),
            "pooled_mean_MVO": float(np.mean(dpw["MVO"])),
            "pooled_mean_DRL": float(np.mean(dpw["DRL"])),
        },
        "verbatim_quotes": quotes,
        "figure_files": figs,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\nWrote {OUT_JSON.relative_to(ROOT)}")
    print(f"\nHeadline targets")
    print(f"  Sharpe        DRL {TABLE2['sharpe_ratio']['DRL']:.4f} vs "
          f"MVO {TABLE2['sharpe_ratio']['MVO']:.4f}")
    print(f"  Annual return DRL {TABLE2['annual_return']['DRL']:.4f} vs "
          f"MVO {TABLE2['annual_return']['MVO']:.4f}")
    print(f"  Max drawdown  DRL {TABLE2['max_drawdown']['DRL']:.4f} vs "
          f"MVO {TABLE2['max_drawdown']['MVO']:.4f}  (gap only "
          f"{TABLE2['max_drawdown']['DRL']-TABLE2['max_drawdown']['MVO']:+.4f})")
    print(f"  dPw 2020 ratio MVO/DRL = {ratios[i2020]:.3f}  <- 'nearly double'")
    print(f"  dPw MVO higher in {sum(r > 1 for r in ratios)}/10 years "
          f"(2012-2015 REVERSED)")


if __name__ == "__main__":
    main()
