#!/usr/bin/env python
"""
CHECK 5 — re-digitize Figure 2's Delta p_w panel, and re-read their definition.

Two things are tested here:

(a) DIGITIZATION ARTIFACT. The Sharpe panel exposed a bias class: sampling a +/-3px
    band around each year averages in neighbouring polyline pixels, which pulls vertices
    toward the interior and biases the two endpoints (they only have neighbours on one
    side). Panel 3's values were first read with that band method. This re-reads with a
    SINGLE pixel column and reports both, so the artifact is quantified rather than
    assumed absent.

(b) THE FACTOR-OF-2 HYPOTHESIS. our MVO / their MVO = 2.015 across the sample. If their
    Delta p_w is a one-way turnover (sum |dw| / 2) while ours is two-way (sum |dw|),
    every one of their values would be exactly half of the comparable quantity. Their
    stated range [0, 2] and their worked example argue against that -- both are checked
    against the actual text, verbatim.

Usage:  .venv/bin/python tools/redigitize_dpw.py
"""

import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "results" / "figures" / "paper_figures" / "p7_Im2.png"
PDF = ROOT / "references" / "Sood2023_DRL_vs_MVO_AAAI-FinPlan.pdf"
BLUE = np.array([76, 114, 176])     # seaborn-deep C0 -> MVO
ORANGE = np.array([221, 132, 82])   # seaborn-deep C1 -> DRL
YEARS = list(range(2012, 2022))
LIGS = [("ﬁ", "fi"), ("ﬂ", "fl"), ("ﬀ", "ff"),
        ("ﬃ", "ffi"), ("ﬄ", "ffl")]

OURS = {2012: 0.3431, 2013: 0.3618, 2014: 0.2475, 2015: 0.3792, 2016: 0.2827,
        2017: 0.2029, 2018: 0.3116, 2019: 0.3267, 2020: 0.3249, 2021: 0.2772}
OURS_DRL = {2012: 0.8372, 2013: 1.1070, 2014: 1.0862, 2015: 1.0490, 2016: 1.0862,
            2017: 0.6475, 2018: 1.0361, 2019: 1.0712, 2020: 0.9506, 2021: 1.0095}


def cluster(idx, gap=4):
    out, cur = [], [idx[0]]
    for k in idx[1:]:
        if k - cur[-1] <= gap:
            cur.append(k)
        else:
            out.append(int(round(np.mean(cur)))); cur = [k]
    out.append(int(round(np.mean(cur))))
    return out


def read_panel(band: int):
    """band=0 -> single column; band=3 -> the +/-3px method used originally."""
    im = np.asarray(Image.open(FIG).convert("RGB")).astype(int)
    dark = im.sum(axis=2) < 250
    edges = cluster(np.where(dark.sum(axis=0) > 0.5 * dark.sum(axis=0).max())[0])
    x0, x1 = edges[4], edges[5]                      # third panel
    span = dark[:, x0 + 5:x1 - 5].mean(axis=1)
    rws = cluster(np.where(span > 0.9)[0])
    top, bot = rws[0], rws[-1]
    slope = (0.0 - 1.0) / (bot - top)                # ylim [0,1], top=1.0 bottom=0.0

    out = {}
    for yr, xc in zip(YEARS, np.linspace(x0, x1, len(YEARS))):
        c = min(max(int(round(xc)), x0 + 1), x1 - 1)   # clamp: the last year sits on the frame
        lo = max(x0 + 1, c - band); hi = min(x1, c + band + 1)
        sl = im[top:bot + 1, lo:hi]
        v = {}
        for lab, ref in (("mvo", BLUE), ("drl", ORANGE)):
            m = np.abs(sl - ref).sum(axis=2) < 90
            rs = np.where(m.any(axis=1))[0]
            if len(rs) == 0:                       # anti-aliasing: widen by 1px and retry
                sl2 = im[top:bot + 1, max(x0 + 1, c - 1):min(x1, c + 2)]
                m2 = np.abs(sl2 - ref).sum(axis=2) < 120
                rs = np.where(m2.any(axis=1))[0]
            v[lab] = 1.0 + slope * (rs.mean()) if len(rs) else np.nan
        out[yr] = v
    return out


def main() -> int:
    print("=" * 78)
    print("CHECK 5a — digitization artifact in the Delta p_w panel")
    print("=" * 78)
    single = read_panel(band=0)
    banded = read_panel(band=3)
    print(f"  {'yr':>5} {'MVO 1col':>9} {'MVO band':>9} {'diff':>7} | "
          f"{'DRL 1col':>9} {'DRL band':>9} {'diff':>7}")
    dm, dd = [], []
    for yr in YEARS:
        a, b = single[yr]["mvo"], banded[yr]["mvo"]
        c, d = single[yr]["drl"], banded[yr]["drl"]
        dm.append(a - b); dd.append(c - d)
        print(f"  {yr:>5} {a:>9.4f} {b:>9.4f} {a-b:>+7.4f} | "
              f"{c:>9.4f} {d:>9.4f} {c-d:>+7.4f}")
    print(f"\n  max |MVO shift| {np.nanmax(np.abs(dm)):.4f}   "
          f"max |DRL shift| {np.nanmax(np.abs(dd)):.4f}  (years with a 1-col reading)")
    print(f"  2020 MVO: single-column {single[2020]['mvo']:.4f} vs "
          f"banded {banded[2020]['mvo']:.4f}")
    print("  => the band artifact is " +
          ("MATERIAL — the paper targets must be restated"
           if max(np.nanmax(np.abs(dm)), np.nanmax(np.abs(dd))) > 0.02
           else "NOT material at the precision this argument needs"))

    print("\n" + "=" * 78)
    print("CHECK 5b — the factor-of-2 hypothesis")
    print("=" * 78)
    # single-column reading where it exists, banded reading otherwise (2012 has no
    # single-column pixel); the two agree to <= 0.003 wherever both exist (CHECK 5a)
    def _pick(y, k):
        v = single[y][k]
        return v if np.isfinite(v) else banded[y][k]
    theirs_mvo = np.array([_pick(y, "mvo") for y in YEARS])
    theirs_drl = np.array([_pick(y, "drl") for y in YEARS])
    ours_mvo = np.array([OURS[y] for y in YEARS])
    ours_drl = np.array([OURS_DRL[y] for y in YEARS])

    r_mvo = ours_mvo / theirs_mvo
    r_drl = ours_drl / theirs_drl
    print(f"  ours/theirs  MVO: mean {r_mvo.mean():.3f}  sd {r_mvo.std():.3f}  "
          f"range [{r_mvo.min():.3f}, {r_mvo.max():.3f}]")
    print(f"  ours/theirs  DRL: mean {r_drl.mean():.3f}  sd {r_drl.std():.3f}  "
          f"range [{r_drl.min():.3f}, {r_drl.max():.3f}]")
    print(f"\n  if THEIR values were doubled (i.e. theirs is one-way, ours two-way):")
    resid = ours_mvo - 2 * theirs_mvo
    print(f"    MVO  mean |ours - 2*theirs| = {np.abs(resid).mean():.4f}  "
          f"max {np.abs(resid).max():.4f}")
    resid_d = ours_drl - 2 * theirs_drl
    print(f"    DRL  mean |ours - 2*theirs| = {np.abs(resid_d).mean():.4f}  "
          f"max {np.abs(resid_d).max():.4f}")
    print(f"    -> under doubling, ours/(2*theirs): MVO mean "
          f"{(ours_mvo/(2*theirs_mvo)).mean():.2f}x, DRL mean "
          f"{(ours_drl/(2*theirs_drl)).mean():.2f}x (1.00x = explained)")

    print("\n" + "=" * 78)
    print("CHECK 5c — their definition, verbatim from the PDF")
    print("=" * 78)
    r = PdfReader(PDF)
    txt = "\n".join((p.extract_text() or "") for p in r.pages)
    for a, b in LIGS:
        txt = txt.replace(a, b)
    flat = " ".join(txt.split())
    i = flat.find("we compute the daily portfolio change")
    print("  " + flat[i:i + 700] if i >= 0 else "  [definition sentence not located]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
