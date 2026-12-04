#!/usr/bin/env python
"""
Data layer — S&P 500 sector *indices*, the S&P 500 index, and VIX, from Yahoo Finance.

Data provenance is asserted at load and printed, with no silent fallbacks. A cached or
synthetic series must never be mistaken for real market data, and pandas does not persist
`.attrs` through parquet, so provenance cannot live on the DataFrame. Consequently:

  * every download writes a provenance sidecar JSON next to the data;
  * `load_panel()` REFUSES to return data whose sidecar is missing, malformed, or
    inconsistent with the data it accompanies;
  * there is no fallback path. A failure raises. It never degrades to synthetic,
    stale, or partial data.

Universe decision (our choice; the reference names no tickers): sector **indices**, not
sector ETFs. ETFs cannot cover the 2006-2021 window -- XLC launched 2018 and XLRE launched
October 2015, while the reference plots both series from 2006.

Usage:
    .venv/bin/python src/data.py            # download + build + print provenance
    .venv/bin/python src/data.py --force    # re-download, ignoring the cache
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

# --- the universe -----------------------------------------------------------------
# GICS sector code -> (yahoo ticker, the label printed in the paper's Figure 1 legend)
SECTORS: dict[str, tuple[str, str]] = {
    "10": ("^GSPE",     "Energy"),
    "15": ("^SP500-15", "Materials"),
    "20": ("^SP500-20", "Industrials"),
    "25": ("^SP500-25", "Consumer Discretionary"),
    "30": ("^SP500-30", "Consumer Staples"),
    "35": ("^SP500-35", "Health Care"),
    "40": ("^SP500-40", "Financials"),
    "45": ("^SP500-45", "Information Technology"),
    "50": ("^SP500-50", "Telecommunication Services"),
    "55": ("^SP500-55", "Utilities"),
    "60": ("^SP500-60", "Real Estate"),
}
MARKET_TICKER = "^GSPC"
VIX_TICKER = "^VIX"

SECTOR_TICKERS = [t for t, _ in SECTORS.values()]
ALL_TICKERS = SECTOR_TICKERS + [MARKET_TICKER, VIX_TICKER]

# Paper's window is 2006-2021 inclusive. We start a year early so that the 60-day
# lookback and the 60-day volatility window are both fully warm at 2006-01-03 without
# consuming any in-sample data.
START = "2005-01-03"
END = "2021-12-31"
PAPER_START, PAPER_END = "2006-01-01", "2021-12-31"

PRICE_FIELD = "Adj Close"

# Asserted after the intersection of trading days is taken. Pinned so that a silent
# change in Yahoo's history fails loudly instead of quietly shifting every result.
EXPECTED_ROWS = 4277
EXPECTED_ROWS_TOLERANCE = 0   # exact. Widen only with a logged decision.

# ^SP500-10 (the GICS Energy code, and the one that would match the other ten) returns
# HTTP 404 from Yahoo. ^GSPE is the S&P 500 Energy index and is used in its place.
# This substitution is our choice, not the reference's.
ENERGY_SUBSTITUTION = {
    "requested": "^SP500-10",
    "used": "^GSPE",
    "reason": "^SP500-10 returns HTTP 404 from Yahoo Finance (verified 2026-08-13)",
}


class ProvenanceError(RuntimeError):
    """Raised when data cannot be proven to be what it claims to be."""


# ------------------------------------------------------------------ download
def _sidecar_path(p: Path) -> Path:
    return p.with_suffix(p.suffix + ".provenance.json")


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def download_one(ticker: str, force: bool = False) -> Path:
    """Download one ticker to data/raw/. Writes a provenance sidecar. Never falls back."""
    import yfinance as yf

    out = RAW / f"{ticker.replace('^', '')}.csv"
    if out.exists() and _sidecar_path(out).exists() and not force:
        return out

    RAW.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = yf.download(ticker, start=START, end="2022-01-01", progress=False,
                         auto_adjust=False, threads=False)

    if df is None or len(df) == 0:
        raise ProvenanceError(
            f"{ticker}: Yahoo returned no data. NOT falling back to a cache or a "
            f"substitute -- fix the ticker or the network and re-run.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if PRICE_FIELD not in df.columns:
        raise ProvenanceError(f"{ticker}: no '{PRICE_FIELD}' column, got {list(df.columns)}")

    s = df[PRICE_FIELD].dropna()
    if s.empty:
        raise ProvenanceError(f"{ticker}: '{PRICE_FIELD}' is entirely NaN")

    s.to_frame(name=PRICE_FIELD).to_csv(out)
    _sidecar_path(out).write_text(json.dumps({
        "ticker": ticker,
        "source": "Yahoo Finance via yfinance",
        "yfinance_version": yf.__version__,
        "price_field": PRICE_FIELD,
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "requested_start": START,
        "requested_end": END,
        "rows": int(len(s)),
        "first_date": str(s.index[0].date()),
        "last_date": str(s.index[-1].date()),
        "sha256": _sha256(out),
        "is_synthetic": False,
    }, indent=2), encoding="utf-8")
    return out


def _load_one(ticker: str) -> pd.Series:
    """Load one cached ticker, verifying its provenance sidecar against the file."""
    p = RAW / f"{ticker.replace('^', '')}.csv"
    sc = _sidecar_path(p)
    if not p.exists():
        raise ProvenanceError(f"{ticker}: {p} missing. Run src/data.py first.")
    if not sc.exists():
        raise ProvenanceError(
            f"{ticker}: provenance sidecar {sc.name} missing. Refusing to load data "
            f"that cannot prove where it came from.")

    prov = json.loads(sc.read_text(encoding="utf-8"))
    if prov.get("is_synthetic") is not False:
        raise ProvenanceError(f"{ticker}: sidecar does not assert real data: {prov}")
    if prov.get("ticker") != ticker:
        raise ProvenanceError(
            f"sidecar ticker mismatch: file says {prov.get('ticker')!r}, asked {ticker!r}")
    actual = _sha256(p)
    if prov.get("sha256") != actual:
        raise ProvenanceError(
            f"{ticker}: {p.name} changed on disk since download "
            f"(sha256 {actual[:12]} != recorded {str(prov.get('sha256'))[:12]}). "
            f"Re-run with --force rather than trusting it.")

    s = pd.read_csv(p, index_col=0, parse_dates=True)[PRICE_FIELD]
    if len(s) != prov["rows"]:
        raise ProvenanceError(
            f"{ticker}: {len(s)} rows on disk vs {prov['rows']} recorded at download")
    s.name = ticker
    return s


# ------------------------------------------------------------------ panel build
def build_panel(force: bool = False) -> dict:
    """Download (if needed), align on the intersection of trading days, derive features.

    Returns a dict of numpy arrays and the provenance record. Every assertion that
    could mask a data problem is made here, loudly, before anything downstream runs.
    """
    for t in ALL_TICKERS:
        download_one(t, force=force)

    series = {t: _load_one(t) for t in ALL_TICKERS}

    # --- alignment: strict intersection of trading days, never a fill -------------
    common = None
    for s in series.values():
        idx = s.index
        common = idx if common is None else common.intersection(idx)
    common = common.sort_values()
    common = common[(common >= pd.Timestamp(START)) & (common <= pd.Timestamp(END))]

    per_ticker_rows = {t: int(len(s)) for t, s in series.items()}
    dropped = {t: int(len(s.index.difference(common))) for t, s in series.items()}

    if len(common) == 0:
        raise ProvenanceError("empty intersection of trading days across the universe")
    if abs(len(common) - EXPECTED_ROWS) > EXPECTED_ROWS_TOLERANCE:
        raise ProvenanceError(
            f"aligned row count {len(common)} != expected {EXPECTED_ROWS}.\n"
            f"  per-ticker rows: {per_ticker_rows}\n"
            f"  Yahoo's history has changed, or the window moved. Investigate and "
            f"update EXPECTED_ROWS deliberately -- do not silently accept a new count, "
            f"it shifts every downstream number.")

    prices = pd.DataFrame({t: series[t].reindex(common) for t in SECTOR_TICKERS})
    market = series[MARKET_TICKER].reindex(common)
    vix = series[VIX_TICKER].reindex(common)

    if prices.isna().any().any() or market.isna().any() or vix.isna().any():
        raise ProvenanceError("NaNs after alignment -- intersection logic is wrong")
    if (prices <= 0).any().any():
        raise ProvenanceError("non-positive prices; log returns would be undefined")

    # --- returns ------------------------------------------------------------------
    # r_t = log(P_t / P_{t-1}); row 0 has no predecessor and is dropped everywhere.
    log_ret = np.log(prices / prices.shift(1))
    mkt_ret = np.log(market / market.shift(1))

    # --- the three market-regime features (paper 5.1) ------------------------------
    vol20 = mkt_ret.rolling(20).std()
    vol60 = mkt_ret.rolling(60).std()
    ratio = vol20 / vol60
    feats_raw = pd.DataFrame({"vol20": vol20, "vol20_over_vol60": ratio, "vix": vix})

    # Standardised on an EXPANDING window (paper: "to prevent information leakage").
    # Expanding statistics at t use data up to and including t -- no future data.
    mu = feats_raw.expanding(min_periods=60).mean()
    sd = feats_raw.expanding(min_periods=60).std()
    feats = (feats_raw - mu) / sd.replace(0.0, np.nan)

    # --- first usable row: everything warm ----------------------------------------
    valid = (log_ret.notna().all(axis=1) & feats.notna().all(axis=1))
    first = int(np.argmax(valid.to_numpy()))
    if not valid.to_numpy()[first:].all():
        gaps = common[first:][~valid.to_numpy()[first:]]
        raise ProvenanceError(f"interior NaNs after warm-up at {list(gaps[:5])}")

    dates = common[first:]
    if dates[0] > pd.Timestamp(PAPER_START):
        pass  # expected: warm-up consumes 2005
    if dates[0] > pd.Timestamp("2006-01-05"):
        raise ProvenanceError(
            f"warm-up over-consumes: first usable date {dates[0].date()} is after "
            f"2006-01-05, so the paper's 2006 start is not fully covered")

    provenance = {
        "source": "Yahoo Finance via yfinance",
        "is_synthetic": False,
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "universe": "S&P 500 sector INDICES (not ETFs)",
        "sectors": {code: {"ticker": t, "label": lab} for code, (t, lab) in SECTORS.items()},
        "market_ticker": MARKET_TICKER,
        "vix_ticker": VIX_TICKER,
        "price_field": PRICE_FIELD,
        "energy_substitution": ENERGY_SUBSTITUTION,
        "requested_window": [START, END],
        "per_ticker_rows": per_ticker_rows,
        "rows_dropped_by_intersection": dropped,
        "aligned_rows": int(len(common)),
        "expected_rows_asserted": EXPECTED_ROWS,
        "usable_rows_after_warmup": int(len(dates)),
        "first_usable_date": str(dates[0].date()),
        "last_date": str(dates[-1].date()),
        "warmup_rows_consumed": first,
    }

    return {
        "dates": dates,
        "tickers": SECTOR_TICKERS,
        "labels": [lab for _, lab in SECTORS.values()],
        "prices": prices.loc[dates].to_numpy(dtype=np.float64),
        "log_returns": log_ret.loc[dates].to_numpy(dtype=np.float64),
        "market_log_returns": mkt_ret.loc[dates].to_numpy(dtype=np.float64),
        "features": feats.loc[dates].to_numpy(dtype=np.float64),
        "feature_names": list(feats.columns),
        "provenance": provenance,
    }


def print_provenance(panel: dict) -> None:
    """Print provenance loudly. Called on every load -- this is not optional output."""
    p = panel["provenance"]
    line = "=" * 78
    print(line)
    print("DATA PROVENANCE  (asserted at load)")
    print(line)
    print(f"  source              : {p['source']}")
    print(f"  synthetic           : {p['is_synthetic']}   <-- must be False")
    print(f"  universe            : {p['universe']}")
    print(f"  price field         : {p['price_field']}")
    print(f"  requested window    : {p['requested_window'][0]} -> {p['requested_window'][1]}")
    print(f"  aligned rows        : {p['aligned_rows']} (asserted == {p['expected_rows_asserted']})")
    print(f"  warm-up consumed    : {p['warmup_rows_consumed']} rows")
    print(f"  usable rows         : {p['usable_rows_after_warmup']}  "
          f"{p['first_usable_date']} -> {p['last_date']}")
    print(f"  energy substitution : {p['energy_substitution']['requested']} -> "
          f"{p['energy_substitution']['used']}")
    print(f"                        ({p['energy_substitution']['reason']})")
    drops = {k: v for k, v in p["rows_dropped_by_intersection"].items() if v}
    print(f"  rows dropped by intersection: {drops if drops else 'none'}")
    print(f"  assets ({len(panel['tickers'])}):")
    for code, meta in p["sectors"].items():
        print(f"     GICS {code}  {meta['ticker']:<11} {meta['label']}")
    print(line)


def load_panel(force: bool = False, quiet: bool = False) -> dict:
    panel = build_panel(force=force)
    if not quiet:
        print_provenance(panel)
    return panel


def save_panel(panel: dict) -> Path:
    """Persist as .npz plus a SEPARATE provenance JSON (attrs do not survive round-trips)."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = PROCESSED / "panel.npz"
    np.savez_compressed(
        out,
        dates=np.array([str(d.date()) for d in panel["dates"]]),
        tickers=np.array(panel["tickers"]),
        labels=np.array(panel["labels"]),
        prices=panel["prices"],
        log_returns=panel["log_returns"],
        market_log_returns=panel["market_log_returns"],
        features=panel["features"],
        feature_names=np.array(panel["feature_names"]),
    )
    (PROCESSED / "panel.provenance.json").write_text(
        json.dumps(panel["provenance"], indent=2), encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="re-download, ignore cache")
    args = ap.parse_args()

    panel = load_panel(force=args.force)
    out = save_panel(panel)

    n_days, n_assets = panel["log_returns"].shape
    print(f"\nshapes: prices {panel['prices'].shape}  log_returns {(n_days, n_assets)}  "
          f"features {panel['features'].shape}")
    print(f"saved   {out.relative_to(ROOT)} + panel.provenance.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
