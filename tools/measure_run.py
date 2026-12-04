#!/usr/bin/env python
"""
Measure real throughput from the live replication run and extrapolate the total.

Replaces the contended 2026-08-13 estimate (12-16 h) with a figure measured on this
machine, from this run. Waits for window 0's five agents to finish, reads the window
wall-clock the backtest prints, and extrapolates. Appends its findings to the run log so
progress and the ETA live in one place.

Usage:  .venv/bin/python tools/measure_run.py &
"""

import json
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "results" / "logs" / "replication_main.log"
OUT = ROOT / "results" / "tables" / "throughput_clean.json"
PROV = ROOT / "results" / "backtests" / "main" / "RUN-PROVENANCE.json"

N_WINDOWS, N_SEEDS = 10, 5
TIMESTEPS_PER_AGENT = 7_500_000
WINDOW_RE = re.compile(r"window training wall-clock ([\d.]+) min")


def note(msg: str) -> None:
    line = f"\n[measure_run] {datetime.now().strftime('%H:%M:%S')}  {msg}\n"
    with LOG.open("a") as f:
        f.write(line)
    print(line.strip(), flush=True)


def main() -> int:
    while not LOG.exists():
        time.sleep(10)

    seen = 0
    times = []
    while seen < N_WINDOWS:
        text = LOG.read_text(errors="ignore")
        found = [float(m) for m in WINDOW_RE.findall(text)]
        if len(found) > seen:
            times = found
            seen = len(found)
            per_window = times[-1]
            mean_window = sum(times) / len(times)

            # 5 seeds run concurrently, so one window == one batch of 5 agents
            per_agent_s = per_window * 60.0
            rate_per_agent = TIMESTEPS_PER_AGENT / per_agent_s
            aggregate = rate_per_agent * N_SEEDS
            remaining = (N_WINDOWS - seen) * mean_window
            eta = datetime.now() + timedelta(minutes=remaining)

            payload = {
                "measured_from": "live replication run, tag=main",
                "contention": json.loads(PROV.read_text()).get("CONTENDED")
                if PROV.exists() else "unknown",
                "windows_complete": seen,
                "window_wall_clock_min": times,
                "mean_window_min": mean_window,
                "per_agent_seconds": per_agent_s,
                "per_agent_timesteps_per_s": rate_per_agent,
                "aggregate_timesteps_per_s_5_concurrent": aggregate,
                "projected_total_hours": (mean_window * N_WINDOWS) / 60.0,
                "remaining_minutes": remaining,
                "eta_local": eta.strftime("%Y-%m-%d %H:%M"),
                "supersedes": ("the 12-16 h estimate extrapolated from contended "
                               "measurements on 2026-08-13"),
            }
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps(payload, indent=2))

            if seen == 1:
                note(f"FIRST WINDOW COMPLETE — measured on this machine, not extrapolated "
                     f"from the contended 2026-08-13 figures.\n"
                     f"    window 0 wall-clock : {per_window:.1f} min for 5 concurrent agents\n"
                     f"    per agent           : {per_agent_s/60:.1f} min "
                     f"({rate_per_agent:,.0f} timesteps/s)\n"
                     f"    aggregate           : {aggregate:,.0f} timesteps/s\n"
                     f"    PROJECTED TOTAL     : {payload['projected_total_hours']:.1f} h "
                     f"(vs the 12-16 h contended estimate)\n"
                     f"    ETA                 : {payload['eta_local']}")
            else:
                note(f"window {seen-1}/10 done ({per_window:.1f} min). "
                     f"mean {mean_window:.1f} min/window. "
                     f"{remaining/60:.1f} h remaining, ETA {payload['eta_local']}")
        time.sleep(30)

    note("ALL 10 WINDOWS COMPLETE.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
