"""
Smart Auto-Upload — QRT Academy
================================
Runs every weekday before market open (via cron). Checks recent P&L and
only uploads if the strategy hasn't been losing too much.

Circuit-breaker rules (all configurable at the top):
  1. Single-day loss  > DAILY_LOSS_LIMIT   → skip today (1 bad day)
  2. Rolling N-day PnL < ROLLING_LOSS_LIMIT → skip today (sustained losses)
  3. Consecutive losing days >= MAX_CONSEC_LOSSES → skip today (losing streak)

On skip: logs the reason and exits 0 (cron won't retry).
On upload: runs strategy_runner.py --upload.

Usage
-----
  .venv/bin/python scripts/smart_upload.py                    # dry-run check
  .venv/bin/python scripts/smart_upload.py --upload           # real upload
  .venv/bin/python scripts/smart_upload.py --upload --tickers 50
"""

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

# ── Paths ────────────────────────────────────────────────────────────────────
SCRIPT_DIR    = Path(__file__).parent
REPO_DIR      = SCRIPT_DIR.parent
OUTPUTS_DIR   = REPO_DIR / "outputs"
LOG_FILE      = OUTPUTS_DIR / "smart_upload.log"
STATE_FILE    = OUTPUTS_DIR / "upload_state.csv"   # tracks daily P&L history

TOTAL_CAPITAL = 1_000_000

IST = ZoneInfo("Asia/Kolkata")

# ── Circuit-breaker thresholds (edit these) ───────────────────────────────────
DAILY_LOSS_LIMIT    = -0.03    # -3%  : skip if yesterday lost > 3%
ROLLING_DAYS        = 5        # look back this many trading days
ROLLING_LOSS_LIMIT  = -0.07   # -7%  : skip if last 5 days cumulative > -7%
MAX_CONSEC_LOSSES   = 3        # skip if 3 or more consecutive losing days
RESUME_AFTER_SKIP   = 1        # auto-resume after this many skipped days


# ── Logging ──────────────────────────────────────────────────────────────────

def log(msg: str, also_print: bool = True):
    ts  = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    line = f"[{ts}]  {msg}"
    if also_print:
        print(line)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


# ── P&L estimation ───────────────────────────────────────────────────────────

def estimate_pnl_for_csv(csv_path: Path, price_data: pd.DataFrame) -> float | None:
    """
    Given a targets CSV and a price DataFrame (MultiIndex Close/Open/...),
    estimate the 1-day dollar P&L of that submission.
    Returns None if data is unavailable.
    """
    try:
        positions = pd.read_csv(csv_path)
        close = price_data["Close"] if isinstance(price_data.columns, pd.MultiIndex) else price_data

        total_pnl = 0.0
        for _, row in positions.iterrows():
            ticker   = row["ticker"]
            notional = row["target_notional"]
            if ticker not in close.columns or len(close[ticker].dropna()) < 3:
                continue
            # entry = close before the session, yest_close = session close
            c = close[ticker].dropna()
            if len(c) < 3:
                continue
            entry      = float(c.iloc[-3])
            yest_close = float(c.iloc[-2])
            if entry == 0 or np.isnan(entry) or np.isnan(yest_close):
                continue
            pct = (yest_close - entry) / entry
            total_pnl += notional * pct

        return total_pnl / TOTAL_CAPITAL   # as fraction

    except Exception as e:
        log(f"  ⚠ P&L estimation failed for {csv_path.name}: {e}")
        return None


def load_recent_pnl(n_days: int = ROLLING_DAYS) -> list[float]:
    """
    Load the last n_days of estimated daily P&L from STATE_FILE,
    falling back to live Yahoo Finance estimates if the file is missing/short.
    """
    # Try state file first (fast path)
    if STATE_FILE.exists():
        state = pd.read_csv(STATE_FILE, parse_dates=["date"])
        state = state.sort_values("date").tail(n_days)
        if len(state) >= 1:
            return state["pnl_frac"].tolist()

    # Cold start: estimate from the last N uploaded CSVs
    csvs = sorted(OUTPUTS_DIR.glob("qrt_academy_*.csv"))
    if not csvs:
        return []

    recent_csvs = csvs[-n_days:]
    all_tickers = set()
    for c in recent_csvs:
        try:
            df = pd.read_csv(c)
            all_tickers.update(df["ticker"].tolist())
        except Exception:
            pass

    if not all_tickers:
        return []

    tickers = sorted(all_tickers)
    log(f"  Fetching {len(tickers)} tickers for P&L history…")
    try:
        price_data = yf.download(
            tickers, period="10d", interval="1d",
            auto_adjust=True, progress=False, threads=False
        )
    except Exception as e:
        log(f"  ⚠ Yahoo Finance error: {e}")
        return []

    pnl_list = []
    for csv_path in recent_csvs:
        pnl = estimate_pnl_for_csv(csv_path, price_data)
        if pnl is not None:
            pnl_list.append(pnl)

    return pnl_list


def record_pnl(pnl_frac: float):
    """Append today's estimated P&L to the state file."""
    today = datetime.now(IST).strftime("%Y-%m-%d")
    row   = pd.DataFrame([{"date": today, "pnl_frac": pnl_frac}])
    if STATE_FILE.exists():
        existing = pd.read_csv(STATE_FILE, parse_dates=["date"])
        # Avoid duplicate entries for today
        existing = existing[existing["date"].astype(str) != today]
        row = pd.concat([existing, row], ignore_index=True)
    row.to_csv(STATE_FILE, index=False)


# ── Circuit breaker ───────────────────────────────────────────────────────────

def check_circuit_breaker(pnl_history: list[float]) -> tuple[bool, str]:
    """
    Returns (should_skip, reason).
    True = skip upload today.
    """
    if not pnl_history:
        return False, "No P&L history — uploading (first run)."

    last       = pnl_history[-1]
    rolling    = sum(pnl_history[-ROLLING_DAYS:])
    consec     = 0
    for p in reversed(pnl_history):
        if p < 0:
            consec += 1
        else:
            break

    log(f"  Yesterday P&L  : {last:+.2%}")
    log(f"  {ROLLING_DAYS}-day cumulative : {rolling:+.2%}")
    log(f"  Consecutive losses : {consec}")

    if last < DAILY_LOSS_LIMIT:
        return True, (
            f"Single-day loss too large ({last:+.2%} < {DAILY_LOSS_LIMIT:.0%}). "
            "Skipping today to protect capital."
        )

    if rolling < ROLLING_LOSS_LIMIT:
        return True, (
            f"Rolling {ROLLING_DAYS}-day loss too large ({rolling:+.2%} < {ROLLING_LOSS_LIMIT:.0%}). "
            "Sitting out today."
        )

    if consec >= MAX_CONSEC_LOSSES:
        return True, (
            f"{consec} consecutive losing days. Pausing for 1 day to let the market settle."
        )

    return False, "All checks passed — uploading."


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Smart auto-upload with circuit breaker")
    parser.add_argument("--upload",  action="store_true", help="Actually upload (default: dry-run check)")
    parser.add_argument("--tickers", type=int, default=3000, help="Universe size (default: 3000)")
    parser.add_argument("--force",   action="store_true", help="Override circuit breaker and upload anyway")
    args = parser.parse_args()

    log("=" * 60)
    log("QRT Smart Upload — circuit-breaker check")
    log("=" * 60)

    # ── 1. Load recent P&L ────────────────────────────────────────────────────
    log("Loading recent P&L history…")
    pnl_history = load_recent_pnl(ROLLING_DAYS)

    # ── 2. Circuit-breaker check ──────────────────────────────────────────────
    skip, reason = check_circuit_breaker(pnl_history)

    if skip and not args.force:
        log(f"\n🛑  SKIP: {reason}")
        log("  Run with --force to override.\n")
        return   # exit 0 — cron won't retry

    if skip and args.force:
        log(f"\n⚠  Circuit breaker would have fired: {reason}")
        log("  --force override active — uploading anyway.\n")
    else:
        log(f"\n✅  {reason}\n")

    # ── 3. Run strategy + upload ──────────────────────────────────────────────
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "strategy_runner.py"),
        "--tickers", str(args.tickers),
    ]
    if args.upload:
        cmd.append("--upload")
    else:
        log("  (dry-run: not passing --upload — positions generated but not sent)")

    log(f"Running: {' '.join(cmd)}\n")
    result = subprocess.run(cmd, capture_output=False)

    if result.returncode == 0:
        log("\n✓ Strategy run complete.")
        # Record yesterday's estimated P&L into state file for next time
        if pnl_history:
            record_pnl(pnl_history[-1])
    else:
        log(f"\n✗ Strategy runner exited with code {result.returncode}.")

    log("=" * 60 + "\n")


if __name__ == "__main__":
    main()
