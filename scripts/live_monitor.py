"""
Live Portfolio Monitor
======================
Reads your latest uploaded positions (from outputs/ CSV) and tracks
live intraday P&L using real-time Yahoo Finance quotes.

Refreshes every 30 seconds in your terminal.

Usage
-----
  .venv/bin/python scripts/live_monitor.py             # auto-picks latest CSV
  .venv/bin/python scripts/live_monitor.py --refresh 10  # refresh every 10s
  .venv/bin/python scripts/live_monitor.py --once        # print once and exit

What it shows
─────────────
  • Entry prices  : previous day's close (when you uploaded)
  • Live prices   : real-time quote from Yahoo Finance
  • Intraday P&L  : estimated profit/loss since your positions were set
  • Running total : cumulative notional P&L in USD
"""

import argparse
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

# ── Paths ───────────────────────────────────────────────────────────────────
SCRIPT_DIR  = Path(__file__).parent
REPO_DIR    = SCRIPT_DIR.parent
OUTPUTS_DIR = REPO_DIR / "outputs"
STORES_DIR  = REPO_DIR / "stores"

TOTAL_CAPITAL = 1_000_000   # must match strategy_runner.py

IST = ZoneInfo("Asia/Kolkata")
ET  = ZoneInfo("America/New_York")


# ── Helpers ─────────────────────────────────────────────────────────────────

def market_status() -> str:
    """Return current US market status as a string."""
    now_et = datetime.now(ET)
    h, m   = now_et.hour, now_et.minute
    minute  = h * 60 + m
    day     = now_et.weekday()           # 0=Mon … 4=Fri

    if day >= 5:
        return "🔴 CLOSED (weekend)"
    if minute < 4 * 60:                  # before 4:00 AM
        return "🔴 CLOSED (overnight)"
    if minute < 9 * 60 + 30:            # 4:00–9:30 AM
        return "🟡 PRE-MARKET"
    if minute < 16 * 60:                 # 9:30–4:00 PM
        return "🟢 OPEN"
    return "🔴 AFTER-HOURS"


def load_latest_positions() -> pd.DataFrame:
    """Load the most-recently generated targets CSV."""
    csvs = sorted(OUTPUTS_DIR.glob("qrt_academy_*.csv"))
    if not csvs:
        raise FileNotFoundError(
            f"No targets CSV found in {OUTPUTS_DIR}. "
            "Run strategy_runner.py first."
        )
    latest = csvs[-1]
    df = pd.read_csv(latest)
    print(f"Loaded positions from: {latest.name}")
    return df, latest.name


def fetch_entry_prices(tickers: list[str]) -> pd.Series:
    """
    Get the previous close price for each ticker.
    This is your 'entry price' — the price when you set your positions.
    """
    data = yf.download(
        tickers, period="2d", interval="1d",
        auto_adjust=True, progress=False, threads=False
    )
    if isinstance(data.columns, pd.MultiIndex):
        close = data["Close"].iloc[-2]   # second-to-last = previous day's close
    else:
        close = data["Close"].iloc[-2]
    return close


def fetch_live_prices(tickers: list[str]) -> pd.Series:
    """
    Fetch latest available price for each ticker.
    During market hours: live price.
    Outside hours: last close.
    """
    data = yf.download(
        tickers, period="1d", interval="1m",
        auto_adjust=True, progress=False, threads=False
    )
    if data.empty:
        # fallback to daily close
        data = yf.download(tickers, period="2d", interval="1d",
                           auto_adjust=True, progress=False, threads=False)
        if isinstance(data.columns, pd.MultiIndex):
            return data["Close"].iloc[-1]
        return data["Close"].iloc[-1]

    if isinstance(data.columns, pd.MultiIndex):
        return data["Close"].iloc[-1]
    return data["Close"].iloc[-1]


def clear():
    os.system("clear" if os.name == "posix" else "cls")


def render(positions_df: pd.DataFrame, entry_prices: pd.Series,
           filename: str, refresh: int):
    """Fetch live prices, compute P&L, print dashboard."""
    tickers = positions_df["ticker"].tolist()

    try:
        live = fetch_live_prices(tickers)
    except Exception as e:
        print(f"  ⚠ Could not fetch live prices: {e}")
        return

    now_ist = datetime.now(IST).strftime("%Y-%m-%d  %H:%M:%S IST")
    now_et  = datetime.now(ET).strftime("%H:%M ET")
    status  = market_status()

    clear()
    print("=" * 72)
    print(f"  QRT Academy — Live Portfolio Monitor          {now_ist}")
    print(f"  File: {filename:<35}   {now_et}  {status}")
    print("=" * 72)

    total_pnl_usd   = 0.0
    total_long_usd  = 0.0
    total_short_usd = 0.0

    rows = []
    for _, row in positions_df.iterrows():
        ticker   = row["ticker"]
        notional = row["target_notional"]          # USD at entry
        weight   = notional / TOTAL_CAPITAL

        entry = entry_prices.get(ticker, float("nan"))
        live_price = live.get(ticker, float("nan"))

        if pd.isna(entry) or pd.isna(live_price) or entry == 0:
            pct_chg = float("nan")
            pnl_usd = float("nan")
        else:
            pct_chg = (live_price - entry) / entry * 100
            # Long: profit if price goes up; Short: profit if price goes down
            pnl_usd = notional * (live_price - entry) / entry

        if notional > 0:
            total_long_usd += notional
            side = "LONG "
            side_emoji = "🟢"
        else:
            total_short_usd += abs(notional)
            side = "SHORT"
            side_emoji = "🔴"

        if not pd.isna(pnl_usd):
            total_pnl_usd += pnl_usd

        rows.append({
            "emoji":   side_emoji,
            "ticker":  ticker,
            "side":    side,
            "weight":  weight,
            "entry":   entry,
            "live":    live_price,
            "pct_chg": pct_chg,
            "pnl_usd": pnl_usd,
        })

    # Sort: biggest P&L contributors first
    rows.sort(key=lambda r: abs(r["pnl_usd"]) if not pd.isna(r["pnl_usd"]) else 0,
              reverse=True)

    # Header
    print(f"\n  {'':2} {'Ticker':<8} {'Side':<6} {'Weight':>7}  "
          f"{'Entry':>8}  {'Live':>8}  {'Chg%':>7}  {'P&L ($)':>9}")
    print("  " + "─" * 68)

    for r in rows:
        pct_str = f"{r['pct_chg']:+.2f}%" if not pd.isna(r["pct_chg"]) else "  N/A  "
        pnl_str = f"${r['pnl_usd']:+,.0f}" if not pd.isna(r["pnl_usd"]) else "  N/A  "
        arrow   = "▲" if not pd.isna(r["pct_chg"]) and r["pct_chg"] > 0 else "▼"

        print(f"  {r['emoji']} {r['ticker']:<8} {r['side']:<6} "
              f"{r['weight']:>+6.1%}  "
              f"{r['entry']:>8.2f}  {r['live']:>8.2f}  "
              f"{pct_str:>7}  {pnl_str:>9}")

    # Summary
    print("  " + "─" * 68)
    pnl_color = "📈" if total_pnl_usd >= 0 else "📉"
    pnl_pct   = total_pnl_usd / TOTAL_CAPITAL * 100

    print(f"\n  {pnl_color}  Total intraday P&L : ${total_pnl_usd:+,.2f}  "
          f"({pnl_pct:+.4f}%  on ${TOTAL_CAPITAL:,} book)")
    print(f"  📊  Long book        : ${total_long_usd:,.0f}")
    print(f"  📊  Short book       : ${total_short_usd:,.0f}")
    print(f"\n  ⚠  This is an ESTIMATE based on your last upload.")
    print(f"     QSec updates your official P&L after US market close (1:30 AM IST).")
    print(f"\n  🔄  Refreshing every {refresh}s — press Ctrl+C to stop.")
    print("=" * 72)


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Live portfolio monitor")
    parser.add_argument("--refresh", type=int, default=30,
                        help="Refresh interval in seconds (default: 30)")
    parser.add_argument("--once", action="store_true",
                        help="Print once and exit (no loop)")
    args = parser.parse_args()

    positions_df, filename = load_latest_positions()
    tickers = positions_df["ticker"].tolist()

    print(f"Fetching entry prices for {len(tickers)} tickers…")
    entry_prices = fetch_entry_prices(tickers)

    if args.once:
        render(positions_df, entry_prices, filename, args.refresh)
        return

    print(f"Starting live monitor (refresh every {args.refresh}s)…")
    try:
        while True:
            render(positions_df, entry_prices, filename, args.refresh)
            time.sleep(args.refresh)
    except KeyboardInterrupt:
        print("\n\nMonitor stopped.")


if __name__ == "__main__":
    main()
