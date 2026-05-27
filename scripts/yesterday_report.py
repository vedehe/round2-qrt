"""
Yesterday's P&L Report
======================
Shows how your uploaded positions performed during yesterday's trading session.

Uses the latest uploaded targets CSV to compute per-position and total P&L
based on yesterday's open/close vs the previous day's close (your entry price).

Usage
-----
  .venv/bin/python scripts/yesterday_report.py             # auto-picks latest CSV
  .venv/bin/python scripts/yesterday_report.py --csv outputs/qrt_academy_IND20_xyz.csv
"""

import argparse
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

# ── Paths ────────────────────────────────────────────────────────────────────
SCRIPT_DIR    = Path(__file__).parent
REPO_DIR      = SCRIPT_DIR.parent
OUTPUTS_DIR   = REPO_DIR / "outputs"
TOTAL_CAPITAL = 1_000_000   # must match strategy_runner.py

IST = ZoneInfo("Asia/Kolkata")


# ── Helpers ──────────────────────────────────────────────────────────────────

def load_positions(csv_path: Path | None) -> tuple[pd.DataFrame, str]:
    if csv_path:
        df = pd.read_csv(csv_path)
        return df, csv_path.name
    csvs = sorted(OUTPUTS_DIR.glob("qrt_academy_*.csv"))
    if not csvs:
        raise FileNotFoundError(
            f"No targets CSV found in {OUTPUTS_DIR}. Run strategy_runner.py first."
        )
    latest = csvs[-1]
    return pd.read_csv(latest), latest.name


def fetch_prices(tickers: list[str]) -> pd.DataFrame:
    """Download last 5 trading days of daily OHLCV for all tickers."""
    print(f"Fetching prices for {len(tickers)} tickers…")
    data = yf.download(
        tickers, period="5d", interval="1d",
        auto_adjust=True, progress=False, threads=False
    )
    if data.empty:
        raise RuntimeError("Yahoo Finance returned no data. Check your internet connection.")
    return data


def main():
    parser = argparse.ArgumentParser(description="Yesterday's P&L report")
    parser.add_argument("--csv", type=Path, default=None,
                        help="Path to targets CSV (default: latest in outputs/)")
    args = parser.parse_args()

    positions_df, filename = load_positions(args.csv)
    tickers = positions_df["ticker"].tolist()

    data = fetch_prices(tickers)

    # Extract OHLCV for each ticker
    if isinstance(data.columns, pd.MultiIndex):
        close  = data["Close"]
        open_  = data["Open"]
        high   = data["High"]
        low    = data["Low"]
        volume = data["Volume"]
    else:
        # Single ticker edge case
        close  = data[["Close"]].rename(columns={"Close": tickers[0]})
        open_  = data[["Open"]].rename(columns={"Open": tickers[0]})
        high   = data[["High"]].rename(columns={"High": tickers[0]})
        low    = data[["Low"]].rename(columns={"Low": tickers[0]})
        volume = data[["Volume"]].rename(columns={"Volume": tickers[0]})

    # We need at least 3 rows: entry day, yesterday, today (optional)
    if len(close) < 2:
        print("Not enough price history to compute yesterday's P&L.")
        return

    entry_row = close.iloc[-2]      # entry = the close before yesterday (when positions were set)
    yest_open  = open_.iloc[-1]     # yesterday's open
    yest_close = close.iloc[-1]     # yesterday's close
    yest_high  = high.iloc[-1]
    yest_low   = low.iloc[-1]
    entry_date = close.index[-2].strftime("%Y-%m-%d")
    yest_date  = close.index[-1].strftime("%Y-%m-%d")

    # If we have 3+ rows, use day[-3] as entry and day[-2] as yesterday
    if len(close) >= 3:
        entry_row  = close.iloc[-3]
        yest_open  = open_.iloc[-2]
        yest_close = close.iloc[-2]
        yest_high  = high.iloc[-2]
        yest_low   = low.iloc[-2]
        entry_date = close.index[-3].strftime("%Y-%m-%d")
        yest_date  = close.index[-2].strftime("%Y-%m-%d")

    # Build per-position P&L
    rows = []
    total_pnl   = 0.0
    total_long  = 0.0
    total_short = 0.0

    for _, pos in positions_df.iterrows():
        ticker   = pos["ticker"]
        notional = pos["target_notional"]

        entry = float(entry_row.get(ticker, float("nan")))
        yc    = float(yest_close.get(ticker, float("nan")))
        yo    = float(yest_open.get(ticker, float("nan")))
        yh    = float(yest_high.get(ticker, float("nan")))
        yl    = float(yest_low.get(ticker, float("nan")))

        if pd.isna(entry) or pd.isna(yc) or entry == 0:
            pct_chg = float("nan")
            pnl_usd = float("nan")
        else:
            pct_chg = (yc - entry) / entry * 100
            pnl_usd = notional * (yc - entry) / entry

        side = "LONG " if notional > 0 else "SHORT"
        if notional > 0:
            total_long += abs(notional)
        else:
            total_short += abs(notional)

        if not pd.isna(pnl_usd):
            total_pnl += pnl_usd

        rows.append({
            "ticker":   ticker,
            "side":     side,
            "notional": notional,
            "entry":    entry,
            "open":     yo,
            "close":    yc,
            "high":     yh,
            "low":      yl,
            "pct_chg":  pct_chg,
            "pnl_usd":  pnl_usd,
        })

    # Sort by absolute P&L contribution
    rows.sort(key=lambda r: abs(r["pnl_usd"]) if not pd.isna(r["pnl_usd"]) else 0,
              reverse=True)

    # ── Print report ─────────────────────────────────────────────────────────
    now_ist = datetime.now(IST).strftime("%Y-%m-%d  %H:%M:%S IST")

    print()
    print("=" * 80)
    print(f"  QRT Academy — Yesterday's P&L Report              {now_ist}")
    print(f"  File  : {filename}")
    print(f"  Entry : {entry_date} close   |   Session : {yest_date}")
    print("=" * 80)

    header = (f"  {'Ticker':<8} {'Side':<6} {'Notional':>10}  "
              f"{'Entry':>8}  {'Open':>8}  {'Close':>8}  {'High':>8}  {'Low':>8}  "
              f"{'Chg%':>7}  {'P&L ($)':>10}")
    print(header)
    print("  " + "─" * 76)

    for r in rows:
        pct_str = f"{r['pct_chg']:+.2f}%" if not pd.isna(r["pct_chg"]) else "  N/A  "
        pnl_str = f"${r['pnl_usd']:+,.0f}" if not pd.isna(r["pnl_usd"]) else "  N/A  "
        emoji   = "🟢" if r["notional"] > 0 else "🔴"
        win     = ""
        if not pd.isna(r["pnl_usd"]):
            win = "✓" if r["pnl_usd"] > 0 else "✗"

        print(f"  {emoji} {r['ticker']:<7} {r['side']:<6} {r['notional']:>+10,.0f}  "
              f"{r['entry']:>8.2f}  {r['open']:>8.2f}  {r['close']:>8.2f}  "
              f"{r['high']:>8.2f}  {r['low']:>8.2f}  "
              f"{pct_str:>7}  {pnl_str:>10}  {win}")

    print("  " + "─" * 76)

    pnl_emoji = "📈" if total_pnl >= 0 else "📉"
    pnl_pct   = total_pnl / TOTAL_CAPITAL * 100
    result    = "PROFIT" if total_pnl >= 0 else "LOSS"

    print(f"\n  {pnl_emoji}  Yesterday's Total P&L  : ${total_pnl:+,.2f}  ({pnl_pct:+.4f}%)  ← {result}")
    print(f"  📊  Long book            : ${total_long:,.0f}")
    print(f"  📊  Short book           : ${total_short:,.0f}")
    print(f"  📊  Net book             : ${total_capital_deployed(rows):+,.0f}")
    print()
    print("  ⓘ  This is an estimate using Yahoo Finance daily bars.")
    print("     Your official QSec P&L is posted after US market close (1:30 AM IST).")
    print("=" * 80)
    print()


def total_capital_deployed(rows: list[dict]) -> float:
    return sum(r["notional"] for r in rows)


if __name__ == "__main__":
    main()
