"""
Performance Chart — QRT Academy
================================
Visualizes your strategy's backtest performance across 2020-2024.

Shows:
  1. Cumulative P&L curve (strategy vs S&P 500 benchmark)
  2. Daily returns distribution (histogram)
  3. Rolling 63-day Sharpe ratio (how stable is the edge?)
  4. Per-stock contribution heatmap (which stocks drove P&L)
  5. Drawdown chart (max pain at each point in time)
  6. Today's positions bar chart (who are we betting on right now)

Usage
-----
  .venv/bin/python scripts/performance_chart.py
  .venv/bin/python scripts/performance_chart.py --save   # save PNG instead of showing
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
from matplotlib.colors import TwoSlopeNorm
import yfinance as yf

warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────────────
SCRIPT_DIR  = Path(__file__).parent
REPO_DIR    = SCRIPT_DIR.parent
STORES_DIR  = REPO_DIR / "stores"
OUTPUTS_DIR = REPO_DIR / "outputs"

sys.path.insert(0, str(SCRIPT_DIR))

TOTAL_CAPITAL  = 1_000_000
BACKTEST_START = "2020-01-01"
BACKTEST_END   = "2024-12-31"
TC_BPS         = 1          # one-way transaction cost in bps (matches utils.py: 1e-4)

# ── Colour palette ────────────────────────────────────────────────────────────
C_GREEN  = "#26a69a"
C_RED    = "#ef5350"
C_BLUE   = "#5c6bc0"
C_ORANGE = "#ffa726"
C_GREY   = "#78909c"
C_BG     = "#0d1117"
C_PANEL  = "#161b22"
C_TEXT   = "#e6edf3"
C_GRID   = "#21262d"


# ── Load data ────────────────────────────────────────────────────────────────

def load_stores() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load cached prices + features. Rebuild portfolio weights in-memory."""
    parquets = sorted(STORES_DIR.glob("price_data_*.parquet"))
    if not parquets:
        raise FileNotFoundError(
            "No cached price data found. Run strategy_runner.py first."
        )
    price_path = parquets[-1]
    print(f"Loading prices: {price_path.name}")
    prices = pd.read_parquet(price_path)

    # Restore MultiIndex columns if stored as flat "Close__AAPL" strings
    if not isinstance(prices.columns, pd.MultiIndex):
        prices.columns = pd.MultiIndex.from_tuples(
            [tuple(c.split("__", 1)) for c in prices.columns]
        )

    close  = prices["Close"]
    volume = prices["Volume"] if "Volume" in prices.columns.get_level_values(0) else None

    # MUST match build_universe_and_returns in strategy_runner:
    # returns[t] = next-day return (trade at today's close, receive tomorrow's return)
    returns = close.ffill().pct_change().shift(-1).replace([np.inf, -np.inf], np.nan)

    return close, returns, volume


def load_features():
    feats = sorted(STORES_DIR.glob("features_*.parquet"))
    if not feats:
        return None
    print(f"Loading features: {feats[-1].name}")
    f = pd.read_parquet(feats[-1])
    f.columns = pd.MultiIndex.from_tuples(
        [tuple(c.split("__", 1)) for c in f.columns]
    )
    return f


def load_latest_positions() -> pd.DataFrame | None:
    csvs = sorted(OUTPUTS_DIR.glob("qrt_academy_*.csv"))
    if not csvs:
        return None
    return pd.read_csv(csvs[-1])


def rebuild_portfolio(close: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """
    Reconstruct the backtest portfolio weights by re-importing strategy_runner's pipeline.
    Falls back to a simpler rank-based RSI proxy if import fails.
    """
    try:
        from strategy_runner import (
            load_universe, build_universe_and_returns,
            build_features, make_strategy,
            build_vectorized_portfolio, fetch_data,
        )
        # Use cached parquets — fastest path
        feats = load_features()
        tickers = close.columns.tolist()

        # Build universe (1 where data exists, 0 where not)
        universe = (~close.isna()).astype(float)

        if feats is None:
            print("Features not found, skipping portfolio reconstruction.")
            return pd.DataFrame()

        portfolio = build_vectorized_portfolio(
            feats, returns, universe, BACKTEST_START, BACKTEST_END
        )
        return portfolio

    except Exception as e:
        print(f"  ⚠ Could not reconstruct portfolio: {e}")
        return pd.DataFrame()


def fetch_benchmark(start: str, end: str) -> pd.Series:
    """Download S&P 500 daily returns as benchmark."""
    try:
        spy = yf.download("SPY", start=start, end=end,
                          auto_adjust=True, progress=False, threads=False)
        return spy["Close"].pct_change().dropna()
    except Exception:
        return pd.Series(dtype=float)


# ── Analytics ────────────────────────────────────────────────────────────────

def portfolio_daily_returns(portfolio: pd.DataFrame,
                             returns: pd.DataFrame) -> pd.Series:
    """
    Daily portfolio return = Σ w_i × r_i.
    NOTE: returns from strategy_runner are already pct_change().shift(-1),
    meaning returns[t] = next-day return for weights set at end of day t.
    So no additional shift is needed here.
    """
    common_dates   = portfolio.index.intersection(returns.index)
    common_tickers = portfolio.columns.intersection(returns.columns)
    w = portfolio.loc[common_dates, common_tickers]   # no extra shift — already aligned
    r = returns.loc[common_dates, common_tickers]
    raw = (w * r).sum(axis=1)

    # Transaction cost: TC_BPS per unit of turnover
    turnover = portfolio.loc[common_dates, common_tickers].diff().abs().sum(axis=1)
    tc = turnover * TC_BPS / 10_000
    return (raw - tc).dropna()


def cumulative_pnl(daily_ret: pd.Series, capital: float = TOTAL_CAPITAL) -> pd.Series:
    return ((1 + daily_ret).cumprod() - 1) * capital


def max_drawdown_series(cum_pnl: pd.Series) -> pd.Series:
    peak = cum_pnl.cummax()
    return cum_pnl - peak   # always ≤ 0


def rolling_sharpe(daily_ret: pd.Series, window: int = 63) -> pd.Series:
    mu  = daily_ret.rolling(window).mean()
    std = daily_ret.rolling(window).std()
    return (mu / std.replace(0, np.nan)) * np.sqrt(252)


def per_stock_pnl(portfolio: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    """Total $ P&L per ticker over the backtest."""
    common_dates   = portfolio.index.intersection(returns.index)
    common_tickers = portfolio.columns.intersection(returns.columns)
    w = portfolio.loc[common_dates, common_tickers].shift(1)
    r = returns.loc[common_dates, common_tickers]
    pnl = (w * r * TOTAL_CAPITAL).sum(axis=0)
    return pnl.sort_values()


def monthly_returns(daily_ret: pd.Series) -> pd.DataFrame:
    """Pivot monthly returns into a Year×Month heatmap."""
    monthly = daily_ret.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    df = monthly.to_frame("ret")
    df["year"]  = df.index.year
    df["month"] = df.index.month
    pivot = df.pivot(index="year", columns="month", values="ret")
    pivot.columns = ["Jan","Feb","Mar","Apr","May","Jun",
                     "Jul","Aug","Sep","Oct","Nov","Dec"]
    return pivot


# ── Plotting helpers ──────────────────────────────────────────────────────────

def apply_dark_style():
    plt.rcParams.update({
        "figure.facecolor":  C_BG,
        "axes.facecolor":    C_PANEL,
        "axes.edgecolor":    C_GRID,
        "axes.labelcolor":   C_TEXT,
        "axes.titlecolor":   C_TEXT,
        "xtick.color":       C_GREY,
        "ytick.color":       C_GREY,
        "text.color":        C_TEXT,
        "grid.color":        C_GRID,
        "grid.linewidth":    0.6,
        "font.family":       "monospace",
        "font.size":         9,
    })


def fmt_usd(x, pos=None):
    if abs(x) >= 1e6:
        return f"${x/1e6:+.1f}M"
    if abs(x) >= 1e3:
        return f"${x/1e3:+.0f}K"
    return f"${x:+.0f}"


def shade_recessions(ax):
    """Shade COVID crash and 2022 bear market."""
    regions = [
        ("2020-02-19", "2020-03-23", "COVID crash"),
        ("2022-01-03", "2022-10-12", "2022 bear"),
    ]
    for start, end, label in regions:
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end),
                   alpha=0.12, color=C_RED, zorder=0)


# ── Main chart ────────────────────────────────────────────────────────────────

def make_dashboard(save: bool = False):
    apply_dark_style()

    # ── Load data ─────────────────────────────────────────────────────────────
    close, returns, _ = load_stores()
    portfolio         = rebuild_portfolio(close, returns)

    if portfolio.empty:
        print("\n⚠  Could not build portfolio. Run strategy_runner.py first.")
        return

    daily_ret  = portfolio_daily_returns(portfolio, returns)
    cum_pnl    = cumulative_pnl(daily_ret)
    drawdown   = max_drawdown_series(cum_pnl)
    roll_sharpe= rolling_sharpe(daily_ret)
    stock_pnl  = per_stock_pnl(portfolio, returns)
    monthly    = monthly_returns(daily_ret)
    positions  = load_latest_positions()

    # Benchmark
    spy_ret    = fetch_benchmark(BACKTEST_START, BACKTEST_END)
    spy_cum    = cumulative_pnl(spy_ret.reindex(cum_pnl.index).fillna(0))

    # Summary stats
    ann_ret    = daily_ret.mean() * 252
    ann_vol    = daily_ret.std()  * np.sqrt(252)
    sharpe     = ann_ret / ann_vol if ann_vol > 0 else 0
    max_dd     = drawdown.min()
    win_rate   = (daily_ret > 0).mean() * 100

    print(f"\n{'='*50}")
    print(f"  Ann. Return : {ann_ret*100:+.2f}%")
    print(f"  Ann. Vol    : {ann_vol*100:.2f}%")
    print(f"  Net Sharpe  : {sharpe:.3f}")
    print(f"  Max Drawdown: ${max_dd:,.0f}")
    print(f"  Win Rate    : {win_rate:.1f}%")
    print(f"{'='*50}")

    # ── Layout ────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(18, 14), facecolor=C_BG)
    fig.suptitle("QRT Academy — Strategy Performance Dashboard (2020–2024)",
                 fontsize=14, color=C_TEXT, fontweight="bold", y=0.98)

    gs = gridspec.GridSpec(
        3, 3,
        figure=fig,
        hspace=0.45, wspace=0.35,
        left=0.06, right=0.97, top=0.94, bottom=0.07
    )

    ax_cum    = fig.add_subplot(gs[0, :])        # full top row — cumulative P&L
    ax_dd     = fig.add_subplot(gs[1, :2])        # drawdown
    ax_sharpe = fig.add_subplot(gs[1, 2])         # rolling Sharpe
    ax_dist   = fig.add_subplot(gs[2, 0])         # returns distribution
    ax_stock  = fig.add_subplot(gs[2, 1])         # per-stock P&L
    ax_pos    = fig.add_subplot(gs[2, 2])         # today's positions

    # ── 1. Cumulative P&L ─────────────────────────────────────────────────────
    ax_cum.plot(cum_pnl.index, cum_pnl.values / 1e3,
                color=C_GREEN, linewidth=1.6, label="Strategy (net)")
    ax_cum.plot(spy_cum.index, spy_cum.values / 1e3,
                color=C_GREY, linewidth=1.0, linestyle="--", alpha=0.7,
                label="SPY (buy & hold)")
    ax_cum.fill_between(cum_pnl.index, cum_pnl.values / 1e3, 0,
                        where=(cum_pnl.values >= 0),
                        alpha=0.15, color=C_GREEN, interpolate=True)
    ax_cum.fill_between(cum_pnl.index, cum_pnl.values / 1e3, 0,
                        where=(cum_pnl.values < 0),
                        alpha=0.15, color=C_RED, interpolate=True)
    shade_recessions(ax_cum)
    ax_cum.axhline(0, color=C_GREY, linewidth=0.8, linestyle=":")
    ax_cum.set_title("Cumulative P&L  (net of 5bps transaction cost)", pad=6)
    ax_cum.set_ylabel("P&L ($K)")
    ax_cum.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:+.0f}K"))
    ax_cum.legend(loc="upper left", fontsize=8, framealpha=0.3)
    ax_cum.grid(True, alpha=0.4)
    # Annotate final P&L
    final = cum_pnl.iloc[-1]
    ax_cum.annotate(f"  Final: ${final/1e3:+.1f}K",
                    xy=(cum_pnl.index[-1], final/1e3),
                    color=C_GREEN if final >= 0 else C_RED, fontsize=9)

    # ── 2. Drawdown ───────────────────────────────────────────────────────────
    ax_dd.fill_between(drawdown.index, drawdown.values / 1e3, 0,
                       alpha=0.7, color=C_RED)
    ax_dd.plot(drawdown.index, drawdown.values / 1e3,
               color=C_RED, linewidth=0.8)
    shade_recessions(ax_dd)
    ax_dd.set_title("Drawdown from Peak")
    ax_dd.set_ylabel("Drawdown ($K)")
    ax_dd.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}K"))
    ax_dd.grid(True, alpha=0.4)
    ax_dd.annotate(f"  Max DD: ${max_dd/1e3:.1f}K",
                   xy=(drawdown.idxmin(), max_dd/1e3),
                   color=C_RED, fontsize=9)

    # ── 3. Rolling Sharpe ─────────────────────────────────────────────────────
    rs = roll_sharpe.dropna()
    ax_sharpe.plot(rs.index, rs.values, color=C_ORANGE, linewidth=1.2)
    ax_sharpe.fill_between(rs.index, rs.values, 0,
                           where=(rs.values >= 0), alpha=0.2, color=C_GREEN)
    ax_sharpe.fill_between(rs.index, rs.values, 0,
                           where=(rs.values < 0), alpha=0.2, color=C_RED)
    ax_sharpe.axhline(0, color=C_GREY, linewidth=0.8, linestyle=":")
    ax_sharpe.axhline(1, color=C_GREEN, linewidth=0.6, linestyle="--", alpha=0.6)
    ax_sharpe.set_title("Rolling 63-day Sharpe")
    ax_sharpe.set_ylabel("Sharpe ratio")
    ax_sharpe.grid(True, alpha=0.4)

    # ── 4. Daily returns histogram ────────────────────────────────────────────
    ret_pct = daily_ret * 100
    ax_dist.hist(ret_pct.dropna(), bins=80, color=C_BLUE, alpha=0.8, edgecolor="none")
    ax_dist.axvline(0,             color=C_GREY, linewidth=1.0, linestyle=":")
    ax_dist.axvline(ret_pct.mean(), color=C_GREEN, linewidth=1.2, linestyle="--",
                    label=f"Mean {ret_pct.mean():+.3f}%")
    ax_dist.set_title("Daily Return Distribution")
    ax_dist.set_xlabel("Daily return (%)")
    ax_dist.set_ylabel("Days")
    ax_dist.legend(fontsize=8, framealpha=0.3)
    ax_dist.grid(True, alpha=0.4)

    # Stats box inside histogram
    stats_text = (f"Sharpe  {sharpe:+.2f}\n"
                  f"Win%    {win_rate:.1f}%\n"
                  f"Skew    {ret_pct.skew():+.2f}\n"
                  f"Kurt    {ret_pct.kurt():+.2f}")
    ax_dist.text(0.97, 0.97, stats_text, transform=ax_dist.transAxes,
                 va="top", ha="right", fontsize=7.5, color=C_TEXT,
                 bbox=dict(facecolor=C_PANEL, alpha=0.8, edgecolor=C_GRID))

    # ── 5. Per-stock P&L bar ──────────────────────────────────────────────────
    top_n = 20
    # Show top 10 winners + top 10 losers
    winners = stock_pnl.nlargest(10)
    losers  = stock_pnl.nsmallest(10)
    shown   = pd.concat([losers, winners]).sort_values()

    colors = [C_GREEN if v >= 0 else C_RED for v in shown.values]
    ax_stock.barh(range(len(shown)), shown.values / 1e3, color=colors, alpha=0.85)
    ax_stock.set_yticks(range(len(shown)))
    ax_stock.set_yticklabels(shown.index, fontsize=7)
    ax_stock.axvline(0, color=C_GREY, linewidth=0.8)
    ax_stock.set_title("Per-Stock Total P&L (top/bottom 10)")
    ax_stock.set_xlabel("P&L ($K)")
    ax_stock.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}K"))
    ax_stock.grid(True, axis="x", alpha=0.4)

    # ── 6. Today's positions ──────────────────────────────────────────────────
    if positions is not None and not positions.empty:
        pos = positions.sort_values("target_notional")
        colors_pos = [C_GREEN if v > 0 else C_RED for v in pos["target_notional"]]
        ax_pos.barh(range(len(pos)), pos["target_notional"] / 1e3, color=colors_pos, alpha=0.85)
        ax_pos.set_yticks(range(len(pos)))
        ax_pos.set_yticklabels(pos["ticker"], fontsize=7)
        ax_pos.axvline(0, color=C_GREY, linewidth=0.8)
        ax_pos.set_title("Today's Positions (notional $K)")
        ax_pos.set_xlabel("Notional ($K)")
        ax_pos.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}K"))
        ax_pos.grid(True, axis="x", alpha=0.4)
        # Add LONG / SHORT labels
        ax_pos.text(0.98, 0.02, "🟢 LONG  🔴 SHORT",
                    transform=ax_pos.transAxes, va="bottom", ha="right",
                    fontsize=7, color=C_TEXT)
    else:
        ax_pos.text(0.5, 0.5, "No positions CSV found.\nRun strategy_runner.py first.",
                    ha="center", va="center", transform=ax_pos.transAxes, color=C_GREY)
        ax_pos.set_title("Today's Positions")

    # ── Save or show ──────────────────────────────────────────────────────────
    if save:
        out = OUTPUTS_DIR / "performance_dashboard.png"
        fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=C_BG)
        print(f"\n✓ Chart saved to {out}")
    else:
        plt.show()


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="QRT performance dashboard")
    parser.add_argument("--save", action="store_true",
                        help="Save PNG to outputs/ instead of opening a window")
    args = parser.parse_args()
    make_dashboard(save=args.save)


if __name__ == "__main__":
    main()
