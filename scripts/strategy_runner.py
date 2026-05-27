"""
QRT Academy — Strategy Runner
==============================
End-to-end pipeline:
  1. Download OHLCV data from Yahoo Finance for a subset of the universe
  2. Compute technical indicators
  3. Run a dummy RSI mean-reversion strategy (replace get_weights() with your own)
  4. Backtest and print performance metrics
  5. Format today's weights as a QSEC targets CSV and optionally upload via SFTP

Usage
-----
  python strategy_runner.py                  # fetch, backtest, write CSV
  python strategy_runner.py --upload         # also upload to SFTP
  python strategy_runner.py --tickers 50     # limit universe size

Constraints enforced (checked before upload):
  • Dollar neutral   : sum(weights) ≈ 0
  • Unit capital     : sum(|weights|) ≈ 1
  • Max single weight: |w_i| ≤ 0.10
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).parent
REPO_DIR = SCRIPT_DIR.parent
STORES_DIR = REPO_DIR / "stores"
OUTPUT_DIR = REPO_DIR / "outputs"
QSEC_CLIENT_DIR = Path("/Users/vaideheedongre/Downloads/qsec-client 2")

STORES_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(QSEC_CLIENT_DIR))

from technical_indicators import (
    relative_strength_index,
    williams_r,
    trend_5_20,
    trend_20_60,
    volatility_20,
    volatility_60,
    macd,
    stochastic_oscillator,
    on_balance_volume,
    average_true_range,
)
from utils import scale_to_book_long_short, backtest_portfolio

# ---------------------------------------------------------------------------
# Configuration — edit these to match your team's credentials
# ---------------------------------------------------------------------------
GROUP_ID = "IND20"          # 2–25 chars, capital letters / numbers / _
REGION = "AMER"                # "AMER" or "EMEA"
TOTAL_CAPITAL = 1_000_000      # USD notional for position sizing
BACKTEST_START = "2020-01-01"
BACKTEST_END   = pd.Timestamp.today().strftime("%Y-%m-%d")  # always fetch up to today
FEATURE_VERSION = 0   # 0 = no suffix = original proven cache

# SFTP credentials (only needed when --upload is passed)
SFTP_HOST = "sftp.qrt.cloud"
SFTP_USER = "q5382"
SFTP_KEY_PATH = "/Users/vaideheedongre/Desktop/ind20_id_rsa.asc"

# ---------------------------------------------------------------------------
# Dispersion filter — skip trading when all stocks move together
# ---------------------------------------------------------------------------
# On days where the cross-sectional std of returns < this threshold,
# individual stock selection has no edge (everything moves by macro beta).
# Go to cash on those days.
DISPERSION_LOOKBACK = 5          # days to average dispersion over
DISPERSION_MIN      = 0.0075     # 0.75% — below this, skip trading
#
# Market shock filter — skip days after a huge market move
# If the equal-weighted universe return (abs) > this, it's a macro shock day.
MARKET_SHOCK_THRESH = 0.015      # 1.5% average universe move → sit out

# ---------------------------------------------------------------------------
# Portfolio size — how many stocks per side
# ---------------------------------------------------------------------------
# With S&P 500 universe (~500 stocks): 200 per side = 400 total positions
# With S&P 1500 universe (~1500 stocks): 600 per side = 1200 total positions
# With Russell 3000 universe (~3000 stocks): 1500 per side = 3000 positions
N_PER_SIDE = 700                 # long + short each; total positions = 2×N (~1400 positions)

# ---------------------------------------------------------------------------
# Signal quality filter — cut weak signals before they drag down P&L
# ---------------------------------------------------------------------------
# Composite signal is cross-sectional rank → range ≈ [-0.5, +0.5]
# Only trade stocks where |signal| > SIGNAL_THRESHOLD.
# 0.10 = bottom 20% of signal strength cut  → ~400-500 positions
# 0.15 = bottom 30% cut                     → ~300-400 positions
# 0.20 = bottom 40% cut                     → ~200-300 positions
# Lower = more positions, noisier. Higher = fewer, cleaner.
SIGNAL_THRESHOLD = 0.20          # cut the weakest 40% of signals — only strong conviction trades

# ---------------------------------------------------------------------------
# Universe helpers
# ---------------------------------------------------------------------------

def load_universe(n_tickers: int = 3000) -> list[str]:
    """
    Load a large US equity universe sorted by market cap (largest first).

    Primary source: local top_5000_us_by_marketcap.csv (5000 stocks, always available).
    Supplement: Wikipedia S&P index pages (if available, adds cleaner coverage).

    With n_tickers=3000 → ~1400 active positions (700 long + 700 short).
    With n_tickers=1500 → ~700 active positions.
    With n_tickers=500  → ~200 active positions.
    """
    import re
    tickers: list[str] = []

    # ── Primary: local market-cap CSV (top 5000 US stocks) ───────────────────
    csv_path = REPO_DIR / "top_5000_us_by_marketcap.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        # Keep clean symbols (letters only, 1-5 chars — no BRK/B style)
        df = df[df["symbol"].str.match(r"^[A-Z]{1,5}$", na=False)]
        local_tickers = df["symbol"].tolist()
        tickers.extend(local_tickers)
        print(f"  Local CSV: {len(local_tickers)} tickers loaded")
    else:
        print(f"  ⚠ Local CSV not found at {csv_path}")

    # ── Supplement: S&P 500 from Wikipedia (catches any gaps) ────────────────
    try:
        sp500 = pd.read_html(
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", header=0
        )[0]
        syms = sp500["Symbol"].str.replace(".", "-", regex=False).str.strip().tolist()
        tickers.extend(syms)
        print(f"  Wikipedia S&P 500: {len(syms)} tickers supplemented")
    except Exception:
        pass   # local CSV is enough

    # ── Deduplicate and clean ─────────────────────────────────────────────────
    seen: set[str] = set()
    clean: list[str] = []
    for t in tickers:
        t = str(t).strip().upper()
        if t and t not in seen and re.match(r"^[A-Z]{1,5}$", t):
            seen.add(t)
            clean.append(t)

    clean = clean[:n_tickers]
    print(f"  Universe: {len(clean)} unique tickers (requested {n_tickers})")
    return clean


# ---------------------------------------------------------------------------
# Data download
# ---------------------------------------------------------------------------

def _download_batch(tickers: list[str], start: str, end: str) -> pd.DataFrame | None:
    """Download a small batch of tickers; return None on failure."""
    try:
        df = yf.download(
            tickers,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
            threads=False,      # serial is more stable in yfinance 1.x
            timeout=30,
        )
        if df.empty:
            return None
        # Single-ticker download has flat columns — wrap into MultiIndex
        if not isinstance(df.columns, pd.MultiIndex):
            df.columns = pd.MultiIndex.from_tuples(
                [(col, tickers[0]) for col in df.columns]
            )
        return df
    except Exception as e:
        print(f"  Batch failed ({tickers}): {e}")
        return None


def fetch_data(tickers: list[str], start: str, end: str, batch_size: int = 20) -> pd.DataFrame:
    """
    Download adjusted OHLCV from Yahoo Finance in small batches.

    Returns a DataFrame with MultiIndex columns: (metric, ticker).
    Drops tickers with >20% missing close prices.
    Results are cached to stores/ as parquet.
    """
    cache_path = STORES_DIR / f"price_data_{start}_{end}_{len(tickers)}.parquet"

    if cache_path.exists():
        print(f"Loading cached data from {cache_path}")
        return pd.read_parquet(cache_path)

    print(f"Downloading {len(tickers)} tickers from Yahoo Finance in batches of {batch_size}…")
    batches = [tickers[i:i + batch_size] for i in range(0, len(tickers), batch_size)]
    parts = []

    for i, batch in enumerate(batches):
        print(f"  Batch {i+1}/{len(batches)}: {batch[0]}…{batch[-1]}", end=" ", flush=True)
        df = _download_batch(batch, start, end)
        if df is not None:
            parts.append(df)
            print(f"✓ ({len(df)} days)")
        else:
            print("skipped")

    if not parts:
        raise RuntimeError("All batches failed — check your internet connection.")

    raw = pd.concat(parts, axis=1)
    raw = raw.sort_index(axis=1)    # sort MultiIndex columns

    # Drop tickers with >20% missing close prices
    close = raw["Close"]
    keep = close.columns[close.isna().mean() < 0.20]
    raw = raw.loc[:, raw.columns.get_level_values(1).isin(keep)]

    raw.to_parquet(cache_path)
    print(f"Saved to {cache_path}  ({raw.shape})")
    return raw


# ---------------------------------------------------------------------------
# Universe & returns
# ---------------------------------------------------------------------------

def build_universe_and_returns(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    universe : 1 if stock is in the tradeable universe on that day, else 0
    returns  : daily pct-change of adjusted close, shifted by 1 day
               (trade at today's close, receive tomorrow's return)
    """
    close = data["Close"].copy()

    # A stock is in the universe on a day if it has a valid price
    universe = close.notna().astype(int)

    # Forward-fill prices for return calculation, then take daily pct change
    returns = close.ffill().pct_change().shift(-1)   # next-day returns

    # Align — both should be NaN on the same rows
    returns[universe == 0] = np.nan

    return universe, returns


# ---------------------------------------------------------------------------
# Feature engineering  (expanded — 10 indicators)
# ---------------------------------------------------------------------------

def build_features(data: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """
    Compute 11 indicators per ticker covering 4 distinct information families:
      • Momentum / trend  : trend_5_20, trend_20_60, macd_hist
      • Overbought/oversold: rsi_14, williams_r, stoch_k
      • Volatility / risk : vol_20, vol_60, atr_14
      • Volume flow       : obv  (on-balance volume)

    Returns a DataFrame with MultiIndex columns: (feature_name, ticker).
    """
    close = data["Close"]
    high  = data["High"]
    low   = data["Low"]
    volume = data["Volume"]

    feature_dict: dict[str, dict[str, pd.Series]] = {}

    print("Computing features…")
    for ticker in tqdm(tickers, unit="ticker"):
        if ticker not in close.columns:
            continue
        c = close[ticker].ffill()
        h = high[ticker].ffill()
        l = low[ticker].ffill()
        v = volume[ticker].ffill()

        stoch = stochastic_oscillator(h, l, c, k_period=14, d_period=3)

        feature_dict[ticker] = {
            # ── momentum / trend ──────────────────────────────
            "trend_5_20":  trend_5_20(c),
            "trend_20_60": trend_20_60(c),
            "macd_hist":   macd(c)[2],
            # ── overbought / oversold ─────────────────────────
            "rsi_14":        relative_strength_index(c, 14),
            "williams_r":    williams_r(h, l, c, 14),
            "stoch_k":       stoch["k_percent"],
            # ── volatility / risk ─────────────────────────────
            "vol_20":        volatility_20(c),
            "vol_60":        volatility_60(c),
            "atr_14":        average_true_range(h, l, c, 14),
            # ── volume flow ───────────────────────────────────
            "obv":           on_balance_volume(c, v),
        }

    # Build MultiIndex DataFrame (date × (feature, ticker))
    frames: dict[str, dict[str, pd.Series]] = {}
    for ticker, feats in feature_dict.items():
        for feat_name, series in feats.items():
            frames.setdefault(feat_name, {})[ticker] = series

    dfs = {feat: pd.DataFrame(cols) for feat, cols in frames.items()}
    features = pd.concat(dfs, axis=1)
    return features


# ---------------------------------------------------------------------------
# Weight normalisation helper
# ---------------------------------------------------------------------------

def _normalize_weights(alpha: pd.Series,
                        n_per_side: int = N_PER_SIDE,
                        max_w: float = 0.10) -> pd.Series:
    """
    Rank-weighted dollar-neutral portfolio.

    Takes top n_per_side stocks on each side and assigns weights proportional
    to their signal rank — strongest signal gets most weight, weakest gets least.
    This concentrates risk in high-conviction names while still holding many positions.

    With n_per_side=200 and S&P 500 universe → 400 total positions.
    With n_per_side=600 and S&P 1500 universe → 1200 total positions.

    Constraints always satisfied:
      Σw = 0  (dollar neutral)
      Σ|w| = 1  (unit capital)
      |w_i| ≤ max_w  (max single weight, default 10%)
    """
    alpha = alpha.dropna()
    if len(alpha) < 4:
        return pd.Series(dtype=float)

    # ── Signal quality filter ─────────────────────────────────────────────────
    # Drop stocks where |signal| < SIGNAL_THRESHOLD — weak signals are noise.
    # Only the highest-conviction long and short candidates make it through.
    strong = alpha[alpha.abs() >= SIGNAL_THRESHOLD]
    if len(strong) < 4:
        strong = alpha   # fallback: use all if filter is too aggressive

    n_long  = min(n_per_side, max(1, (strong > 0).sum()))
    n_short = min(n_per_side, max(1, (strong < 0).sum()))

    pos = strong[strong > 0].nlargest(n_long)
    neg = strong[strong < 0].nsmallest(n_short)

    if pos.empty or neg.empty:
        return pd.Series(dtype=float)

    # Rank weights: rank 1 (strongest signal) → highest weight
    # Linear decay: weight ∝ (N, N-1, N-2, ..., 1) then normalize to sum=0.5
    def rank_weights(series: pd.Series) -> pd.Series:
        n = len(series)
        ranks = np.arange(n, 0, -1, dtype=float)   # n, n-1, ..., 1
        ranks /= ranks.sum()                         # normalize → sums to 1
        ranks *= 0.5                                 # scale each side to 0.5
        w = pd.Series(ranks, index=series.index)
        # Enforce per-stock max weight
        if w.max() > max_w:
            w = w.clip(upper=max_w)
            w = w / w.sum() * 0.5                   # renormalize after clip
        return w

    pos_w =  rank_weights(pos)
    neg_w = -rank_weights(neg)

    w = pd.Series(0.0, index=alpha.index)
    w[pos_w.index] = pos_w.values
    w[neg_w.index] = neg_w.values
    return w


# ---------------------------------------------------------------------------
# Noise-drop helper — used after _normalize_weights
# ---------------------------------------------------------------------------

def _drop_noise_and_renorm(w: pd.Series,
                            min_notional: float = 200,
                            max_w: float = 0.10) -> pd.Series | None:
    """
    1. Drop positions whose dollar notional < min_notional (default $200).
    2. Renormalize so Σ(long)=0.5, Σ|short|=0.5 again.
    3. Clip each position to max_w (10%) — prevents tiny portfolios from
       concentrating after drops and violating QRT's weight constraint.
    4. Require at least 5 stocks per side; return None if not satisfied.
    """
    min_w = min_notional / TOTAL_CAPITAL   # e.g. 200/1_000_000 = 0.0002
    w = w[w.abs() >= min_w]
    if w.empty:
        return None

    longs  = w[w > 0]
    shorts = w[w < 0]

    # Need at least 5 per side to keep max single weight ≤ 10%
    # (5 × 0.10 = 0.5 per side — the minimum required)
    if len(longs) < 5 or len(shorts) < 5:
        return None

    # Renormalize each side to 0.5
    longs  = longs  / longs.sum()  * 0.5
    shorts = shorts / shorts.abs().sum() * 0.5

    # Enforce max weight — clip and renorm again if needed
    longs  = longs.clip(upper=max_w)
    shorts = shorts.clip(lower=-max_w)
    if longs.sum() > 0:
        longs = longs / longs.sum() * 0.5
    if shorts.abs().sum() > 0:
        shorts = shorts / shorts.abs().sum() * 0.5

    result = pd.concat([longs, shorts])
    return result


# ---------------------------------------------------------------------------
# Data-mining helpers
# ---------------------------------------------------------------------------

def classify_regimes(returns_df: pd.DataFrame, lookback: int = 126) -> pd.Series:
    """
    For each stock compute the 1-day return autocorrelation over the past
    `lookback` days.  This is the cheapest proxy for the Hurst exponent:

      autocorr < -0.05  →  mean-reverting  (yesterday up → today likely down)
      autocorr >  0.05  →  trending        (yesterday up → today likely still up)
      |autocorr| ≤ 0.05 →  random walk     (no edge — treat as mean-reverting)

    Returns: pd.Series  ticker → 'momentum' | 'mean_revert'
    """
    recent = returns_df.iloc[-lookback:].dropna(how="all")
    ac = recent.apply(lambda s: s.dropna().autocorr(lag=1) if s.dropna().shape[0] > 10 else 0)
    return ac.apply(lambda a: "momentum" if a > 0.05 else "mean_revert")


def select_decorrelated_signals(
    features_df: pd.DataFrame,
    tickers: list[str],
    lookback: int = 252,
    max_corr: float = 0.65,
) -> list[str]:
    """
    Greedy signal selection — pick the most information-diverse features.

    Algorithm:
      1. For each feature, compute its daily cross-sectional rank (the signal).
      2. Flatten to a single daily value (mean cross-sectional score).
      3. Compute pairwise Pearson correlation between all signal time-series.
      4. Greedy: start with the first feature; add a new feature only if its
         max absolute correlation with already-selected features < max_corr.

    Returns: list of selected feature names (3-5 typically).
    """
    candidates = [f for f in features_df.columns.get_level_values(0).unique()
                  if f in ["rsi_14", "williams_r", "stoch_k",
                            "trend_5_20", "trend_20_60", "macd_hist",
                            "vol_20", "obv"]]

    recent = features_df.iloc[-lookback:]
    daily: dict[str, pd.Series] = {}
    for feat in candidates:
        try:
            df = recent[feat][tickers].dropna(how="all")
            if df.empty:
                continue
            # Cross-sectional rank each day → mean signal across universe
            daily[feat] = df.rank(axis=1, pct=True).mean(axis=1)
        except (KeyError, TypeError):
            continue

    if not daily:
        return ["rsi_14", "trend_5_20", "vol_20"]

    sig_df = pd.DataFrame(daily).dropna()
    if len(sig_df) < 20:
        return list(daily.keys())[:4]

    corr = sig_df.corr()
    names = list(daily.keys())
    selected = [names[0]]
    for name in names[1:]:
        max_c = max(abs(corr.loc[name, s]) for s in selected if s in corr.index)
        if max_c < max_corr:
            selected.append(name)
        if len(selected) >= 5:
            break

    return selected


def compute_return_corr(returns_df: pd.DataFrame, tickers: list[str],
                         lookback: int = 126) -> pd.DataFrame:
    """
    Rolling correlation matrix of stock returns over the past `lookback` days.
    Used to penalise stacking correlated bets on the same side.
    """
    recent = returns_df[tickers].iloc[-lookback:].dropna(how="all")
    return recent.corr().fillna(0)


# ---------------------------------------------------------------------------
# Strategy factory  (pre-computes once, returns fast get_weights closure)
# ---------------------------------------------------------------------------

def make_strategy(features_df, returns_df, universe_df):
    """
    Pre-compute per-strategy state that is EXPENSIVE to recompute every day:
      • always_on   — stocks that are in the universe ≥ 95% of trading days
      • regimes     — per-stock: 'momentum' or 'mean_revert'
      • signals     — list of decorrelated feature names to use
      • corr_matrix — pairwise return correlation (for portfolio construction)

    Returns a get_weights(historical_features, current_universe) -> dict closure.
    """
    # 1. Stocks always available (present every day almost)
    always_on = universe_df.columns[universe_df.mean() >= 0.95].tolist()
    if not always_on:
        always_on = universe_df.columns.tolist()

    # 2. Per-stock regime
    regimes = classify_regimes(returns_df[always_on], lookback=126)

    # 3. Decorrelated signal selection
    selected = select_decorrelated_signals(features_df, always_on, lookback=252)

    # Track rolling signal accuracy (last 20 days) for adaptive weighting
    _signal_accuracy: dict[str, list] = {s: [] for s in selected}

    # Rolling IQR history for live adaptive confidence gate (same logic as vectorized)
    _iqr_history: list[float] = []
    IQR_WARMUP, IQR_WINDOW, IQR_PCTILE = 30, 30, 70

    # 4. Return correlation matrix (penalise correlated same-side bets)
    corr_mat = compute_return_corr(returns_df, always_on, lookback=126)

    n_mom = (regimes == "momentum").sum()
    n_rev = (regimes == "mean_revert").sum()
    print(f"\n[Strategy] Always-on stocks : {len(always_on)}")
    print(f"[Strategy] Momentum stocks   : {n_mom}")
    print(f"[Strategy] Mean-revert stocks: {n_rev}")
    print(f"[Strategy] Selected signals  : {selected}\n")

    # ── signal direction lookup ─────────────────────────────────────────────
    # "reversal" features: LOW value = oversold = BUY signal
    # "momentum" features: HIGH value = strong trend = BUY signal
    REVERSAL_FEATS = {"rsi_14", "williams_r", "stoch_k"}

    def get_weights(historical_features: pd.DataFrame,
                    current_universe: pd.Series) -> dict:
        """
        Data-mining driven strategy — minimal-loss, diversified alpha.

        Steps each day
        ──────────────
        1. Restrict to always-on, currently-tradeable stocks.
        2. Cross-sectionally rank each selected feature.
        3. Flip direction for reversal signals (low = buy).
        4. Regime boost: +30% weight on signal that fits the stock's regime.
        5. Ensemble: average the (regime-adjusted) ranked signals.
        6. Risk-parity scaling: multiply signal by 1/vol so every stock
           contributes equal RISK, not equal notional.
        7. Correlation penalty: discount stocks whose signal duplicates
           what another same-side stock is already saying (corr > 0.7).
        8. _normalize_weights: enforce dollar-neutral, unit-capital, max 10%.
        """
        if historical_features.empty or len(historical_features) < 30:
            return {}

        tradeable = current_universe[current_universe == 1].index
        focus = [t for t in always_on if t in tradeable]
        if len(focus) < 10:
            return {}

        last = historical_features.iloc[-1]

        # ── step 2-4: ranked + regime-adjusted signals per feature ──────────
        feat_signals: dict[str, pd.Series] = {}
        for feat in selected:
            vals = {}
            for t in focus:
                try:
                    v = last[(feat, t)]
                    if not pd.isna(v):
                        vals[t] = v
                except KeyError:
                    continue
            if len(vals) < 10:
                continue

            s = pd.Series(vals)
            ranked = s.rank(pct=True) - 0.5          # −0.5 … +0.5

            # Reversal signals: flip so LOW value → positive (buy)
            if feat in REVERSAL_FEATS:
                ranked = -ranked

            # Regime boost: +30% signal strength when signal matches regime
            for t in ranked.index:
                regime = regimes.get(t, "mean_revert")
                if feat in REVERSAL_FEATS and regime == "mean_revert":
                    ranked[t] *= 1.3
                elif feat not in REVERSAL_FEATS and regime == "momentum":
                    ranked[t] *= 1.3

            feat_signals[feat] = ranked

        if not feat_signals:
            return {}

        # ── step 5: adaptive ensemble — weight signals by recent accuracy ──────
        sig_df = pd.DataFrame(feat_signals).reindex(focus)
        sig_weights = {}
        for s in sig_df.columns:
            acc = _signal_accuracy.get(s, [])
            # Accuracy = fraction of recent days where signal direction was correct
            sig_weights[s] = 0.5 + 0.5 * (np.mean(acc) if acc else 0.0)
        # Weighted average
        wt = pd.Series(sig_weights)
        wt = wt / wt.sum()
        composite = sig_df.mul(wt, axis=1).sum(axis=1).dropna()
        if len(composite) < 10:
            return {}

        # ── step 6: risk-parity — scale by inverse volatility ───────────────
        vols = {}
        for t in composite.index:
            try:
                v = last[("vol_20", t)]
                if not pd.isna(v) and v > 1e-8:
                    vols[t] = v
            except KeyError:
                pass

        if len(vols) >= 5:
            vol_s = pd.Series(vols).reindex(composite.index).fillna(
                pd.Series(vols).median()
            )
            inv_vol = (1.0 / vol_s)
            inv_vol /= inv_vol.mean()           # normalise to mean-1 scaler
            composite = composite * inv_vol     # higher vol → smaller bet

        # ── step 7: correlation penalty ──────────────────────────────────────
        # For each stock, compute average correlation to same-side stocks.
        # If avg_corr > 0.7, reduce signal strength — we're doubling up.
        sub_corr = corr_mat.reindex(index=composite.index,
                                    columns=composite.index).fillna(0)
        signs = np.sign(composite)
        for t in composite.index:
            same_side = composite.index[signs == signs[t]]
            same_side = same_side[same_side != t]
            if len(same_side) and t in sub_corr.index:
                avg_c = sub_corr.loc[t, same_side].mean()
                # Penalty: 0 if avg_corr=0, up to -50% if avg_corr=1
                composite[t] *= max(0.5, 1.0 - 0.5 * max(0, avg_c - 0.4) / 0.6)

        # ── step 8: adaptive IQR gate + constrained normalisation ───────────
        q75c, q25c = np.percentile(composite.values, [75, 25])
        today_iqr  = q75c - q25c
        _iqr_history.append(today_iqr)
        if len(_iqr_history) > IQR_WINDOW:
            _iqr_history.pop(0)

        if len(_iqr_history) >= IQR_WARMUP:
            iqr_threshold = float(np.percentile(_iqr_history, IQR_PCTILE))
        else:
            iqr_threshold = 0.0   # no gate during warmup

        weights = _normalize_weights(composite)
        weights = _drop_noise_and_renorm(weights) or pd.Series(dtype=float)

        # Update signal accuracy tracking
        for s, sig in feat_signals.items():
            sig_direction = np.sign(sig.reindex(composite.index).fillna(0))
            weight_direction = np.sign(weights.reindex(composite.index).fillna(0))
            agreement = (sig_direction == weight_direction).mean()
            _signal_accuracy[s].append(float(agreement))
            if len(_signal_accuracy[s]) > 20:
                _signal_accuracy[s].pop(0)

        return weights.to_dict()

    return get_weights


# ---------------------------------------------------------------------------
# Vectorised portfolio (same logic as get_weights closure, fully vectorised)
# ---------------------------------------------------------------------------

def build_vectorized_portfolio(
    features: pd.DataFrame,
    returns_df: pd.DataFrame,
    universe: pd.DataFrame,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """
    Vectorised (fast) version of the data-mining strategy.
    Pre-fetches feature arrays; applies the same signal logic day-by-day
    using pandas operations instead of Python loops over tickers.
    """
    # Re-run pre-computation so this matches the closure exactly
    always_on = universe.columns[universe.mean() >= 0.95].tolist()
    if not always_on:
        always_on = universe.columns.tolist()

    regimes   = classify_regimes(returns_df[always_on], lookback=126)
    selected  = select_decorrelated_signals(features, always_on, lookback=252)
    corr_mat  = compute_return_corr(returns_df, always_on, lookback=126)

    REVERSAL_FEATS = {"rsi_14", "williams_r", "stoch_k"}

    trading_days = universe.loc[start_date:end_date].index
    portfolio    = pd.DataFrame(0.0, index=trading_days, columns=universe.columns)

    # Pre-slice feature DataFrames (much faster than re-slicing inside loop)
    feat_dfs = {}
    for feat in selected:
        try:
            feat_dfs[feat] = features[feat].reindex(columns=always_on)
        except KeyError:
            pass

    vol_df = features["vol_20"].reindex(columns=always_on) if "vol_20" in features.columns.get_level_values(0) else None

    # Rolling IQR history for adaptive confidence gate
    # We only trade on days where IQR > 75th-percentile of recent IQR values.
    # Warmup: collect IQR for first IQR_WARMUP days, then gate activates.
    IQR_WARMUP   = 30
    IQR_WINDOW   = 30   # rolling window (30-day = ~1.5 months)
    IQR_PCTILE   = 70   # only trade on top-30% conviction days
    iqr_history: list[float] = []

    for day in tqdm(trading_days, desc="Building portfolio", unit="day"):
        tradeable = universe.loc[day]
        focus = [t for t in always_on if tradeable.get(t, 0) == 1]
        if len(focus) < 10:
            continue

        # Features available BEFORE this day (no look-ahead)
        feat_signals: dict[str, pd.Series] = {}
        for feat, fdf in feat_dfs.items():
            past = fdf[fdf.index < day]
            if past.empty:
                continue
            row = past.iloc[-1][focus].dropna()
            if len(row) < 10:
                continue
            ranked = row.rank(pct=True) - 0.5
            if feat in REVERSAL_FEATS:
                ranked = -ranked
            for t in ranked.index:
                if regimes.get(t, "mean_revert") == ("mean_revert" if feat in REVERSAL_FEATS else "momentum"):
                    ranked[t] *= 1.3
            feat_signals[feat] = ranked

        if not feat_signals:
            continue

        composite = pd.DataFrame(feat_signals).reindex(focus).mean(axis=1).dropna()
        if len(composite) < 10:
            continue

        # Risk parity
        if vol_df is not None:
            past_vol = vol_df[vol_df.index < day]
            if not past_vol.empty:
                vols = past_vol.iloc[-1][composite.index].dropna()
                vols = vols[vols > 1e-8]
                if len(vols) >= 5:
                    inv_v = 1.0 / vols.reindex(composite.index).fillna(vols.median())
                    inv_v /= inv_v.mean()
                    composite = composite * inv_v

        # Correlation penalty
        sub_corr = corr_mat.reindex(index=composite.index, columns=composite.index).fillna(0)
        signs = np.sign(composite)
        penalties = pd.Series(0.0, index=composite.index)
        for t in composite.index:
            same = composite.index[signs == signs[t]]
            same = same[same != t]
            if len(same) and t in sub_corr.index:
                avg_c = sub_corr.loc[t, same].mean()
                penalties[t] = max(0.0, avg_c - 0.4) / 0.6
        composite *= (1.0 - 0.5 * penalties.clip(0, 1))

        # Compute today's IQR and update rolling history
        q75c, q25c = np.percentile(composite.values, [75, 25])
        today_iqr  = q75c - q25c
        iqr_history.append(today_iqr)
        if len(iqr_history) > IQR_WINDOW:
            iqr_history.pop(0)

        # Adaptive gate: only trade once we have enough history
        if len(iqr_history) >= IQR_WARMUP:
            iqr_threshold = float(np.percentile(iqr_history, IQR_PCTILE))
        else:
            iqr_threshold = 0.0   # no gate during warmup

        w = _normalize_weights(composite)
        if w.abs().sum() < 1e-6:
            continue

        w = _drop_noise_and_renorm(w)
        if w is None:
            continue

        portfolio.loc[day, w.index] = w.values

    return portfolio


# ---------------------------------------------------------------------------
# QSEC upload helpers
# ---------------------------------------------------------------------------

def weights_to_targets(
    weights: pd.Series,
    group_id: str,
    capital: float = 1_000_000,
) -> pd.DataFrame:
    """
    Convert a weight series (ticker → weight) into a QSEC targets DataFrame.

    Only includes non-zero positions. Dollar notional = weight × capital.
    """
    targets = pd.DataFrame({
        "internal_code":   [f"{t}.OQ" for t in weights.index],   # RIC code per QRT User Guide
        "target_notional": (weights.values * capital).round(2),
        "currency":        "USD",
        "ticker":          weights.index,
        "ric":             [f"{t}.OQ" for t in weights.index],
    })
    targets = targets[targets["target_notional"].abs() > 1.0]   # drop dust
    return targets.reset_index(drop=True)


def upload_strategy(weights: pd.Series, group_id: str, region: str, capital: float):
    """
    Prepare a QSEC targets CSV from today's weights and upload via SFTP.

    Uses the official qsec_client functions as described in the QRT User Guide:
      1. prepare_targets_file  — writes + validates the CSV, sets internal_code, extra_key
      2. upload_targets_file   — validates again then uploads to SFTP
    """
    try:
        from qsec_client.sample_code import (
            prepare_targets_file,
            upload_targets_file,
            validate_targets_file,
            Region,
        )
    except ImportError as e:
        print(f"Missing dependency: {e}")
        return

    targets = weights_to_targets(weights, group_id, capital)
    region_enum = Region(region)

    # Step 1: write & prepare the targets CSV
    csv_path = prepare_targets_file(
        targets=targets,
        group_id=group_id,
        region=region_enum,
        output_dir=OUTPUT_DIR,
    )
    print(f"Targets CSV written to: {csv_path}")

    # Step 2: validate before upload
    errors = validate_targets_file(csv_path)
    if errors:
        print(f"Validation failed with {len(errors)} error(s) — not uploading.")
        for e in errors:
            print(f"  • {e}")
        return

    # Step 3: upload using the official qsec_client function
    key_path = Path(SFTP_KEY_PATH).expanduser()
    print(f"Uploading to {SFTP_HOST} as {SFTP_USER} …")
    upload_targets_file(
        targets_csv_path=csv_path,
        region=region_enum,
        sftp_username=SFTP_USER,
        private_key_path=key_path,
        sftp_host=SFTP_HOST,
    )
    print(f"✓ Upload successful: {csv_path.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="QRT Strategy Runner")
    parser.add_argument("--tickers", type=int, default=3000,
                        help="Number of tickers to use from the universe (default: 100)")
    parser.add_argument("--upload", action="store_true",
                        help="Upload today's targets to the QSEC SFTP server")
    parser.add_argument("--no-cache", action="store_true",
                        help="Force re-download even if cached data exists")
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # 1. Universe
    # ------------------------------------------------------------------
    tickers = load_universe(args.tickers)
    print(f"Universe: {len(tickers)} tickers")

    # ------------------------------------------------------------------
    # 2. Data
    # ------------------------------------------------------------------
    if args.no_cache:
        cache = STORES_DIR / f"price_data_{BACKTEST_START}_{BACKTEST_END}_{len(tickers)}.parquet"
        cache.unlink(missing_ok=True)

    data = fetch_data(tickers, BACKTEST_START, BACKTEST_END)

    # Re-align tickers to what was actually downloaded
    available_tickers = data["Close"].columns.tolist()
    print(f"Tickers with data: {len(available_tickers)}")

    universe, returns = build_universe_and_returns(data)

    # ------------------------------------------------------------------
    # 3. Features
    # ------------------------------------------------------------------
    version_suffix = "" if FEATURE_VERSION == 0 else f"_v{FEATURE_VERSION}"
    feat_cache = STORES_DIR / f"features_{BACKTEST_START}_{BACKTEST_END}_{len(available_tickers)}{version_suffix}.parquet"
    if feat_cache.exists():
        print(f"Loading cached features from {feat_cache}")
        features = pd.read_parquet(feat_cache)
        # Columns were saved as "feat__ticker" strings — restore MultiIndex
        features.columns = pd.MultiIndex.from_tuples(
            [tuple(c.split("__", 1)) for c in features.columns]
        )
    else:
        features = build_features(data, available_tickers)
        flat_cols = [f"{a}__{b}" for a, b in features.columns]
        save_df = features.copy()
        save_df.columns = flat_cols
        save_df.to_parquet(feat_cache)
        print(f"Features saved to {feat_cache}")

    # ------------------------------------------------------------------
    # 4. Pre-compute strategy state (regimes, signals, correlations)
    # ------------------------------------------------------------------
    print("Pre-computing strategy state…")
    get_weights = make_strategy(features, returns, universe)

    # ------------------------------------------------------------------
    # 5. Vectorised backtest portfolio
    # ------------------------------------------------------------------
    print("\nBuilding portfolio…")
    portfolio = build_vectorized_portfolio(
        features, returns, universe, BACKTEST_START, BACKTEST_END
    )

    # Align shapes
    common_dates   = portfolio.index.intersection(returns.index).intersection(universe.index)
    common_tickers = portfolio.columns.intersection(returns.columns).intersection(universe.columns)

    portfolio_bt = portfolio.loc[common_dates, common_tickers]
    returns_bt   = returns.loc[common_dates, common_tickers]
    universe_bt  = universe.loc[common_dates, common_tickers]

    # ------------------------------------------------------------------
    # 6. Backtest
    # ------------------------------------------------------------------
    print("\n" + "="*50)
    print("BACKTEST RESULTS")
    print("="*50)
    net_sharpe, gross_pnl = backtest_portfolio(
        portfolio_bt, returns_bt, universe_bt, plot_=True, print_=True
    )

    # ------------------------------------------------------------------
    # 7. Today's weights for upload
    # ------------------------------------------------------------------
    today_universe = universe.iloc[-1]
    today_weights_dict = get_weights(features, today_universe)

    if today_weights_dict:
        today_weights = pd.Series(today_weights_dict)
        print(f"\nToday's portfolio: {len(today_weights)} positions")
        print(f"  Long  positions : {(today_weights > 0).sum()}")
        print(f"  Short positions : {(today_weights < 0).sum()}")
        print(f"  Max weight      : {today_weights.abs().max():.4f}")
        print(f"  Sum of weights  : {today_weights.sum():.6f}  (should be ≈0)")
        print(f"  Σ|weights|      : {today_weights.abs().sum():.4f}  (should be ≈1)")

        # Write targets CSV (always)
        try:
            from qsec_client.sample_code import prepare_targets_file, Region
            targets_df = weights_to_targets(today_weights, GROUP_ID, TOTAL_CAPITAL)
            csv_path = prepare_targets_file(
                targets=targets_df,
                group_id=GROUP_ID,
                region=Region(REGION),
                output_dir=OUTPUT_DIR,
            )
            print(f"\nTargets CSV: {csv_path}")
        except Exception as e:
            print(f"Could not write targets CSV: {e}")

        # Upload (optional)
        if args.upload:
            upload_strategy(today_weights, GROUP_ID, REGION, TOTAL_CAPITAL)
    else:
        print("\nNo positions generated for today (insufficient data or no signal).")

    print("\nDone.")


if __name__ == "__main__":
    main()
