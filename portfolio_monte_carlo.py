"""
================================================================================
 PORTFOLIO MONTE CARLO SIMULATION -- Stocks + Crypto
================================================================================

A vectorized, multi-method Monte Carlo engine for projecting the future value
of a mixed stock/crypto portfolio, with an emphasis on realistic tail risk.

WHY THREE SIMULATION ENGINES?
Equity and (especially) crypto returns are not normally distributed -- they
are fat-tailed and skewed. A model that assumes Normal returns (plain GBM)
will systematically understate crash risk. This script runs three engines
on the SAME portfolio so you can see how much your risk numbers change with
the tail assumption:

  1. GBM (Geometric Brownian Motion)  - classic, multivariate Normal returns
  2. Multivariate Student-t           - fatter tails, still parametric
  3. Historical Block Bootstrap       - resamples real historical return
                                        blocks; no distribution is assumed,
                                        so real fat tails, skew, and
                                        volatility clustering are preserved

HOW TO USE
  1. Edit the CONFIG block below with your actual tickers, weights, and
     investment amount (weights must sum to 1.0).
  2. pip install yfinance numpy pandas matplotlib scipy --break-system-packages
  3. python portfolio_monte_carlo.py

OUTPUT
  - Printed statistical summary for each method + a model-risk comparison table
  - portfolio_simulation_results.png with fan chart, terminal value histogram,
    drawdown distribution, and a correlation heatmap

DISCLAIMER
This is an educational / analytical tool, not financial advice, and Claude
is not a financial advisor. Monte Carlo output is only as good as its inputs:
it projects forward using PAST return, volatility, and correlation
statistics, which may not hold in the future -- especially for crypto, which
has a short and unusually volatile history.
================================================================================
"""

from __future__ import annotations

import warnings
import datetime as dt
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # safe default for headless / script execution; savefig always works
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats

warnings.filterwarnings("ignore", category=FutureWarning)


# ==============================================================================
# 1. CONFIG -- EDIT THIS SECTION FOR YOUR OWN PORTFOLIO
# ==============================================================================

@dataclass
class PortfolioConfig:
    tickers: Dict[str, float]              # ticker -> target portfolio weight
    initial_investment: float = 10_000.0
    lookback_years: float = 5.0            # history used to estimate return/vol/corr
    horizon_years: float = 5.0             # simulation horizon (years, can be fractional)
    n_simulations: int = 10_000
    rebalance_freq: Optional[str] = "Q"    # None (buy & hold) | "M" | "Q" | "A"
    block_size: int = 21                   # bootstrap block length in trading days (~1 month)
    risk_free_rate: float = 0.04           # annualized, for Sharpe/Sortino
    confidence_levels: Tuple[float, ...] = (0.95, 0.99)
    seed: Optional[int] = 42
    compare_methods: bool = True           # run all 3 engines and compare
    primary_method: str = "bootstrap"      # used when compare_methods=False

    def __post_init__(self):
        total_w = sum(self.tickers.values())
        if not np.isclose(total_w, 1.0, atol=1e-6):
            raise ValueError(f"Portfolio weights must sum to 1.0 (got {total_w:.4f})")
        if self.primary_method not in ("gbm", "t", "bootstrap"):
            raise ValueError("primary_method must be 'gbm', 't', or 'bootstrap'")


# EXAMPLE PORTFOLIO -- replace tickers/weights/investment with your own.
# Tickers must be valid Yahoo Finance symbols (crypto uses the "-USD" suffix,
# e.g. "BTC-USD", "ETH-USD", "SOL-USD").
CONFIG = PortfolioConfig(
    tickers={
        "SPY": 0.25,       # S&P 500 ETF
        "QQQ": 0.15,       # Nasdaq-100 ETF
        "AAPL": 0.10,      # example individual stock
        "BTC-USD": 0.30,   # Bitcoin
        "ETH-USD": 0.20,   # Ethereum
    },
    initial_investment=10_000,
    horizon_years=5,
    n_simulations=10_000,
    rebalance_freq="Q",
)


# ==============================================================================
# 2. DATA ACQUISITION
# ==============================================================================

def _is_crypto(ticker: str) -> bool:
    return ticker.upper().endswith("-USD")


def _synthetic_asset_params(tickers: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Rough, illustrative annualized (mu, vol) by asset class.
    Used ONLY as a fallback when live data can't be reached."""
    mu, vol = [], []
    for t in tickers:
        if _is_crypto(t):
            mu.append(0.35); vol.append(0.75)   # crypto: high return, high vol
        else:
            mu.append(0.09); vol.append(0.18)   # equities: moderate return/vol
    return np.array(mu), np.array(vol)


def generate_synthetic_history(tickers: List[str], lookback_years: float,
                                seed: int = 42) -> pd.DataFrame:
    """Generates a fat-tailed, correlated synthetic price history so the
    pipeline can still be tested/demoed without live market access.
    NOT a substitute for real data -- replace with a working data feed."""
    rng = np.random.default_rng(seed)
    n_assets = len(tickers)
    n_days = int(lookback_years * 252)
    mu_annual, vol_annual = _synthetic_asset_params(tickers)

    corr = np.full((n_assets, n_assets), 0.35)
    for i, ti in enumerate(tickers):
        for j, tj in enumerate(tickers):
            if i == j:
                corr[i, j] = 1.0
            elif _is_crypto(ti) and _is_crypto(tj):
                corr[i, j] = 0.75

    cov_daily = np.outer(vol_annual, vol_annual) * corr / 252
    cov_daily += np.eye(n_assets) * 1e-10
    mu_daily = mu_annual / 252

    L = np.linalg.cholesky(cov_daily)
    df = 5  # fat tails baked into the synthetic history too
    z = rng.standard_normal((n_days, n_assets))
    chi = rng.chisquare(df, size=(n_days, 1))
    t_draws = (z / np.sqrt(chi / df)) * np.sqrt((df - 2) / df)
    daily_log_returns = mu_daily + t_draws @ L.T

    dates = pd.bdate_range(end=dt.date.today(), periods=n_days)
    prices = 100 * np.exp(np.cumsum(daily_log_returns, axis=0))
    return pd.DataFrame(prices, index=dates, columns=tickers)


def fetch_price_data(config: PortfolioConfig) -> pd.DataFrame:
    """Pulls adjusted close prices from Yahoo Finance for all tickers,
    aligned to dates where every asset has data. Falls back to synthetic
    data (with a warning) if the live pull fails or returns too little
    history to be usable."""
    tickers = list(config.tickers.keys())
    end = dt.date.today()
    start = end - dt.timedelta(days=int(config.lookback_years * 365.25) + 15)

    try:
        import yfinance as yf
        raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
        prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
        prices = prices[tickers].dropna()
        if prices.empty or len(prices) < 60:
            raise RuntimeError("insufficient live data returned")
        actual_years = len(prices) / 252
        print(f"[data] Loaded {len(prices)} overlapping trading days "
              f"(~{actual_years:.1f} yrs) of live data for {tickers}.")
        if actual_years < config.lookback_years * 0.5:
            warnings.warn(
                f"Only ~{actual_years:.1f} years of history overlap across all "
                f"tickers (requested {config.lookback_years}). Estimates for "
                "newer assets will be less reliable."
            )
        return prices
    except Exception as e:
        warnings.warn(
            f"Could not fetch live market data ({e}). Falling back to "
            "SYNTHETIC illustrative data so the pipeline still runs end to "
            "end -- do not treat this run's numbers as real. Fix your data "
            "source (internet access / ticker symbols) and re-run."
        )
        return generate_synthetic_history(tickers, config.lookback_years,
                                           seed=config.seed or 42)


# ==============================================================================
# 3. RETURN / RISK STATISTICS
# ==============================================================================

def compute_return_stats(prices: pd.DataFrame):
    log_ret = np.log(prices / prices.shift(1)).dropna()
    mu_daily = log_ret.mean().values
    cov_daily = log_ret.cov().values + np.eye(prices.shape[1]) * 1e-12
    corr = log_ret.corr()
    skew = log_ret.apply(stats.skew)
    kurt = log_ret.apply(stats.kurtosis)  # excess kurtosis (Normal = 0)
    return log_ret, mu_daily, cov_daily, corr, skew, kurt


def print_asset_stats(tickers: List[str], log_ret: pd.DataFrame) -> None:
    ann_mu = log_ret.mean() * 252
    ann_vol = log_ret.std() * np.sqrt(252)
    skew = log_ret.apply(stats.skew)
    kurt = log_ret.apply(stats.kurtosis)
    print("=" * 72)
    print("HISTORICAL ASSET STATISTICS (annualized, log-return based)")
    print("=" * 72)
    print(f"{'Ticker':<10}{'Ann. Return':>14}{'Ann. Vol':>12}{'Skew':>10}{'Excess Kurt':>14}")
    for t in tickers:
        print(f"{t:<10}{ann_mu[t]*100:>13.1f}%{ann_vol[t]*100:>11.1f}%"
              f"{skew[t]:>10.2f}{kurt[t]:>14.2f}")
    print("  (Excess kurtosis >> 0 and |skew| >> 0 = fatter tails / more crash risk")
    print("   than a Normal distribution assumes -- watch this for crypto rows.)\n")


# ==============================================================================
# 4. SIMULATION ENGINES
# ==============================================================================

def _rebalance_days(n_steps: int, freq: Optional[str]) -> np.ndarray:
    if freq is None:
        return np.array([], dtype=int)
    step_map = {"M": 21, "Q": 63, "A": 252}
    if freq not in step_map:
        raise ValueError("rebalance_freq must be one of None, 'M', 'Q', 'A'")
    return np.arange(step_map[freq], n_steps + 1, step_map[freq])


def _simulate_paths(n_sims, n_steps, weights, initial_investment,
                     rebalance_days, draw_fn, rng) -> np.ndarray:
    """Core path engine, shared by all three methods.
    draw_fn(t, rng) -> array (n_sims, n_assets) of SIMPLE daily returns.
    Only the portfolio value (not per-asset paths) is retained over time,
    keeping memory use low regardless of horizon length."""
    values = np.tile(weights, (n_sims, 1)) * initial_investment  # (n_sims, n_assets)
    portfolio = np.empty((n_sims, n_steps + 1))
    portfolio[:, 0] = initial_investment
    rebal_set = set(rebalance_days.tolist())

    for t in range(1, n_steps + 1):
        r = draw_fn(t, rng)
        values *= (1.0 + r)
        pv = values.sum(axis=1)
        portfolio[:, t] = pv
        if t in rebal_set:
            values = weights * pv[:, None]
    return portfolio


def make_gbm_draw_fn(mu_daily, cov_daily, n_sims):
    L = np.linalg.cholesky(cov_daily)
    n_assets = len(mu_daily)

    def draw_fn(t, rng):
        z = rng.standard_normal((n_sims, n_assets))
        log_r = mu_daily + z @ L.T
        return np.expm1(log_r)
    return draw_fn


def make_t_draw_fn(mu_daily, cov_daily, n_sims, log_ret: Optional[pd.DataFrame] = None):
    # Estimate a single portfolio-wide degrees-of-freedom from average excess
    # kurtosis (kurt_excess ~= 6/(df-4) for a univariate Student-t).
    if log_ret is not None:
        avg_kurt = max(float(log_ret.apply(stats.kurtosis).mean()), 0.5)
        df = float(np.clip(6.0 / avg_kurt + 4.0, 4.5, 30.0))
    else:
        df = 6.0

    scale_cov = cov_daily * (df - 2) / df  # keeps t-distribution variance == cov_daily
    L = np.linalg.cholesky(scale_cov)
    n_assets = len(mu_daily)

    def draw_fn(t, rng):
        z = rng.standard_normal((n_sims, n_assets))
        chi = rng.chisquare(df, size=(n_sims, 1))
        t_draws = z / np.sqrt(chi / df)
        log_r = mu_daily + t_draws @ L.T
        return np.expm1(log_r)
    return draw_fn, df


def make_bootstrap_draw_fn(log_ret: pd.DataFrame, n_sims, block_size, seed):
    """Block bootstrap: samples contiguous historical blocks of REAL joint
    daily returns (all assets together), preserving actual correlation,
    fat tails, skew, and short-term volatility clustering."""
    hist = log_ret.values
    T = hist.shape[0]
    if T <= block_size:
        raise ValueError(
            f"Not enough historical data ({T} days) for block_size={block_size}. "
            "Reduce block_size or lookback further, or use more history."
        )
    block_start = np.zeros(n_sims, dtype=int)
    offset = np.full(n_sims, block_size, dtype=int)  # forces a fresh block on first call

    def draw_fn(t, rng):
        nonlocal block_start, offset
        need_new = offset >= block_size
        n_need = int(need_new.sum())
        if n_need > 0:
            block_start[need_new] = rng.integers(0, T - block_size, size=n_need)
            offset[need_new] = 0
        idx = block_start + offset
        log_r = hist[idx]
        offset += 1
        return np.expm1(log_r)
    return draw_fn


def run_simulation(config: PortfolioConfig, prices: pd.DataFrame, method: str = "bootstrap") -> dict:
    tickers = list(config.tickers.keys())
    weights = np.array([config.tickers[t] for t in tickers])
    log_ret, mu_daily, cov_daily, corr, skew, kurt = compute_return_stats(prices[tickers])

    n_steps = int(round(config.horizon_years * 252))
    rebal_days = _rebalance_days(n_steps, config.rebalance_freq)
    rng = np.random.default_rng(config.seed)

    df_used = None
    if method == "gbm":
        draw_fn = make_gbm_draw_fn(mu_daily, cov_daily, config.n_simulations)
    elif method == "t":
        draw_fn, df_used = make_t_draw_fn(mu_daily, cov_daily, config.n_simulations, log_ret=log_ret)
    elif method == "bootstrap":
        draw_fn = make_bootstrap_draw_fn(log_ret, config.n_simulations, config.block_size, config.seed)
    else:
        raise ValueError("method must be 'gbm', 't', or 'bootstrap'")

    paths = _simulate_paths(config.n_simulations, n_steps, weights,
                             config.initial_investment, rebal_days, draw_fn, rng)

    return {
        "paths": paths, "tickers": tickers, "weights": weights,
        "log_ret": log_ret, "corr": corr, "skew": skew, "kurt": kurt,
        "mu_daily": mu_daily, "cov_daily": cov_daily, "df_used": df_used,
        "method": method,
    }


# ==============================================================================
# 5. RISK & PERFORMANCE METRICS
# ==============================================================================

def compute_metrics(result: dict, config: PortfolioConfig) -> dict:
    paths = result["paths"]
    final = paths[:, -1]
    initial = config.initial_investment
    total_return = final / initial - 1.0
    cagr = (final / initial) ** (1.0 / config.horizon_years) - 1.0

    running_max = np.maximum.accumulate(paths, axis=1)
    drawdown = paths / running_max - 1.0
    max_dd = drawdown.min(axis=1)

    metrics = {
        "final_values": final,
        "total_return": total_return,
        "cagr": cagr,
        "max_drawdown": max_dd,
        "prob_loss": float(np.mean(final < initial)),
    }
    for cl in config.confidence_levels:
        alpha_pct = (1 - cl) * 100
        var = np.percentile(total_return, alpha_pct)
        cvar = total_return[total_return <= var].mean()
        metrics[f"VaR_{int(cl*100)}"] = var
        metrics[f"CVaR_{int(cl*100)}"] = cvar

    daily_rets = paths[:, 1:] / paths[:, :-1] - 1.0
    ann_vol = daily_rets.std(axis=1) * np.sqrt(252)
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpe = (cagr - config.risk_free_rate) / ann_vol
        downside = np.where(daily_rets < 0, daily_rets, 0.0)
        downside_vol = np.sqrt((downside ** 2).mean(axis=1)) * np.sqrt(252)
        sortino = (cagr - config.risk_free_rate) / np.where(downside_vol == 0, np.nan, downside_vol)

    metrics["sharpe_median"] = float(np.nanmedian(sharpe))
    metrics["sortino_median"] = float(np.nanmedian(sortino))
    return metrics


# ==============================================================================
# 6. REPORTING
# ==============================================================================

def print_summary(config: PortfolioConfig, result: dict, metrics: dict) -> None:
    label = result["method"].upper()
    if result.get("df_used"):
        label += f" (df={result['df_used']:.1f})"
    print("=" * 72)
    print(f"PORTFOLIO MONTE CARLO SUMMARY -- method: {label}")
    print("=" * 72)
    print(f"Initial investment  : ${config.initial_investment:,.0f}")
    print(f"Horizon             : {config.horizon_years} yrs "
          f"({config.n_simulations:,} simulations)")
    print(f"Rebalancing         : {config.rebalance_freq or 'None (buy & hold)'}")
    print()
    pct = np.percentile(result["paths"][:, -1], [5, 10, 25, 50, 75, 90, 95])
    labels = ["5th", "10th", "25th", "50th (median)", "75th", "90th", "95th"]
    print("Terminal portfolio value percentiles:")
    for l, v in zip(labels, pct):
        print(f"  {l:>15}: ${v:,.0f}")
    print()
    print(f"Median CAGR               : {np.median(metrics['cagr'])*100:.2f}%")
    print(f"Probability of loss        : {metrics['prob_loss']*100:.1f}%")
    for cl in config.confidence_levels:
        cl_i = int(cl * 100)
        print(f"VaR  {cl_i}% (horizon return)  : {metrics[f'VaR_{cl_i}']*100:.1f}%")
        print(f"CVaR {cl_i}% (horizon return)  : {metrics[f'CVaR_{cl_i}']*100:.1f}%")
    print(f"Median max drawdown        : {np.median(metrics['max_drawdown'])*100:.1f}%")
    print(f"Median Sharpe ratio        : {metrics['sharpe_median']:.2f}")
    print(f"Median Sortino ratio       : {metrics['sortino_median']:.2f}")
    print()


def print_method_comparison(config: PortfolioConfig, metrics_by_method: Dict[str, dict]) -> None:
    print("=" * 72)
    print("MODEL RISK CHECK -- same portfolio, different tail assumptions")
    print("=" * 72)
    cl_i = int(config.confidence_levels[0] * 100)
    header = f"{'Metric':<28}" + "".join(f"{m:>14}" for m in metrics_by_method)
    print(header)
    rows = [
        ("Median terminal value", lambda m: f"${np.median(m['final_values']):,.0f}"),
        ("Median CAGR", lambda m: f"{np.median(m['cagr'])*100:.1f}%"),
        ("Probability of loss", lambda m: f"{m['prob_loss']*100:.1f}%"),
        (f"VaR {cl_i}%", lambda m: f"{m[f'VaR_{cl_i}']*100:.1f}%"),
        (f"CVaR {cl_i}%", lambda m: f"{m[f'CVaR_{cl_i}']*100:.1f}%"),
        ("Median max drawdown", lambda m: f"{np.median(m['max_drawdown'])*100:.1f}%"),
    ]
    for lbl, fn in rows:
        print(f"{lbl:<28}" + "".join(f"{fn(metrics_by_method[m]):>14}" for m in metrics_by_method))
    print("\nIf CVaR / probability-of-loss look meaningfully worse under Student-t or")
    print("Bootstrap than under plain GBM, your true crash risk is likely understated")
    print("by a Normal-returns assumption -- lean on the Bootstrap numbers.\n")


# ==============================================================================
# 7. VISUALIZATION
# ==============================================================================

def plot_results(config: PortfolioConfig, results_by_method: Dict[str, dict],
                  metrics_by_method: Dict[str, dict], outdir: str = ".") -> str:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    colors = {"gbm": "tab:blue", "t": "tab:orange", "bootstrap": "tab:green"}
    primary = "bootstrap" if "bootstrap" in results_by_method else next(iter(results_by_method))

    # -- Fan chart --
    ax = axes[0, 0]
    n_steps = results_by_method[primary]["paths"].shape[1] - 1
    years = np.linspace(0, config.horizon_years, n_steps + 1)
    for method, result in results_by_method.items():
        paths = result["paths"]
        p50 = np.percentile(paths, 50, axis=0)
        p5 = np.percentile(paths, 5, axis=0)
        p95 = np.percentile(paths, 95, axis=0)
        c = colors.get(method, None)
        ax.plot(years, p50, label=f"{method} median", color=c)
        ax.fill_between(years, p5, p95, alpha=0.15, color=c)
    ax.axhline(config.initial_investment, color="gray", ls="--", lw=1)
    ax.set_title("Portfolio Value Fan Chart (5th-95th percentile)")
    ax.set_xlabel("Years"); ax.set_ylabel("Portfolio Value ($)")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.legend(fontsize=8)

    # -- Terminal value histogram (primary method) --
    ax = axes[0, 1]
    final_vals = results_by_method[primary]["paths"][:, -1]
    ax.hist(final_vals, bins=80, color=colors.get(primary, "tab:green"), alpha=0.75)
    ax.axvline(config.initial_investment, color="gray", ls="--", label="Initial investment")
    ax.axvline(np.median(final_vals), color="black", ls="-", label="Median")
    ax.set_title(f"Terminal Value Distribution ({primary})")
    ax.set_xlabel("Portfolio Value ($)"); ax.set_ylabel("Frequency")
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.legend(fontsize=8)

    # -- Max drawdown distribution --
    ax = axes[1, 0]
    dd = metrics_by_method[primary]["max_drawdown"] * 100
    ax.hist(dd, bins=80, color="tab:red", alpha=0.75)
    ax.set_title(f"Max Drawdown Distribution ({primary})")
    ax.set_xlabel("Max Drawdown (%)"); ax.set_ylabel("Frequency")

    # -- Correlation heatmap --
    ax = axes[1, 1]
    corr = results_by_method[primary]["corr"]
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Historical Return Correlation")

    fig.tight_layout()
    outpath = f"{outdir}/portfolio_simulation_results.png"
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"[chart] Saved to {outpath}")
    return outpath


# ==============================================================================
# 8. MAIN
# ==============================================================================

def main():
    config = CONFIG
    prices = fetch_price_data(config)

    preview_log_ret = np.log(prices / prices.shift(1)).dropna()
    print_asset_stats(list(config.tickers.keys()), preview_log_ret)

    methods = ["gbm", "t", "bootstrap"] if config.compare_methods else [config.primary_method]
    results, metrics = {}, {}
    for m in methods:
        res = run_simulation(config, prices, method=m)
        met = compute_metrics(res, config)
        results[m] = res
        metrics[m] = met
        print_summary(config, res, met)

    if len(methods) > 1:
        print_method_comparison(config, metrics)

    plot_results(config, results, metrics)


if __name__ == "__main__":
    main()
