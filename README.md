# Portfolio Monte Carlo Simulator — Stocks + Crypto Risk Modeling

A vectorized, multi-method Monte Carlo engine for projecting the future value of a mixed stock/crypto portfolio, built around a core problem most simple simulators ignore: **crypto (and equity) returns are fat-tailed, not normally distributed, and a model that assumes otherwise will understate crash risk.**

This project runs the same portfolio through three different simulation engines and compares them side by side, so the model's own assumptions are tested rather than taken on faith.

![Sample output](sample_output.png)
*Illustrative example output (fan chart, terminal value distribution, drawdown distribution, correlation heatmap). Generated from demo data — see "Data source" below.*

## Why three engines

| Engine | Approach | Trade-off |
|---|---|---|
| **GBM** (Geometric Brownian Motion) | Classic model, multivariate Normal returns | Fast, standard — but understates tail/crash risk |
| **Multivariate Student-t** | Fatter-tailed parametric distribution, degrees-of-freedom estimated from the data's own kurtosis | More realistic tails, still assumes a specific distribution shape |
| **Historical Block Bootstrap** | Resamples real contiguous blocks of historical joint returns | No distributional assumption at all — preserves real fat tails, skew, and volatility clustering directly from history |

Running all three and comparing outputs is a practical application of **model risk** management: instead of trusting one model's numbers, you see how much your risk estimates shift depending on the tail assumption, and lean on the least-assumption-heavy one (bootstrap) as the sanity check.

## Skills demonstrated

- **Stochastic simulation**: correlated multivariate random path generation via Cholesky decomposition
- **Statistical modeling**: parameter estimation (mean, covariance, skew, excess kurtosis) from historical return data; Student-t degrees-of-freedom calibration
- **Resampling methods**: block bootstrap for non-parametric, autocorrelation-preserving simulation
- **Risk analytics**: Value-at-Risk, Conditional VaR / Expected Shortfall, max drawdown distribution, Sharpe/Sortino ratios
- **Numerical computing**: fully vectorized NumPy (no per-simulation Python loops); 10,000 simulations × 3 models × 5-year horizon runs in ~14 seconds
- **Data engineering**: aligning asset classes with different trading calendars (crypto trades 24/7, equities trade weekdays only), graceful fallback handling for data-source failures
- **Software design**: dataclass-based configuration, type-hinted functions, clear separation between data acquisition, statistics, simulation, metrics, and visualization

## Quick start

```bash
git clone https://github.com/<your-username>/portfolio-monte-carlo.git
cd portfolio-monte-carlo
pip install -r requirements.txt
python portfolio_monte_carlo.py
```

Edit the `CONFIG` block at the top of `portfolio_monte_carlo.py` with your own tickers, weights, and investment amount:

```python
CONFIG = PortfolioConfig(
    tickers={
        "SPY": 0.25,
        "QQQ": 0.15,
        "AAPL": 0.10,
        "BTC-USD": 0.30,
        "ETH-USD": 0.20,
    },
    initial_investment=10_000,
    horizon_years=5,
    n_simulations=10_000,
    rebalance_freq="Q",   # None | "M" | "Q" | "A"
)
```

## Output

Running the script prints, for each engine:
- Historical asset statistics (annualized return/vol, skew, excess kurtosis)
- Terminal portfolio value percentiles (5th–95th)
- VaR / CVaR at your chosen confidence levels
- Max drawdown, Sharpe, and Sortino statistics
- A model-risk comparison table across all three engines

...and saves `portfolio_simulation_results.png`: a fan chart, terminal value histogram, drawdown distribution, and correlation heatmap.

## Data source

Live prices are pulled from Yahoo Finance via `yfinance`. If the data source is unreachable, the script automatically falls back to a synthetic fat-tailed dataset (clearly flagged in the console output) so the pipeline can still be tested end to end — this is what generated the sample image above.

## Disclaimer

This is an educational/analytical project, not financial advice. All three engines project forward using *historical* return, volatility, and correlation statistics, which may not hold in the future — especially for crypto, whose short price history has already spanned several distinct market regimes. Treat the tail outcomes as a floor on how bad things can get, not a ceiling.
