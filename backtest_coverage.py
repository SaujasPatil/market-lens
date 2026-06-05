"""
Multi-stock calibration backtest for the volatility-based forecast range.

Runs the SAME backtest logic used in the app (a one-standard-deviation
volatility cone) across a representative basket of stocks and all three
forecast horizons (7, 14, 30 days), then reports the real coverage:
how often the actual future price landed inside the predicted range.

Run from your project folder (with your venv active):
    python backtest_coverage.py

It prints a per-stock table and the aggregate average / min / max for
each horizon. Use those measured numbers on your resume.
"""

import yfinance as yf
import pandas as pd

# A representative spread: mega-cap tech, defensive/stable, high-volatility,
# financials/energy, and broad-market ETFs.
TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META",   # mega-cap tech
    "JNJ", "PG", "KO", "WMT",                   # defensive / stable
    "TSLA", "NVDA", "AMD", "COIN",              # high volatility
    "JPM", "XOM",                               # financials / energy
    "SPY", "QQQ",                               # broad-market ETFs
]

HORIZONS = [7, 14, 30]
PERIOD = "5y"


def coverage_for(prices, horizon):
    """Return % of past windows where the actual future price fell inside
    the one-standard-deviation volatility range. Mirrors the app exactly."""
    prices = prices.reset_index(drop=True)
    daily_returns = prices.pct_change()

    inside = 0
    total = 0
    for t in range(20, len(prices) - horizon):
        vol_t = daily_returns.iloc[t - 19: t + 1].std()
        price_t = prices.iloc[t]
        band = price_t * vol_t * (horizon ** 0.5)
        actual_future = prices.iloc[t + horizon]
        if price_t - band <= actual_future <= price_t + band:
            inside += 1
        total += 1

    if total == 0:
        return None, 0
    return inside / total * 100, total


def main():
    rows = []
    print(f"Downloading {PERIOD} of data for {len(TICKERS)} tickers...\n")

    for ticker in TICKERS:
        try:
            data = yf.Ticker(ticker).history(period=PERIOD)
            if data.empty or len(data) < 60:
                print(f"  {ticker:5s}  skipped (not enough data)")
                continue
            prices = data["Close"]
            row = {"Ticker": ticker}
            for h in HORIZONS:
                cov, n = coverage_for(prices, h)
                row[f"{h}d"] = round(cov, 1) if cov is not None else None
            rows.append(row)
            cov_str = "  ".join(
                f"{h}d={row[f'{h}d']}%" for h in HORIZONS
            )
            print(f"  {ticker:5s}  {cov_str}")
        except Exception as e:
            print(f"  {ticker:5s}  error: {e}")

    if not rows:
        print("\nNo results — check your internet connection or ticker list.")
        return

    df = pd.DataFrame(rows)

    print("\n" + "=" * 50)
    print("PER-STOCK COVERAGE (% of time price stayed in range)")
    print("=" * 50)
    print(df.to_string(index=False))

    print("\n" + "=" * 50)
    print("AGGREGATE ACROSS ALL STOCKS")
    print("=" * 50)
    for h in HORIZONS:
        col = df[f"{h}d"].dropna()
        print(
            f"  {h:2d}-day horizon:  "
            f"average {col.mean():.1f}%   "
            f"range {col.min():.1f}%-{col.max():.1f}%   "
            f"(n={len(col)} stocks)"
        )

    print(
        "\nThese are the real, measured numbers. The average is the single "
        "figure to cite; the range shows how it varies across stock types."
    )


if __name__ == "__main__":
    main()
