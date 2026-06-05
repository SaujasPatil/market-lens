# Market Lens — Stock Analytics & Honest Forecasting

A multi-page financial analytics app that analyzes stock performance, macroeconomic
context, and news sentiment — and forecasts a **calibrated volatility-based range**
instead of pretending to predict exact prices.

Built with Python, Streamlit, scikit-learn, FinBERT, and the FRED API.

---

## The Story Behind This Project

This project started with a common goal: *predict future stock prices.* It ended
somewhere more honest — and more useful.

Along the way, every "good" result turned out to be an illusion that careful testing
exposed:

- **Predicting next-day direction** scored ~48% — a coin flip.
- **Smoothing the target** jumped it to 65% — but testing revealed the smoothing was
  leaking future information. Fake.
- **Predicting a month ahead** hit 69% — but a dumb "stocks usually go up" baseline
  already scored ~68% on its own. The model was adding almost nothing.
- **Switching to a volatility model** lost to a one-line baseline: *"next month's
  volatility ≈ last month's."*

The takeaway is a well-documented reality in finance: short-horizon price direction is
very close to random (consistent with the efficient-market hypothesis). So instead of
shipping a confident lie, this app does something it can actually back up — it shows an
**honest range of expected movement** and **proves that range is trustworthy** with a
calibration backtest.

---

## What It Does

**Single Stock Dashboard** — price metrics, trend analysis, moving averages, and a
portfolio profit/loss tracker.

**Stock Comparison** — normalized performance and risk (volatility) across multiple
tickers side by side.

**Stock Forecast** — the core feature:
- A **volatility-based forecast range** (a cone that widens with the square root of
  time) showing how far the price could realistically move.
- A **plain-dollar risk translation** — enter an amount, see the likely range in real
  money.
- **Macro context** from the FRED API (Fed funds rate, inflation, unemployment).
- **News sentiment** scored by FinBERT.
- A **calibration backtest** that validates the forecast range against history.

---

## Results

The forecast range targets one standard deviation (~68% coverage in theory). Measured
across **17 stocks** spanning mega-cap tech, defensive names, high-volatility names, and
broad-market ETFs, across **three horizons**:

| Horizon | Avg Coverage | Range Across Stocks |
|---------|--------------|---------------------|
| 7-day   | 67.0%        | 64.9% – 68.2%       |
| 14-day  | 65.0%        | 61.6% – 70.0%       |
| 30-day  | 64.2%        | 58.5% – 71.7%       |

Coverage sits just under the 68% target and drifts lower at longer horizons and on
volatile names — exactly the "fat tails" effect (extreme moves happen more often than a
normal distribution predicts). In other words, the range is **well-calibrated**: it
contains the real price about as often as the statistics say it should.

---

## Tech Stack

- **Python**, **Streamlit** — app and UI
- **scikit-learn** — Gradient Boosting, feature scaling, validation
- **FinBERT** (`transformers`, `torch`) — financial news sentiment
- **yfinance** — market data
- **FRED API** — macroeconomic indicators
- **Plotly** — interactive charts

---

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/SaujasPatil/market-lens.git
cd market-lens

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your FRED API key
#    Copy the template, then put your real key in the new .env file
cp .env.example .env
#    Edit .env and set FRED_API_KEY=your_actual_key
#    (Get a free key at https://fred.stlouisfed.org/docs/api/api_key.html)

# 5. Run it
streamlit run app.py
```

---

## Honest Limitations

- The tool does **not** predict price direction (up vs. down) — testing showed this is
  near-random at short horizons, so the app deliberately doesn't claim it.
- Backtests here cover recent years — a mostly calm, rising market. Rare crash periods
  (2008, March 2020) would show more escapes from the range.
- News sentiment and macro data are shown as **context**, not as inputs to a directional
  prediction.

---

## What I Learned

The most valuable result wasn't a model — it was learning to catch a model fooling me.
Building the full ML pipeline mattered, but building the tests that exposed data
leakage, trend bias, and a baseline beating a complex model mattered more. The honest
tool is the one worth shipping.