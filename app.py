import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
import os
import requests
from transformers import pipeline
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from dotenv import load_dotenv
load_dotenv()


# ----------------------------------------------------------------------
# PAGE CONFIG + THEME
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Market Lens",
    page_icon="\U0001F4C8",
    layout="wide",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

html, body, [class*="css"], .stMarkdown, p, label, span {
    font-family: 'IBM Plex Sans', sans-serif;
}

h1, h2, h3, h4 {
    font-family: 'Fraunces', Georgia, serif !important;
    letter-spacing: -0.015em;
    color: #F3EEE4 !important;
}
h1 { font-weight: 700 !important; }

.stApp {
    background:
        radial-gradient(1100px 520px at 82% -12%, rgba(224,163,62,0.07), transparent 60%),
        radial-gradient(900px 500px at 0% 110%, rgba(111,178,134,0.05), transparent 55%),
        #12110F;
}

[data-testid="stMetric"] {
    background: #1C1A17;
    border: 1px solid #2E2A24;
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.25);
}
[data-testid="stMetricValue"] {
    font-family: 'IBM Plex Mono', monospace;
    font-weight: 500;
}
[data-testid="stMetricLabel"] {
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-size: 0.72rem !important;
    opacity: 0.75;
}

[data-testid="stSidebar"] {
    background: #161512;
    border-right: 1px solid #2E2A24;
}

button[data-baseweb="tab"] {
    font-family: 'IBM Plex Sans', sans-serif;
    font-weight: 600;
    letter-spacing: 0.01em;
}
[data-baseweb="tab-list"] { gap: 6px; }

hr { border-color: #2E2A24; }

.lens-hero {
    border: 1px solid #2E2A24;
    border-radius: 18px;
    padding: 26px 30px;
    background: linear-gradient(135deg, rgba(224,163,62,0.10), rgba(28,26,23,0.6));
    margin-bottom: 8px;
}
.lens-hero h1 { margin-bottom: 4px; }
.lens-kicker {
    text-transform: uppercase;
    letter-spacing: 0.22em;
    font-size: 0.7rem;
    color: #E0A33E;
    font-weight: 600;
}
.lens-sub { opacity: 0.78; font-size: 0.95rem; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------
# DATA HELPERS (cached for speed)
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_sentiment_model():
    return pipeline("text-classification", model="ProsusAI/finbert")


@st.cache_data(ttl=900, show_spinner=False)
def load_history(ticker, period):
    return yf.Ticker(ticker).history(period=period)


@st.cache_data(ttl=3600, show_spinner=False)
def get_fred_latest_value(series_id):
    fred_api_key = os.getenv("FRED_API_KEY")
    if fred_api_key is None:
        return "Missing API Key", "No FRED_API_KEY found"

    url = "https://api.stlouisfed.org/fred/series/observations"
    params = {
        "series_id": series_id,
        "api_key": fred_api_key,
        "file_type": "json",
        "sort_order": "desc",
        "limit": 1,
    }
    try:
        response = requests.get(url, params=params, timeout=10)
        data = response.json()
    except Exception as e:
        return "Error", f"FRED request failed: {e}"

    if "observations" not in data:
        return "Error", data.get("error_message", "FRED did not return observations")

    latest_observation = data["observations"][0]
    return latest_observation["date"], latest_observation["value"]


@st.cache_data(ttl=3600, show_spinner=False)
def get_fred_inflation_rate():
    fred_api_key = os.getenv("FRED_API_KEY")
    if fred_api_key is None:
        return "Missing API Key", 0

    url = "https://api.stlouisfed.org/fred/series/observations"
    params = {
        "series_id": "CPIAUCSL",
        "api_key": fred_api_key,
        "file_type": "json",
        "sort_order": "desc",
        "limit": 13,
    }
    try:
        response = requests.get(url, params=params, timeout=10)
        data = response.json()
    except Exception:
        return "Error", 0

    if "observations" not in data:
        return "Error", 0

    observations = data["observations"]
    latest_cpi = float(observations[0]["value"])
    cpi_12_months_ago = float(observations[12]["value"])
    inflation_rate = ((latest_cpi - cpi_12_months_ago) / cpi_12_months_ago) * 100
    return observations[0]["date"], inflation_rate


def classify_headline_ai(headline):
    model = load_sentiment_model()
    result = model(headline)[0]
    label = result["label"].lower()
    if label == "positive":
        return "Positive"
    elif label == "negative":
        return "Negative"
    return "Neutral"


# ----------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ----------------------------------------------------------------------
st.sidebar.markdown("### Market Lens")
st.sidebar.caption("An honest look at price, risk, and context.")
page = st.sidebar.radio(
    "Choose a Page",
    ["Single Stock Dashboard", "Stock Comparison", "Stock Forecast"],
)


# ======================================================================
# PAGE 1 — SINGLE STOCK DASHBOARD
# ======================================================================
if page == "Single Stock Dashboard":
    st.markdown(
        """
        <div class="lens-hero">
            <div class="lens-kicker">Single Stock</div>
            <h1>Stock Dashboard</h1>
            <div class="lens-sub">Price, trends, portfolio performance, and signals in one place.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.header("Single Stock Controls")
    ticker_symbol = st.sidebar.text_input("Stock Symbol:")
    time_period = st.sidebar.selectbox("Time Period", ["1mo", "3mo", "6mo", "1y", "5y"])

    if ticker_symbol:
        data = load_history(ticker_symbol, time_period)

        if data.empty:
            st.error("No data found. Please enter a valid stock symbol.")
        else:
            current_price = data["Close"].iloc[-1]
            starting_price = data["Close"].iloc[0]
            percent_change = ((current_price - starting_price) / starting_price) * 100
            highest_price = data["High"].max()
            lowest_price = data["Low"].min()

            st.subheader("Key Metrics")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Current Price", f"${current_price:.2f}")
            col2.metric("Change", f"{percent_change:.2f}%")
            col3.metric("High", f"${highest_price:.2f}")
            col4.metric("Low", f"${lowest_price:.2f}")

            st.divider()
            st.subheader("Price Trend")
            st.line_chart(data["Close"])

            st.divider()
            st.subheader("Portfolio Tracker")
            col1, col2 = st.columns(2)
            with col1:
                shares = st.number_input("Number of Shares", min_value=0, value=10)
            with col2:
                buy_price = st.number_input("Buy Price per Share", min_value=0.0, value=100.0)

            portfolio_value = shares * current_price
            amount_invested = shares * buy_price
            profit_loss = portfolio_value - amount_invested

            col1, col2, col3 = st.columns(3)
            col1.metric("Portfolio Value", f"${portfolio_value:.2f}")
            col2.metric("Amount Invested", f"${amount_invested:.2f}")
            col3.metric("Profit / Loss", f"${profit_loss:.2f}")

            if profit_loss > 0:
                st.success("You are currently in profit.")
            elif profit_loss < 0:
                st.warning("You are currently at a loss.")
            else:
                st.info("You are currently breaking even.")

            st.divider()
            st.subheader("Trend Analysis")
            if len(data) >= 20:
                data["20 Day Average"] = data["Close"].rolling(window=20).mean()
                st.line_chart(data[["Close", "20 Day Average"]])
                latest_average = data["20 Day Average"].iloc[-1]
                if pd.notna(latest_average):
                    if current_price > latest_average:
                        st.success("Trading above its 20-day average — may suggest an upward trend.")
                    else:
                        st.warning("Trading below its 20-day average — may suggest a weaker trend.")
                else:
                    st.info("Not enough data yet to calculate the 20-day average.")
            else:
                st.info("Not enough data yet to calculate the 20-day average.")

            st.divider()
            st.subheader("Recent Stock Data")
            st.dataframe(data.tail(), use_container_width=True)
    else:
        st.info("Enter a stock symbol in the sidebar to begin.")


# ======================================================================
# PAGE 2 — STOCK COMPARISON
# ======================================================================
elif page == "Stock Comparison":
    st.markdown(
        """
        <div class="lens-hero">
            <div class="lens-kicker">Side by Side</div>
            <h1>Stock Comparison</h1>
            <div class="lens-sub">Compare performance and risk across multiple tickers.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.header("Comparison Controls")
    comparison_tickers = st.sidebar.text_input("Enter stock symbols separated by commas")
    comparison_period = st.sidebar.selectbox(
        "Comparison Time Period", ["1mo", "3mo", "6mo", "1y", "5y"]
    )

    if not comparison_tickers:
        st.info("Enter stock symbols like AAPL, MSFT, TSLA to begin comparison.")
    else:
        tickers = [t.strip().upper() for t in comparison_tickers.split(",")]
        st.subheader("Selected Stocks")
        st.write(", ".join(tickers))
        st.divider()

        comparison_data = pd.DataFrame()
        performance_data = []

        for ticker in tickers:
            data = load_history(ticker, comparison_period)
            if not data.empty:
                comparison_data[ticker] = data["Close"]
                start_price = data["Close"].iloc[0]
                end_price = data["Close"].iloc[-1]
                percent_change = ((end_price - start_price) / start_price) * 100
                daily_return = data["Close"].pct_change()
                volatility = daily_return.std() * 100
                performance_data.append({
                    "Ticker": ticker,
                    "Start Price": round(start_price, 2),
                    "End Price": round(end_price, 2),
                    "Percent Change": round(percent_change, 2),
                    "Volatility (%)": round(volatility, 2),
                })

        st.subheader("Normalized Performance Comparison")
        st.caption("All stocks rebased to 100 at the start, so you compare growth, not price.")
        normalized_data = comparison_data / comparison_data.iloc[0] * 100
        st.line_chart(normalized_data)
        st.divider()

        st.subheader("Recent Prices")
        st.dataframe(comparison_data.tail(), use_container_width=True)
        st.divider()

        st.subheader("Performance Summary")
        performance_df = pd.DataFrame(performance_data)
        st.dataframe(performance_df, use_container_width=True)

        if not performance_df.empty:
            best_stock = performance_df.loc[performance_df["Percent Change"].idxmax()]
            worst_stock = performance_df.loc[performance_df["Percent Change"].idxmin()]
            most_volatile = performance_df.loc[performance_df["Volatility (%)"].idxmax()]
            most_stable = performance_df.loc[performance_df["Volatility (%)"].idxmin()]

            col1, col2 = st.columns(2)
            with col1:
                st.success(f"Best Performer: {best_stock['Ticker']} ({best_stock['Percent Change']}%)")
                st.error(f"Most Volatile: {most_volatile['Ticker']} ({most_volatile['Volatility (%)']}%)")
            with col2:
                st.warning(f"Worst Performer: {worst_stock['Ticker']} ({worst_stock['Percent Change']}%)")
                st.info(f"Most Stable: {most_stable['Ticker']} ({most_stable['Volatility (%)']}%)")


# ======================================================================
# PAGE 3 — STOCK FORECAST
# ======================================================================
elif page == "Stock Forecast":
    st.markdown(
        """
        <div class="lens-hero">
            <div class="lens-kicker">Honest Forecasting</div>
            <h1>Stock Forecast</h1>
            <div class="lens-sub">An expected range built on volatility — risk you can see, not a fake prediction.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.header("Forecast Controls")
    forecast_ticker = st.sidebar.text_input("Forecast Stock Symbol")
    forecast_period = st.sidebar.selectbox("Historical Period", ["3mo", "6mo", "1y", "5y"], index=3)
    forecast_days = st.sidebar.selectbox("Days to Forecast", [7, 14, 30])
    forecast_model_type = st.sidebar.selectbox(
        "Mode", ["Basic Forecast", "Enhanced Forecast"], index=1
    )

    if not forecast_ticker:
        st.info("Enter a stock symbol in the sidebar to begin.")
    else:
        forecast_stock = yf.Ticker(forecast_ticker)
        forecast_data = load_history(forecast_ticker, forecast_period)

        if forecast_data.empty:
            st.error("No data found. Please enter a valid stock symbol.")
        else:
            with st.spinner("Analyzing price, risk, and context..."):
                # ---------------- MACRO ----------------
                fed_date, fed_funds_rate = get_fred_latest_value("FEDFUNDS")
                fed_ok = fed_date not in ("Error", "Missing API Key")
                fed_funds_rate = float(fed_funds_rate) if fed_ok else 0.0

                inf_date, inflation_rate = get_fred_inflation_rate()
                inf_ok = inf_date not in ("Error", "Missing API Key")
                inflation_rate = float(inflation_rate) if inf_ok else 0.0

                unemp_date, unemployment_rate = get_fred_latest_value("UNRATE")
                unemp_ok = unemp_date not in ("Error", "Missing API Key")
                unemployment_rate = float(unemployment_rate) if unemp_ok else None

                macro_score = 0
                if fed_funds_rate < 3:
                    macro_score += 1
                elif fed_funds_rate > 5:
                    macro_score -= 1
                if inflation_rate < 3:
                    macro_score += 1
                elif inflation_rate > 5:
                    macro_score -= 1
                if unemployment_rate is not None:
                    if unemployment_rate < 4:
                        macro_score += 1
                    elif unemployment_rate > 5:
                        macro_score -= 1

                # ---------------- SENTIMENT ----------------
                sentiment_score = 0
                positive_count = 0
                negative_count = 0
                analyzed_news = []
                news_error = None
                if forecast_model_type == "Enhanced Forecast":
                    try:
                        news = forecast_stock.news
                        if news:
                            for article in news[:5]:
                                content = article.get("content", {})
                                title = content.get("title") or article.get("title", "No title available")
                                pub_date = content.get("pubDate") or article.get("pubDate", "")
                                summary = content.get("summary") or article.get("summary", "")
                                sentiment = classify_headline_ai(title)
                                analyzed_news.append({
                                    "title": title, "pub_date": pub_date,
                                    "summary": summary, "sentiment": sentiment,
                                })
                                if sentiment == "Positive":
                                    positive_count += 1
                                elif sentiment == "Negative":
                                    negative_count += 1
                            sentiment_score = positive_count - negative_count
                    except Exception as e:
                        news_error = str(e)

                # ---------------- MARKET HEALTH ----------------
                market_health_score = 50 + macro_score * 10 + sentiment_score * 5
                market_health_score = max(0, min(100, market_health_score))

                # ---------------- INDICATORS ----------------
                forecast_df = forecast_data[["Close", "Volume"]].copy()
                forecast_df["MA20"] = forecast_df["Close"].rolling(20).mean()
                forecast_df["MA50"] = forecast_df["Close"].rolling(50).mean()
                forecast_df["EMA12"] = forecast_df["Close"].ewm(span=12).mean()
                forecast_df["EMA26"] = forecast_df["Close"].ewm(span=26).mean()
                forecast_df["MACD"] = forecast_df["EMA12"] - forecast_df["EMA26"]

                rolling_std = forecast_df["Close"].rolling(20).std()
                forecast_df["BB_Upper"] = forecast_df["MA20"] + (rolling_std * 2)
                forecast_df["BB_Lower"] = forecast_df["MA20"] - (rolling_std * 2)
                forecast_df["BB_Position"] = (
                    (forecast_df["Close"] - forecast_df["BB_Lower"]) /
                    (forecast_df["BB_Upper"] - forecast_df["BB_Lower"])
                )

                delta = forecast_df["Close"].diff()
                gain = delta.where(delta > 0, 0)
                loss = -delta.where(delta < 0, 0)
                avg_gain = gain.rolling(14).mean()
                avg_loss = loss.rolling(14).mean()
                rs = avg_gain / avg_loss
                forecast_df["RSI"] = 100 - (100 / (1 + rs))

                forecast_df["Return"] = forecast_df["Close"].pct_change()
                for n in [5, 10, 20, 50, 100, 200]:
                    forecast_df[f"Return_{n}"] = forecast_df["Close"].pct_change(n)
                for n in [5, 10, 20]:
                    forecast_df[f"Volatility_{n}"] = forecast_df["Return"].rolling(n).std()

                forecast_df["MA_Ratio"] = forecast_df["MA20"] / forecast_df["MA50"]
                forecast_df["Price_vs_MA20"] = forecast_df["Close"] / forecast_df["MA20"]
                forecast_df["Price_vs_MA50"] = forecast_df["Close"] / forecast_df["MA50"]
                forecast_df["MA20_Above_MA50"] = (forecast_df["MA20"] > forecast_df["MA50"]).astype(int)
                forecast_df["Price_Above_MA50"] = (forecast_df["Close"] > forecast_df["MA50"]).astype(int)
                forecast_df["Momentum_Score"] = (
                    forecast_df["RSI"] / 100 + forecast_df["BB_Position"] +
                    (forecast_df["MACD"] > 0).astype(int)
                ) / 3
                forecast_df["Trend_Strength"] = abs(
                    forecast_df["Close"] - forecast_df["MA20"]
                ) / forecast_df["MA20"]

                # Target: next-month realized volatility
                daily_ret = forecast_df["Close"].pct_change()
                forecast_df["Target"] = daily_ret.rolling(20).std().shift(-20)

                forecast_df = forecast_df.dropna(axis=1, thresh=int(0.7 * len(forecast_df)))
                forecast_df = forecast_df.dropna()
                rows_for_training = len(forecast_df)
                forecast_df = forecast_df.reset_index()
                forecast_df["Day"] = range(len(forecast_df))

                # ---------------- MODEL EXPERIMENT ----------------
                model_ok = rows_for_training > 60 and "Volatility_20" in forecast_df.columns
                r2 = mae = baseline_mae = None
                importance_df = None
                if model_ok:
                    exclude_cols = ["Close", "Target", "Day", "Date"]
                    X = forecast_df.drop(columns=[c for c in exclude_cols if c in forecast_df.columns])
                    Y = forecast_df["Target"]
                    X_train, X_test, Y_train, Y_test = train_test_split(
                        X, Y, test_size=0.2, shuffle=False
                    )
                    model = Pipeline([
                        ("scaler", StandardScaler()),
                        ("regressor", GradientBoostingRegressor(
                            n_estimators=200, max_depth=3, learning_rate=0.01,
                            subsample=0.8, min_samples_leaf=5, random_state=42,
                        )),
                    ])
                    model.fit(X_train, Y_train)
                    baseline_prediction = X_test["Volatility_20"].values
                    baseline_mae = mean_absolute_error(Y_test, baseline_prediction)
                    test_predictions = model.predict(X_test)
                    mae = mean_absolute_error(Y_test, test_predictions)
                    r2 = r2_score(Y_test, test_predictions)
                    importance_df = pd.DataFrame({
                        "Feature": X.columns,
                        "Importance": model.named_steps["regressor"].feature_importances_,
                    }).sort_values("Importance", ascending=False)

                # ---------------- VOLATILITY CONE ----------------
                recent_daily_vol = forecast_df["Close"].pct_change().tail(20).std()
                current_price = forecast_df["Close"].iloc[-1]
                last_day_index = forecast_df["Day"].iloc[-1]
                range_pct = recent_daily_vol * (forecast_days ** 0.5)

                cone_days = list(range(1, forecast_days + 1))
                cone_center, cone_upper, cone_lower = [], [], []
                for h in cone_days:
                    band = current_price * recent_daily_vol * (h ** 0.5)
                    cone_center.append(current_price)
                    cone_upper.append(current_price + band)
                    cone_lower.append(current_price - band)
                forecast_results = pd.DataFrame({
                    "Day": [last_day_index + d for d in cone_days],
                    "Center": cone_center,
                    "Upper Bound": cone_upper,
                    "Lower Bound": cone_lower,
                })

                # ---------------- BACKTEST ----------------
                backtest_prices = forecast_data["Close"].reset_index(drop=True)
                daily_returns_full = backtest_prices.pct_change()
                inside_count = 0
                total_count = 0
                for t in range(20, len(backtest_prices) - forecast_days):
                    vol_t = daily_returns_full.iloc[t - 19: t + 1].std()
                    price_t = backtest_prices.iloc[t]
                    band_t = price_t * vol_t * (forecast_days ** 0.5)
                    actual_future = backtest_prices.iloc[t + forecast_days]
                    if price_t - band_t <= actual_future <= price_t + band_t:
                        inside_count += 1
                    total_count += 1
                coverage = (inside_count / total_count * 100) if total_count > 0 else None

            # ================= RENDER (tabs) =================
            tab_overview, tab_context, tab_forecast, tab_trust = st.tabs(
                ["  Overview  ", "  Macro & News  ", "  Forecast  ", "  Trust Check  "]
            )

            # ---- OVERVIEW ----
            with tab_overview:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Current Price", f"${current_price:.2f}")
                c2.metric("Expected Move", f"±{range_pct * 100:.1f}%", help=f"Over the next {forecast_days} days")
                c3.metric("Recent Volatility", f"{recent_daily_vol * 100:.2f}%/day")
                c4.metric("Market Health", f"{market_health_score}/100")

                st.subheader("Historical Closing Price")
                st.line_chart(forecast_data["Close"])

                st.subheader("Latest Technical Indicators")
                indicator_cols = [c for c in ["Close", "Volume", "MA20", "MA50", "RSI"]
                                  if c in forecast_df.columns]
                st.dataframe(forecast_df[indicator_cols].tail(), use_container_width=True)

            # ---- MACRO & NEWS ----
            with tab_context:
                st.subheader("Macro Backdrop")
                m1, m2, m3 = st.columns(3)
                m1.metric("Fed Funds Rate", f"{fed_funds_rate:.2f}%" if fed_ok else "N/A")
                m2.metric("Inflation (YoY)", f"{inflation_rate:.2f}%" if inf_ok else "N/A")
                m3.metric("Unemployment", f"{unemployment_rate:.2f}%" if unemp_ok else "N/A")
                if not fed_ok:
                    st.caption("FRED data unavailable — check your FRED_API_KEY.")

                if macro_score > 0:
                    st.success("Supportive macro backdrop (lower rates / contained inflation).")
                elif macro_score < 0:
                    st.warning("Headwind macro backdrop (higher rates / elevated inflation).")
                else:
                    st.info("Neutral macro backdrop.")

                st.divider()
                st.subheader("Market Health Score")
                st.progress(market_health_score / 100)
                st.caption(
                    f"{market_health_score}/100 — a context blend of macro and news tone. "
                    "This is background color, not a buy/sell signal."
                )

                if forecast_model_type == "Enhanced Forecast":
                    st.divider()
                    st.subheader("News Sentiment")
                    if news_error:
                        st.error(f"News loading error: {news_error}")
                    s1, s2, s3 = st.columns(3)
                    s1.metric("Positive", positive_count)
                    s2.metric("Negative", negative_count)
                    s3.metric("Net Score", sentiment_score)

                    if analyzed_news:
                        for item in analyzed_news:
                            color = {"Positive": "green", "Negative": "red"}.get(item["sentiment"], "blue")
                            with st.container(border=True):
                                st.markdown(f"**{item['title']}**")
                                st.markdown(f":{color}[{item['sentiment']}]")
                                if item["pub_date"]:
                                    st.caption(item["pub_date"])
                                if item["summary"]:
                                    st.write(item["summary"])
                    else:
                        st.info("No news available right now.")
                else:
                    st.info("Switch to Enhanced Forecast in the sidebar to add news sentiment.")

            # ---- FORECAST ----
            with tab_forecast:
                st.subheader("Expected Range")
                st.write(
                    f"Based on recent volatility, over the next **{forecast_days} days** this stock "
                    f"is likely to stay within roughly **±{range_pct * 100:.1f}%** of its current "
                    "price. This shows expected movement, not direction."
                )
                st.info(
                    "This tool does not predict direction (up vs down). Testing showed direction "
                    "on this data is near random, consistent with efficient-market behavior. It "
                    "instead shows a realistic range of expected movement."
                )

                st.subheader("What This Means For Your Money")
                investment_amount = st.number_input(
                    "How much are you thinking of investing?",
                    min_value=0.0, value=1000.0, step=100.0,
                )
                low_value = investment_amount * (1 - range_pct)
                high_value = investment_amount * (1 + range_pct)
                swing = investment_amount * range_pct
                d1, d2, d3 = st.columns(3)
                d1.metric("Low End", f"${low_value:,.2f}")
                d2.metric("Starting", f"${investment_amount:,.2f}")
                d3.metric("High End", f"${high_value:,.2f}")
                st.write(
                    f"A **${investment_amount:,.2f}** position could realistically be worth "
                    f"anywhere from **${low_value:,.2f}** to **${high_value:,.2f}** over the next "
                    f"{forecast_days} days — a typical swing of about **±${swing:,.2f}**."
                )
                st.caption(
                    "A range of likely movement based on past volatility, not a prediction of "
                    "gains or losses. Actual results can land outside this range, especially "
                    "around earnings or major news."
                )

                st.divider()
                st.subheader("Forecast Graph")
                fig = go.Figure()
                hist_view = forecast_df.tail(max(60, forecast_days * 2))
                fig.add_trace(go.Scatter(
                    x=hist_view["Day"], y=hist_view["Close"], mode="lines",
                    name="Historical", line=dict(color="#5B8DEF", width=2),
                ))
                fig.add_trace(go.Scatter(
                    x=forecast_results["Day"], y=forecast_results["Center"], mode="lines",
                    name="Current price (no directional call)",
                    line=dict(color="#E0A33E", dash="dash", width=2),
                ))
                fig.add_trace(go.Scatter(
                    x=forecast_results["Day"], y=forecast_results["Upper Bound"], mode="lines",
                    line=dict(width=0), showlegend=False, hoverinfo="skip",
                ))
                fig.add_trace(go.Scatter(
                    x=forecast_results["Day"], y=forecast_results["Lower Bound"], mode="lines",
                    fill="tonexty", fillcolor="rgba(224,163,62,0.18)", line=dict(width=0),
                    name="Expected Range", hoverinfo="skip",
                ))
                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    xaxis_title="Day", yaxis_title="Price",
                    legend_title="", margin=dict(t=20, b=20),
                    font=dict(family="IBM Plex Sans"),
                )
                st.plotly_chart(fig, use_container_width=True)

                with st.expander("See the forecast range as a table"):
                    st.dataframe(forecast_results, use_container_width=True)

            # ---- TRUST CHECK ----
            with tab_trust:
                st.subheader("Backtest: Is the Forecast Range Trustworthy?")
                st.write(
                    "At hundreds of past dates we drew this same volatility range using only the "
                    "data available then, then checked what the price actually did next. A "
                    "trustworthy range should contain the real price most of the time."
                )
                if coverage is not None:
                    b1, b2 = st.columns(2)
                    b1.metric("Coverage", f"{coverage:.1f}%")
                    b2.metric("Windows Tested", f"{total_count}")
                    st.caption(
                        "A one-standard-deviation range should capture roughly 68% of outcomes if "
                        "moves were perfectly normal. Stocks have 'fat tails', so a bit lower is normal."
                    )
                    if coverage >= 60:
                        st.success("Well-calibrated: captures about as much as expected — an honest picture of risk.")
                    elif coverage >= 50:
                        st.info("Reasonably calibrated but a touch narrow — real prices escape a bit more than a normal curve predicts.")
                    else:
                        st.warning("Too narrow for this stock: prices escape more often than expected. Treat with extra caution.")
                else:
                    st.info("Not enough history to run the backtest. Try a longer period.")

                st.divider()
                with st.expander("Model Experiment — why we use the simple method"):
                    st.write(
                        "We also trained a Gradient Boosting model on 20+ technical indicators to "
                        "predict volatility. Here's how it did against the dead-simple baseline of "
                        "'next month ≈ last month'."
                    )
                    if model_ok:
                        e1, e2, e3 = st.columns(3)
                        e1.metric("Model MAE", f"{mae:.5f}")
                        e2.metric("Baseline MAE", f"{baseline_mae:.5f}")
                        e3.metric("Model R²", f"{r2:.2f}")
                        if baseline_mae <= mae:
                            st.warning(
                                "The simple baseline matched or beat the model — so we ship the "
                                "baseline. A one-line rule beating a complex model is a real, "
                                "well-known result in finance, not a failure."
                            )
                        else:
                            st.success("The model edged out the baseline on this ticker.")
                        st.caption("Feature importance (what the model leaned on most):")
                        st.dataframe(importance_df, use_container_width=True)
                    else:
                        st.info("Not enough data to run the model experiment — try a 1y or 5y period.")

                st.divider()
                st.caption(
                    "Limitation: backtests here cover recent years, a mostly calm, rising market. "
                    "Rare crash periods (2008, March 2020) would show more escapes from the range."
                )
