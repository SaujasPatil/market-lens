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
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,700;9..144,900&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

:root {
    --ink: #100F0D;
    --panel: #1A1816;
    --panel-2: #221F1B;
    --line: #2C2823;
    --text: #ECE7DE;
    --muted: #9C958A;
    --amber: #E0A33E;
    --amber-soft: rgba(224,163,62,0.14);
    --green: #6FB286;
    --green-soft: rgba(111,178,134,0.16);
    --red: #D7866B;
    --red-soft: rgba(215,134,107,0.16);
    --blue: #6E9BF0;
    --blue-soft: rgba(110,155,240,0.16);
}

html, body, [class*="css"], .stMarkdown, p, label, span, div {
    font-family: 'IBM Plex Sans', sans-serif;
}
h1, h2, h3, h4 {
    font-family: 'Fraunces', Georgia, serif !important;
    letter-spacing: -0.018em;
    color: #F5F0E6 !important;
}

/* App background: layered warm glow + faint grid */
.stApp {
    background:
        radial-gradient(1200px 560px at 84% -14%, rgba(224,163,62,0.10), transparent 60%),
        radial-gradient(900px 520px at -5% 112%, rgba(111,178,134,0.06), transparent 55%),
        linear-gradient(rgba(255,255,255,0.014) 1px, transparent 1px) 0 0 / 100% 46px,
        var(--ink);
}

/* Trim Streamlit chrome for an app-like feel */
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }
.block-container { padding-top: 2.2rem; max-width: 1180px; }

/* ---------- HERO ---------- */
.lens-hero {
    position: relative;
    border: 1px solid var(--line);
    border-radius: 20px;
    padding: 30px 34px;
    background:
        radial-gradient(600px 200px at 90% 0%, rgba(224,163,62,0.18), transparent 70%),
        linear-gradient(135deg, rgba(224,163,62,0.10), rgba(26,24,22,0.7));
    margin-bottom: 18px;
    overflow: hidden;
    animation: rise 0.5s ease both;
}
.lens-hero::after {
    content: "";
    position: absolute; right: -40px; top: -40px;
    width: 220px; height: 220px; border-radius: 50%;
    background: radial-gradient(circle, rgba(224,163,62,0.22), transparent 65%);
    filter: blur(8px);
}
.lens-kicker {
    text-transform: uppercase; letter-spacing: 0.26em;
    font-size: 0.68rem; color: var(--amber); font-weight: 600;
    display: flex; align-items: center; gap: 10px;
}
.live-dot {
    width: 7px; height: 7px; border-radius: 50%; background: var(--green);
    box-shadow: 0 0 0 0 rgba(111,178,134,0.6); animation: pulse 1.8s infinite;
    display: inline-block;
}
.lens-hero h1 { margin: 8px 0 4px 0; font-size: 2.5rem; font-weight: 900; }
.lens-sub { color: var(--muted); font-size: 1rem; max-width: 640px; }

@keyframes pulse {
    0% { box-shadow: 0 0 0 0 rgba(111,178,134,0.55); }
    70% { box-shadow: 0 0 0 9px rgba(111,178,134,0); }
    100% { box-shadow: 0 0 0 0 rgba(111,178,134,0); }
}
@keyframes rise {
    from { opacity: 0; transform: translateY(10px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* ---------- SECTION HEADERS ---------- */
.sec { display: flex; align-items: flex-start; gap: 12px; margin: 6px 0 12px; }
.sec-tick { width: 4px; align-self: stretch; min-height: 26px; border-radius: 3px;
    background: linear-gradient(var(--amber), rgba(224,163,62,0.2)); margin-top: 4px; }
.sec-title { font-family: 'Fraunces', serif; font-size: 1.35rem; font-weight: 600; color: #F5F0E6; }
.sec-sub { color: var(--muted); font-size: 0.9rem; margin-top: 2px; }

/* ---------- METRIC CARDS ---------- */
[data-testid="stMetric"] {
    background: linear-gradient(180deg, var(--panel-2), var(--panel));
    border: 1px solid var(--line);
    border-top: 2px solid var(--amber);
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: 0 10px 28px rgba(0,0,0,0.28);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
    box-shadow: 0 16px 36px rgba(0,0,0,0.38);
}
[data-testid="stMetricValue"] { font-family: 'IBM Plex Mono', monospace; font-weight: 600; }
[data-testid="stMetricLabel"] {
    text-transform: uppercase; letter-spacing: 0.09em;
    font-size: 0.7rem !important; opacity: 0.72;
}

/* ---------- TABS (pill style) ---------- */
[data-baseweb="tab-list"] {
    gap: 6px; background: var(--panel); padding: 6px; border-radius: 14px;
    border: 1px solid var(--line);
}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none !important; }
button[data-baseweb="tab"] {
    font-family: 'IBM Plex Sans'; font-weight: 600; font-size: 0.92rem;
    border-radius: 10px; color: var(--muted); padding: 8px 18px;
    transition: all 0.15s ease;
}
button[data-baseweb="tab"]:hover { color: var(--text); background: rgba(255,255,255,0.03); }
button[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, var(--amber), #C98B2E);
    color: #1A1410 !important;
}
button[data-baseweb="tab"][aria-selected="true"] * { color: #1A1410 !important; }

/* ---------- CHIPS ---------- */
.chip {
    display: inline-block; padding: 4px 12px; border-radius: 999px;
    font-size: 0.8rem; font-weight: 600; letter-spacing: 0.02em;
    border: 1px solid transparent;
}
.chip-pos  { background: var(--green-soft); color: var(--green); border-color: rgba(111,178,134,0.35); }
.chip-neg  { background: var(--red-soft);   color: var(--red);   border-color: rgba(215,134,107,0.35); }
.chip-neu  { background: var(--blue-soft);  color: var(--blue);  border-color: rgba(110,155,240,0.35); }
.chip-info { background: var(--amber-soft); color: var(--amber); border-color: rgba(224,163,62,0.35); }

/* ---------- METER ---------- */
.meter-wrap { margin: 6px 0 14px; }
.meter-top { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 7px; }
.meter-label { color: var(--muted); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.08em; }
.meter-val { font-family: 'IBM Plex Mono', monospace; font-weight: 600; color: var(--text); font-size: 1.05rem; }
.meter-track { height: 12px; border-radius: 999px; background: #14120F; border: 1px solid var(--line); overflow: hidden; }
.meter-fill { height: 100%; border-radius: 999px; transition: width 0.6s cubic-bezier(.2,.8,.2,1); }
.meter-amber { background: linear-gradient(90deg, #B97C28, var(--amber)); }
.meter-green { background: linear-gradient(90deg, #4E8C66, var(--green)); }
.meter-blue  { background: linear-gradient(90deg, #4C73C4, var(--blue)); }

/* ---------- CALLOUT ---------- */
.callout {
    border-radius: 12px; padding: 14px 16px; margin: 10px 0;
    border: 1px solid var(--line); border-left: 4px solid var(--amber);
    background: var(--panel); color: var(--text); font-size: 0.92rem; line-height: 1.5;
}
.callout-info { border-left-color: var(--amber); }
.callout-warn { border-left-color: var(--red); }
.callout-good { border-left-color: var(--green); }
.callout b { color: #F5F0E6; }

/* ---------- SIDEBAR ---------- */
[data-testid="stSidebar"] { background: #161512; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] h3 { font-family: 'Fraunces', serif; }

/* ---------- MISC ---------- */
hr { border-color: var(--line); }
[data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 12px; background: var(--panel); }
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; }
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb { background: #34302A; border-radius: 8px; }
::-webkit-scrollbar-track { background: transparent; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------
# UI HELPERS
# ----------------------------------------------------------------------
def hero(kicker, title, subtitle):
    st.markdown(
        f"""
        <div class="lens-hero">
            <div class="lens-kicker"><span class="live-dot"></span> {kicker}</div>
            <h1>{title}</h1>
            <div class="lens-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title, subtitle=None):
    sub = f'<div class="sec-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f'<div class="sec"><div class="sec-tick"></div>'
        f'<div><div class="sec-title">{title}</div>{sub}</div></div>',
        unsafe_allow_html=True,
    )


def chip(text, kind="info"):
    return f'<span class="chip chip-{kind}">{text}</span>'


def chips(html):
    st.markdown(f'<div style="margin:4px 0 12px;">{html}</div>', unsafe_allow_html=True)


def meter(label, value, kind="amber", maxv=100, suffix="/100"):
    pct = max(0, min(100, value / maxv * 100))
    st.markdown(
        f'<div class="meter-wrap"><div class="meter-top">'
        f'<span class="meter-label">{label}</span>'
        f'<span class="meter-val">{value:.0f}{suffix}</span></div>'
        f'<div class="meter-track"><div class="meter-fill meter-{kind}" '
        f'style="width:{pct}%"></div></div></div>',
        unsafe_allow_html=True,
    )


def callout(text, kind="info"):
    st.markdown(f'<div class="callout callout-{kind}">{text}</div>', unsafe_allow_html=True)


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
st.sidebar.markdown("### \U0001F4C8 Market Lens")
st.sidebar.caption("An honest look at price, risk, and context.")
page = st.sidebar.radio(
    "Choose a Page",
    ["Single Stock Dashboard", "Stock Comparison", "Stock Forecast"],
)


# ======================================================================
# PAGE 1 — SINGLE STOCK DASHBOARD
# ======================================================================
if page == "Single Stock Dashboard":
    hero("Single Stock", "Stock Dashboard",
         "Price, trends, portfolio performance, and signals in one place.")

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

            section("Key Metrics")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Current Price", f"${current_price:.2f}")
            col2.metric("Change", f"{percent_change:.2f}%", delta=f"{percent_change:.2f}%")
            col3.metric("High", f"${highest_price:.2f}")
            col4.metric("Low", f"${lowest_price:.2f}")

            st.divider()
            section("Price Trend")
            st.line_chart(data["Close"])

            st.divider()
            section("Portfolio Tracker")
            col1, col2 = st.columns(2)
            with col1:
                shares = st.number_input("Number of Shares", min_value=0, value=10)
            with col2:
                buy_price = st.number_input("Buy Price per Share", min_value=0.0, value=100.0)

            portfolio_value = shares * current_price
            amount_invested = shares * buy_price
            profit_loss = portfolio_value - amount_invested
            pl_pct = (profit_loss / amount_invested * 100) if amount_invested else 0

            col1, col2, col3 = st.columns(3)
            col1.metric("Portfolio Value", f"${portfolio_value:.2f}")
            col2.metric("Amount Invested", f"${amount_invested:.2f}")
            col3.metric("Profit / Loss", f"${profit_loss:.2f}", delta=f"{pl_pct:+.1f}%")

            if profit_loss > 0:
                chips(chip("In Profit", "pos"))
            elif profit_loss < 0:
                chips(chip("At a Loss", "neg"))
            else:
                chips(chip("Breaking Even", "neu"))

            st.divider()
            section("Trend Analysis")
            if len(data) >= 20:
                data["20 Day Average"] = data["Close"].rolling(window=20).mean()
                st.line_chart(data[["Close", "20 Day Average"]])
                latest_average = data["20 Day Average"].iloc[-1]
                if pd.notna(latest_average):
                    if current_price > latest_average:
                        chips(chip("Above 20-day average — possible upward trend", "pos"))
                    else:
                        chips(chip("Below 20-day average — possible weaker trend", "neg"))
                else:
                    st.info("Not enough data yet to calculate the 20-day average.")
            else:
                st.info("Not enough data yet to calculate the 20-day average.")

            st.divider()
            section("Recent Stock Data")
            st.dataframe(data.tail(), use_container_width=True)
    else:
        st.info("Enter a stock symbol in the sidebar to begin.")


# ======================================================================
# PAGE 2 — STOCK COMPARISON
# ======================================================================
elif page == "Stock Comparison":
    hero("Side by Side", "Stock Comparison",
         "Compare performance and risk across multiple tickers.")

    st.sidebar.header("Comparison Controls")
    comparison_tickers = st.sidebar.text_input("Enter stock symbols separated by commas")
    comparison_period = st.sidebar.selectbox(
        "Comparison Time Period", ["1mo", "3mo", "6mo", "1y", "5y"]
    )

    if not comparison_tickers:
        st.info("Enter stock symbols like AAPL, MSFT, TSLA to begin comparison.")
    else:
        tickers = [t.strip().upper() for t in comparison_tickers.split(",")]
        section("Selected Stocks")
        chips(" ".join(chip(t, "info") for t in tickers))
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

        section("Normalized Performance", "All stocks rebased to 100 at the start, so you compare growth, not price.")
        normalized_data = comparison_data / comparison_data.iloc[0] * 100
        st.line_chart(normalized_data)
        st.divider()

        section("Recent Prices")
        st.dataframe(comparison_data.tail(), use_container_width=True)
        st.divider()

        section("Performance Summary")
        performance_df = pd.DataFrame(performance_data)
        st.dataframe(performance_df, use_container_width=True)

        if not performance_df.empty:
            best_stock = performance_df.loc[performance_df["Percent Change"].idxmax()]
            worst_stock = performance_df.loc[performance_df["Percent Change"].idxmin()]
            most_volatile = performance_df.loc[performance_df["Volatility (%)"].idxmax()]
            most_stable = performance_df.loc[performance_df["Volatility (%)"].idxmin()]

            chips(
                chip(f"Best: {best_stock['Ticker']} ({best_stock['Percent Change']}%)", "pos")
                + " " + chip(f"Worst: {worst_stock['Ticker']} ({worst_stock['Percent Change']}%)", "neg")
                + " " + chip(f"Most Volatile: {most_volatile['Ticker']} ({most_volatile['Volatility (%)']}%)", "info")
                + " " + chip(f"Most Stable: {most_stable['Ticker']} ({most_stable['Volatility (%)']}%)", "neu")
            )


# ======================================================================
# PAGE 3 — STOCK FORECAST
# ======================================================================
elif page == "Stock Forecast":
    hero("Honest Forecasting", "Stock Forecast",
         "An expected range built on volatility — risk you can see, not a fake prediction.")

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

                # Real-date axis (if available)
                has_dates = "Date" in forecast_df.columns
                if has_dates:
                    last_date = pd.to_datetime(forecast_df["Date"].iloc[-1])
                    future_dates = pd.bdate_range(
                        last_date + pd.Timedelta(days=1), periods=forecast_days
                    )
                    forecast_results["Date"] = list(future_dates)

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

                section("Historical Closing Price")
                st.line_chart(forecast_data["Close"])

                section("Latest Technical Indicators")
                indicator_cols = [c for c in ["Close", "Volume", "MA20", "MA50", "RSI"]
                                  if c in forecast_df.columns]
                st.dataframe(forecast_df[indicator_cols].tail(), use_container_width=True)

            # ---- MACRO & NEWS ----
            with tab_context:
                section("Macro Backdrop")
                m1, m2, m3 = st.columns(3)
                m1.metric("Fed Funds Rate", f"{fed_funds_rate:.2f}%" if fed_ok else "N/A")
                m2.metric("Inflation (YoY)", f"{inflation_rate:.2f}%" if inf_ok else "N/A")
                m3.metric("Unemployment", f"{unemployment_rate:.2f}%" if unemp_ok else "N/A")
                if not fed_ok:
                    st.caption("FRED data unavailable — check your FRED_API_KEY.")

                if macro_score > 0:
                    chips(chip("Supportive macro backdrop", "pos"))
                elif macro_score < 0:
                    chips(chip("Headwind macro backdrop", "neg"))
                else:
                    chips(chip("Neutral macro backdrop", "neu"))

                st.divider()
                section("Market Health Score", "A context blend of macro and news tone — background color, not a buy/sell signal.")
                mh_kind = "green" if market_health_score >= 60 else ("amber" if market_health_score >= 40 else "blue")
                meter("Market Health", market_health_score, kind=mh_kind)

                if forecast_model_type == "Enhanced Forecast":
                    st.divider()
                    section("News Sentiment")
                    if news_error:
                        st.error(f"News loading error: {news_error}")
                    s1, s2, s3 = st.columns(3)
                    s1.metric("Positive", positive_count)
                    s2.metric("Negative", negative_count)
                    s3.metric("Net Score", sentiment_score)

                    if analyzed_news:
                        for item in analyzed_news:
                            kind = {"Positive": "pos", "Negative": "neg"}.get(item["sentiment"], "neu")
                            with st.container(border=True):
                                st.markdown(f"**{item['title']}**")
                                chips(chip(item["sentiment"], kind))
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
                section("Expected Range")
                callout(
                    f"Based on recent volatility, over the next <b>{forecast_days} days</b> this "
                    f"stock is likely to stay within roughly <b>&plusmn;{range_pct * 100:.1f}%</b> "
                    "of its current price. This shows expected <b>movement</b>, not direction."
                )
                callout(
                    "This tool does not predict direction (up vs down). Testing showed direction "
                    "on this data is near random, consistent with efficient-market behavior. It "
                    "instead shows a realistic range of expected movement.", "info"
                )

                section("What This Means For Your Money")
                investment_amount = st.number_input(
                    "How much are you thinking of investing?",
                    min_value=0.0, value=1000.0, step=100.0,
                )
                low_value = investment_amount * (1 - range_pct)
                high_value = investment_amount * (1 + range_pct)
                swing = investment_amount * range_pct
                d1, d2, d3 = st.columns(3)
                d1.metric("Low End", f"${low_value:,.2f}", delta=f"-${swing:,.2f}")
                d2.metric("Starting", f"${investment_amount:,.2f}")
                d3.metric("High End", f"${high_value:,.2f}", delta=f"+${swing:,.2f}")
                callout(
                    f"A <b>&#36;{investment_amount:,.2f}</b> position could realistically be worth "
                    f"anywhere from <b>&#36;{low_value:,.2f}</b> to <b>&#36;{high_value:,.2f}</b> over "
                    f"the next {forecast_days} days — a typical swing of about "
                    f"<b>&#36;{swing:,.2f}</b>. Likely movement based on past volatility, not a "
                    "prediction of gains or losses."
                )

                st.divider()
                section("Already Own It? See Your Position",
                        "Enter what you paid. This personalizes the picture — it does NOT change the forecast.")
                pcol1, pcol2 = st.columns(2)
                with pcol1:
                    buy_price = st.number_input(
                        "Your buy price per share ($)", min_value=0.0, value=0.0, step=1.0
                    )
                with pcol2:
                    shares_owned = st.number_input(
                        "Shares owned", min_value=0, value=0, step=1
                    )

                if buy_price > 0:
                    gain_now = current_price - buy_price
                    gain_now_pct = (gain_now / buy_price) * 100
                    range_low = current_price * (1 - range_pct)
                    range_high = current_price * (1 + range_pct)
                    pl_low = range_low - buy_price
                    pl_high = range_high - buy_price

                    p1, p2 = st.columns(2)
                    p1.metric("Your Buy Price", f"${buy_price:,.2f}")
                    p2.metric("Now", f"${current_price:,.2f}", delta=f"{gain_now_pct:+.1f}%")

                    if gain_now >= 0:
                        chips(chip(f"Up ${gain_now:,.2f}/share (+{gain_now_pct:.1f}%)", "pos"))
                    else:
                        chips(chip(f"Down ${abs(gain_now):,.2f}/share ({gain_now_pct:.1f}%)", "neg"))

                    body = (
                        f"From today's <b>&#36;{current_price:,.2f}</b>, the expected range over the "
                        f"next {forecast_days} days is <b>&#36;{range_low:,.2f} &ndash; "
                        f"&#36;{range_high:,.2f}</b> per share. Relative to your "
                        f"<b>&#36;{buy_price:,.2f}</b> cost, that's a position of roughly "
                        f"<b>&#36;{pl_low:,.2f}</b> to <b>&#36;{pl_high:,.2f}</b> per share."
                    )
                    if shares_owned > 0:
                        body += (
                            f"<br><br>On <b>{shares_owned}</b> shares: your total gain/loss versus "
                            f"what you paid could land between <b>&#36;{pl_low * shares_owned:,.2f}</b> "
                            f"and <b>&#36;{pl_high * shares_owned:,.2f}</b>."
                        )
                    callout(body)
                    callout(
                        "A range of likely movement, not a prediction of profit. The stock's future "
                        "depends on today's price and volatility, not on when you bought.", "info"
                    )

                st.divider()
                section("Forecast Graph")
                x_hist = "Date" if has_dates else "Day"
                x_fore = "Date" if has_dates else "Day"
                hist_view = forecast_df.tail(max(60, forecast_days * 2))

                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=hist_view[x_hist], y=hist_view["Close"], mode="lines",
                    name="Historical", line=dict(color="#6E9BF0", width=2.2),
                ))
                fig.add_trace(go.Scatter(
                    x=forecast_results[x_fore], y=forecast_results["Center"], mode="lines",
                    name="Current price (no directional call)",
                    line=dict(color="#E0A33E", dash="dash", width=2),
                ))
                fig.add_trace(go.Scatter(
                    x=forecast_results[x_fore], y=forecast_results["Upper Bound"], mode="lines",
                    line=dict(width=0), showlegend=False, hoverinfo="skip",
                ))
                fig.add_trace(go.Scatter(
                    x=forecast_results[x_fore], y=forecast_results["Lower Bound"], mode="lines",
                    fill="tonexty", fillcolor="rgba(224,163,62,0.20)", line=dict(width=0),
                    name="Expected Range", hoverinfo="skip",
                ))
                fig.add_annotation(
                    x=hist_view[x_hist].iloc[-1], y=current_price,
                    text="Now", showarrow=True, arrowhead=2, arrowsize=1,
                    arrowcolor="#9C958A", ax=-28, ay=-30,
                    font=dict(color="#ECE7DE", size=12),
                )
                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    xaxis_title="", yaxis_title="Price ($)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                    margin=dict(t=30, b=20, l=10, r=10),
                    font=dict(family="IBM Plex Sans", color="#ECE7DE"),
                    hovermode="x unified",
                )
                fig.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.05)")
                fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.05)")
                st.plotly_chart(fig, use_container_width=True)

                with st.expander("See the forecast range as a table"):
                    show_cols = (["Date"] if has_dates else ["Day"]) + ["Center", "Upper Bound", "Lower Bound"]
                    st.dataframe(forecast_results[show_cols], use_container_width=True)

            # ---- TRUST CHECK ----
            with tab_trust:
                section("Backtest: Is the Forecast Range Trustworthy?",
                        "At hundreds of past dates we drew this same range and checked what the price actually did next.")
                if coverage is not None:
                    b1, b2 = st.columns(2)
                    b1.metric("Coverage", f"{coverage:.1f}%", help="How often the real price landed inside the range")
                    b2.metric("Windows Tested", f"{total_count}")
                    cov_kind = "green" if coverage >= 60 else ("amber" if coverage >= 50 else "blue")
                    meter("Coverage vs 68% target", coverage, kind=cov_kind, suffix="%")
                    if coverage >= 60:
                        callout("<b>Well-calibrated.</b> The range captures about as much as expected — an honest picture of risk.", "good")
                    elif coverage >= 50:
                        callout("<b>Reasonably calibrated</b> but a touch narrow — real prices escape a bit more than a normal curve predicts (fat tails).", "info")
                    else:
                        callout("<b>Too narrow for this stock</b> — prices escape more often than expected. Treat with extra caution.", "warn")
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
                            callout(
                                "The simple baseline matched or beat the model — so we ship the "
                                "baseline. A one-line rule beating a complex model is a real, "
                                "well-known result in finance, not a failure.", "warn"
                            )
                        else:
                            callout("The model edged out the baseline on this ticker.", "good")
                        st.caption("Feature importance (what the model leaned on most):")
                        st.dataframe(importance_df, use_container_width=True)
                    else:
                        st.info("Not enough data to run the model experiment — try a 1y or 5y period.")

                st.divider()
                st.caption(
                    "Limitation: backtests here cover recent years, a mostly calm, rising market. "
                    "Rare crash periods (2008, March 2020) would show more escapes from the range."
                )