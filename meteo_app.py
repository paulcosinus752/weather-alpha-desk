import requests
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from datetime import date, timedelta

# ==========================
# 1) ANALYSIS / API HELPERS
# ==========================

def get_coordinates(city_name: str):
    url = "https://geocoding-api.open-meteo.com/v1/search"
    params = {
        "name": city_name,
        "count": 1,
        "language": "en",
        "format": "json"
    }
    resp = requests.get(url, params=params)
    resp.raise_for_status()
    data = resp.json()
    if "results" not in data or len(data["results"]) == 0:
        raise ValueError(f"City '{city_name}' not found in API.")
    res = data["results"][0]
    lat = res["latitude"]
    lon = res["longitude"]
    full_name = f"{res['name']} ({res.get('country', '')})"
    return lat, lon, full_name


def fetch_hourly_weather(lat, lon, start_date, end_date):
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join([
            "temperature_2m",
            "apparent_temperature",
            "relative_humidity_2m",
            "precipitation",
            "cloudcover",
            "windspeed_10m",
        ]),
        "timezone": "auto"
    }
    resp = requests.get(url, params=params)
    resp.raise_for_status()
    data = resp.json()
    if "hourly" not in data or "time" not in data["hourly"]:
        raise ValueError("Unexpected API response: no 'hourly' block.")
    hourly = data["hourly"]
    times = pd.to_datetime(hourly["time"])
    df = pd.DataFrame({"datetime": times})
    df["temperature"] = hourly.get("temperature_2m")
    df["apparent_temperature"] = hourly.get("apparent_temperature")
    df["humidity"] = hourly.get("relative_humidity_2m")
    df["precipitation"] = hourly.get("precipitation")
    df["cloudcover"] = hourly.get("cloudcover")
    df["windspeed"] = hourly.get("windspeed_10m")
    df = df.sort_values("datetime").set_index("datetime")
    return df


def fetch_forecast(lat, lon, forecast_days=7):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join([
            "temperature_2m",
            "apparent_temperature",
            "relative_humidity_2m",
            "precipitation",
            "cloudcover",
            "windspeed_10m",
        ]),
        "current_weather": "true",
        "forecast_days": forecast_days,
        "timezone": "auto"
    }
    resp = requests.get(url, params=params)
    resp.raise_for_status()
    data = resp.json()
    current = data.get("current_weather", {})
    hourly = data.get("hourly", {})
    if "time" in hourly:
        times = pd.to_datetime(hourly["time"])
        df = pd.DataFrame({"datetime": times})
        df["temperature"] = hourly.get("temperature_2m")
        df["apparent_temperature"] = hourly.get("apparent_temperature")
        df["humidity"] = hourly.get("relative_humidity_2m")
        df["precipitation"] = hourly.get("precipitation")
        df["cloudcover"] = hourly.get("cloudcover")
        df["windspeed"] = hourly.get("windspeed_10m")
        df = df.sort_values("datetime").set_index("datetime")
    else:
        df = pd.DataFrame(columns=["datetime"])
    return current, df


def make_ohlc(series: pd.Series, timeframe: str):
    ohlc = series.resample(timeframe).agg(
        open="first",
        high="max",
        low="min",
        close="last"
    ).dropna()
    ohlc = ohlc.reset_index().rename(columns={series.name: "close"})
    return ohlc


def compute_rsi(series: pd.Series, period: int = 14):
    delta = series.diff()
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)
    roll_up = pd.Series(gain, index=series.index).rolling(period).mean()
    roll_down = pd.Series(loss, index=series.index).rolling(period).mean()
    rs = roll_up / (roll_down + 1e-9)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def compute_macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    hist = macd - signal_line
    return macd, signal_line, hist


def compute_stochastic(series: pd.Series, k_period: int = 14, d_period: int = 3):
    low_min = series.rolling(k_period).min()
    high_max = series.rolling(k_period).max()
    k = (series - low_min) * 100 / (high_max - low_min + 1e-9)
    d = k.rolling(d_period).mean()
    return k, d


# ==========================
# 2) STREAMLIT CONFIG & PREMIUM STYLE
# ==========================

st.set_page_config(
    page_title="Weather Alpha Desk",
    layout="wide",
)

# Custom CSS for a clean, premium, hacker/business style
st.markdown(
    """
    <style>
    /* Global background */
    body {
        background-color: #020617;
    }
    .block-container {
        padding-top: 3rem;   /* more space so the title is not cut */
        padding-bottom: 1.8rem;
        max-width: 1400px;
    }

    /* Titles */
    .big-title {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(90deg,#0ea5e9,#22c55e,#eab308);
        -webkit-background-clip: text;
        color: transparent;
        font-family: "Segoe UI", system-ui, sans-serif;
        margin-bottom: 0.3rem;
    }
    .subtitle {
        font-size: 0.95rem;
        color: #94a3b8;
        font-family: "JetBrains Mono", monospace;
        margin-bottom: 1.2rem;
    }

    /* Metric cards */
    .metric-card {
        background: radial-gradient(circle at top left,#020617,#020617);
        border-radius: 18px;
        padding: 0.75rem 1rem;
        border: 1px solid #1f2937;
        box-shadow: 0 18px 45px rgba(15,23,42,0.9);
    }
    .metric-label {
        font-size: 0.7rem;
        text-transform: uppercase;
        color: #6b7280;
        letter-spacing: 0.15em;
        margin-bottom: 0.2rem;
    }
    .metric-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #e5e7eb;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: radial-gradient(circle at top,#020617,#020617);
        border-right: 1px solid #111827;
    }
    section[data-testid="stSidebar"] * {
        font-family: "Segoe UI", system-ui, sans-serif;
    }

    /* Tabs */
    button[role="tab"] {
        border-radius: 999px !important;
        padding: 0.35rem 0.9rem !important;
        margin-right: 0.4rem;
        font-size: 0.85rem;
        font-weight: 500;
    }
    button[role="tab"][aria-selected="true"] {
        background: linear-gradient(90deg,#0ea5e9,#22c55e);
        color: #0b1120 !important;
    }

    /* General text */
    .stMarkdown, .stText {
        color: #e5e7eb;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="big-title">🌡️🧠 Weather Alpha Desk</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Treat temperature like a financial asset — candlesticks, '
    'technical indicators, forecasts, and a global weather view.</div>',
    unsafe_allow_html=True,
)
st.write("")

# ==========================
# 3) SIDEBAR: GLOBAL CONTROLS
# ==========================

st.sidebar.title("⚙️ Control Panel")

st.sidebar.markdown("#### Location & history")
default_city = "Paris"
city_name = st.sidebar.text_input("Main city", value=default_city)

today = date.today()
default_start = date(2000, 1, 1)
default_end = today - timedelta(days=3)

date_range = st.sidebar.date_input(
    "Historical period",
    value=(default_start, default_end),
    min_value=date(1950, 1, 1),
    max_value=today
)

if isinstance(date_range, tuple):
    start_date_obj, end_date_obj = date_range
else:
    start_date_obj = date_range
    end_date_obj = date_range

start_date_str = start_date_obj.isoformat()
end_date_str = end_date_obj.isoformat()

st.sidebar.markdown("#### Forecast settings")
forecast_days = st.sidebar.slider("Local forecast horizon (days)", 1, 14, 7)

st.sidebar.markdown("---")
st.sidebar.caption("Built for **Grand Oral** • Quant / hacker vibes 🧬")


# ==========================
# 4) LOAD HISTORICAL DATA
# ==========================

@st.cache_data(show_spinner=True)
def load_history(city_name, start_date_str, end_date_str):
    lat, lon, full_name = get_coordinates(city_name)
    df_hourly = fetch_hourly_weather(lat, lon, start_date_str, end_date_str)
    return df_hourly, full_name, lat, lon

try:
    df_hourly, full_name, lat, lon = load_history(city_name, start_date_str, end_date_str)
    st.success(
        f"Historical data loaded for **{full_name}** — "
        f"{len(df_hourly):,} hourly points between {start_date_str} and {end_date_str}."
    )
except Exception as e:
    st.error(f"Error while loading data: {e}")
    st.stop()

temp_hourly = df_hourly["temperature"].astype(float)
daily_temp = temp_hourly.resample("D").mean().dropna()
daily_temp.name = "temp_daily"

# Top metrics row
col_m1, col_m2, col_m3, col_m4 = st.columns(4)
with col_m1:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Avg temperature</div>'
        f'<div class="metric-value">{daily_temp.mean():.1f} °C</div></div>',
        unsafe_allow_html=True,
    )
with col_m2:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Min temperature</div>'
        f'<div class="metric-value">{daily_temp.min():.1f} °C</div></div>',
        unsafe_allow_html=True,
    )
with col_m3:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Max temperature</div>'
        f'<div class="metric-value">{daily_temp.max():.1f} °C</div></div>',
        unsafe_allow_html=True,
    )
with col_m4:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Period analysed</div>'
        f'<div class="metric-value">{start_date_str} → {end_date_str}</div></div>',
        unsafe_allow_html=True,
    )

st.write("")

# ==========================
# 5) MAIN TABS
# ==========================

(
    tab1,
    tab2,
    tab3,
    tab4,
    tab5,
    tab6,
    tab7,
    tab8,
    tab9,
) = st.tabs([
    "📊 Trading view (candles)",
    "📉 Trends & moving averages",
    "📈 Volatility & Bollinger",
    "📐 RSI & oscillators",
    "🧮 Advanced indicators (MACD, Stoch, Corr)",
    "🌍 Other weather variables",
    "🔮 Simple trend & projection",
    "⏱️ Live & local forecast",
    "🗺️ World temperature map",
])

# ---------------------------------
# TAB 1 : TRADING VIEW
# ---------------------------------
with tab1:
    st.subheader("Trading view: temperature as OHLC candlesticks")

    col_t1a, col_t1b, col_t1c = st.columns(3)
    with col_t1a:
        timeframe_label = st.selectbox(
            "Candlestick timeframe",
            ["Hour", "Day", "Week", "Month"],
            index=2,
            key="tf_trading",
        )
    tf_map = {"Hour": "h", "Day": "D", "Week": "W", "Month": "ME"}
    timeframe = tf_map[timeframe_label]

    with col_t1b:
        ma_short = st.number_input("Short MA (in candles)", 2, 200, 7)
    with col_t1c:
        ma_long = st.number_input("Long MA (in candles)", 3, 365, 30)

    ohlc = make_ohlc(temp_hourly, timeframe)

    if ohlc.empty:
        st.warning("Not enough data to build candlesticks with these parameters.")
    else:
        fig = go.Figure()

        fig.add_trace(
            go.Candlestick(
                x=ohlc["datetime"],
                open=ohlc["open"],
                high=ohlc["high"],
                low=ohlc["low"],
                close=ohlc["close"],
                name="Temperature",
                increasing_line_color="#22c55e",
                decreasing_line_color="#ef4444",
                increasing_fillcolor="#22c55e",
                decreasing_fillcolor="#ef4444",
            )
        )

        ohlc["ma_short"] = ohlc["close"].rolling(int(ma_short)).mean()
        ohlc["ma_long"] = ohlc["close"].rolling(int(ma_long)).mean()

        fig.add_trace(
            go.Scatter(
                x=ohlc["datetime"],
                y=ohlc["ma_short"],
                mode="lines",
                name=f"MA {ma_short}",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=ohlc["datetime"],
                y=ohlc["ma_long"],
                mode="lines",
                name=f"MA {ma_long}",
            )
        )

        fig.update_xaxes(
            rangeslider_visible=True,
            rangeselector=dict(
                buttons=list(
                    [
                        dict(count=1, label="1y", step="year", stepmode="backward"),
                        dict(count=5, label="5y", step="year", stepmode="backward"),
                        dict(step="all", label="All"),
                    ]
                )
            ),
        )

        fig.update_layout(
            template="plotly_dark",
            title=f"Temperature at {full_name} — Candles ({timeframe_label})",
            xaxis_title="Date",
            yaxis_title="Temperature (°C)",
            hovermode="x unified",
            showlegend=True,
            margin=dict(l=60, r=30, t=60, b=40),
        )

        st.plotly_chart(fig, use_container_width=True)

        with st.expander("Show OHLC data"):
            st.dataframe(ohlc)

# ---------------------------------
# TAB 2 : TRENDS & MAs
# ---------------------------------
with tab2:
    st.subheader("Temperature trends & moving averages")

    col_t2a, col_t2b = st.columns(2)
    with col_t2a:
        tf_trend_label = st.selectbox(
            "Trend timeframe",
            ["Day", "Week", "Month"],
            index=0,
            key="tf_trend",
        )
    map_trend = {"Day": "D", "Week": "W", "Month": "ME"}
    tf_trend = map_trend[tf_trend_label]

    with col_t2b:
        ma1 = st.number_input("MA 1 (in units of timeframe)", 2, 365, 7, key="t2_ma1")
        ma2 = st.number_input("MA 2 (in units of timeframe)", 3, 365, 30, key="t2_ma2")

    series_trend = temp_hourly.resample(tf_trend).mean().dropna()
    trend_df = pd.DataFrame({"temp": series_trend})
    trend_df["ma1"] = trend_df["temp"].rolling(int(ma1)).mean()
    trend_df["ma2"] = trend_df["temp"].rolling(int(ma2)).mean()

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=trend_df.index, y=trend_df["temp"], mode="lines", name="Temp"))
    fig2.add_trace(go.Scatter(x=trend_df.index, y=trend_df["ma1"], mode="lines", name=f"MA {ma1}"))
    fig2.add_trace(go.Scatter(x=trend_df.index, y=trend_df["ma2"], mode="lines", name=f"MA {ma2}"))

    fig2.update_layout(
        template="plotly_dark",
        title=f"Temperature trend ({tf_trend_label}) at {full_name}",
        xaxis_title="Date",
        yaxis_title="Temperature (°C)",
        hovermode="x unified",
        margin=dict(l=60, r=30, t=60, b=40),
    )
    st.plotly_chart(fig2, use_container_width=True)

    with st.expander("Show trend data"):
        st.dataframe(trend_df)

# ---------------------------------
# TAB 3 : VOLATILITY & BOLLINGER
# ---------------------------------
with tab3:
    st.subheader("Volatility & Bollinger bands")

    col_t3a, col_t3b = st.columns(2)
    with col_t3a:
        bb_tf_label = st.selectbox(
            "Bollinger timeframe",
            ["Day", "Week"],
            index=0,
            key="tf_bb",
        )
    bb_tf = {"Day": "D", "Week": "W"}[bb_tf_label]

    with col_t3b:
        bb_window = st.number_input("Bollinger period", 5, 200, 20, key="bb_win")

    series_bb = temp_hourly.resample(bb_tf).mean().dropna()
    vol_df = pd.DataFrame({"temp": series_bb})
    vol_df["mean"] = vol_df["temp"].rolling(int(bb_window)).mean()
    vol_df["std"] = vol_df["temp"].rolling(int(bb_window)).std()
    vol_df["upper"] = vol_df["mean"] + 2 * vol_df["std"]
    vol_df["lower"] = vol_df["mean"] - 2 * vol_df["std"]

    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=vol_df.index, y=vol_df["temp"], mode="lines", name="Temp"))
    fig3.add_trace(
        go.Scatter(
            x=vol_df.index,
            y=vol_df["upper"],
            mode="lines",
            name="Upper band",
            line=dict(width=1),
        )
    )
    fig3.add_trace(
        go.Scatter(
            x=vol_df.index,
            y=vol_df["lower"],
            mode="lines",
            name="Lower band",
            line=dict(width=1),
            fill="tonexty",
            fillcolor="rgba(56,189,248,0.12)",
        )
    )

    fig3.update_layout(
        template="plotly_dark",
        title=f"Bollinger bands ({bb_window} periods) — {bb_tf_label}",
        xaxis_title="Date",
        yaxis_title="Temperature (°C)",
        hovermode="x unified",
        margin=dict(l=60, r=30, t=60, b=40),
    )
    st.plotly_chart(fig3, use_container_width=True)

    st.markdown("### Rolling volatility (standard deviation)")
    vol_df["vol"] = vol_df["temp"].rolling(int(bb_window)).std()

    fig3b = go.Figure()
    fig3b.add_trace(
        go.Scatter(x=vol_df.index, y=vol_df["vol"], mode="lines", name="Volatility (σ)")
    )
    fig3b.update_layout(
        template="plotly_dark",
        title=f"Temperature volatility ({bb_window} periods, {bb_tf_label})",
        xaxis_title="Date",
        yaxis_title="σ (°C)",
        hovermode="x unified",
        margin=dict(l=60, r=30, t=60, b=40),
    )
    st.plotly_chart(fig3b, use_container_width=True)

    with st.expander("Show Bollinger / volatility data"):
        st.dataframe(vol_df)

# ---------------------------------
# TAB 4 : RSI & OSCILLATORS
# ---------------------------------
with tab4:
    st.subheader("Temperature RSI (Relative Strength Index)")

    col_t4a, col_t4b = st.columns(2)
    with col_t4a:
        rsi_tf_label = st.selectbox(
            "RSI timeframe",
            ["Day", "Week"],
            index=0,
            key="tf_rsi",
        )
    rsi_tf = {"Day": "D", "Week": "W"}[rsi_tf_label]

    with col_t4b:
        rsi_period = st.number_input("RSI period", 5, 60, 14, key="rsi_period")

    series_rsi = temp_hourly.resample(rsi_tf).mean().dropna()
    rsi_series = compute_rsi(series_rsi, int(rsi_period))

    fig4 = go.Figure()
    fig4.add_trace(
        go.Scatter(x=rsi_series.index, y=rsi_series, mode="lines", name=f"RSI {rsi_period}")
    )
    fig4.add_hrect(y0=30, y1=70, fillcolor="rgba(100,116,139,0.18)", line_width=0)

    fig4.update_layout(
        template="plotly_dark",
        title=f"Temperature RSI ({rsi_period} periods, {rsi_tf_label})",
        xaxis_title="Date",
        yaxis_title="RSI",
        hovermode="x unified",
        margin=dict(l=60, r=30, t=60, b=40),
        yaxis=dict(range=[0, 100]),
    )
    st.plotly_chart(fig4, use_container_width=True)

    with st.expander("Show RSI values"):
        st.dataframe(pd.DataFrame({"RSI": rsi_series}))

# ---------------------------------
# TAB 5 : ADVANCED INDICATORS
# ---------------------------------
with tab5:
    st.subheader("Advanced indicators: MACD, Stochastic, Correlations")

    col_a1, col_a2 = st.columns(2)
    with col_a1:
        adv_tf_label = st.selectbox(
            "Timeframe for indicators",
            ["Day", "Week"],
            index=0,
            key="tf_adv",
        )
    adv_tf = {"Day": "D", "Week": "W"}[adv_tf_label]

    with col_a2:
        fast_macd = st.number_input("MACD fast", 2, 50, 12)
        slow_macd = st.number_input("MACD slow", 5, 100, 26)
        signal_macd = st.number_input("MACD signal", 2, 30, 9)

    series_adv = temp_hourly.resample(adv_tf).mean().dropna()

    macd, signal_line, hist = compute_macd(
        series_adv, int(fast_macd), int(slow_macd), int(signal_macd)
    )
    k_stoch, d_stoch = compute_stochastic(series_adv, k_period=14, d_period=3)

    st.markdown("### MACD on temperature")
    fig_macd = go.Figure()
    fig_macd.add_trace(go.Scatter(x=series_adv.index, y=macd, mode="lines", name="MACD"))
    fig_macd.add_trace(
        go.Scatter(x=series_adv.index, y=signal_line, mode="lines", name="Signal")
    )
    fig_macd.add_trace(
        go.Bar(
            x=series_adv.index,
            y=hist,
            name="Histogram",
            marker_color=np.where(hist >= 0, "#22c55e", "#ef4444"),
            opacity=0.6,
        )
    )
    fig_macd.update_layout(
        template="plotly_dark",
        title=f"MACD of temperature ({adv_tf_label})",
        xaxis_title="Date",
        yaxis_title="MACD",
        hovermode="x unified",
        margin=dict(l=60, r=30, t=60, b=40),
    )
    st.plotly_chart(fig_macd, use_container_width=True)

    st.markdown("### Stochastic oscillator on temperature")
    fig_stoch = go.Figure()
    fig_stoch.add_trace(go.Scatter(x=k_stoch.index, y=k_stoch, mode="lines", name="%K"))
    fig_stoch.add_trace(go.Scatter(x=d_stoch.index, y=d_stoch, mode="lines", name="%D"))
    fig_stoch.add_hrect(y0=20, y1=80, fillcolor="rgba(148,163,184,0.18)", line_width=0)
    fig_stoch.update_layout(
        template="plotly_dark",
        title=f"Stochastic oscillator ({adv_tf_label})",
        xaxis_title="Date",
        yaxis_title="Stoch (%)",
        hovermode="x unified",
        margin=dict(l=60, r=30, t=60, b=40),
        yaxis=dict(range=[0, 100]),
    )
    st.plotly_chart(fig_stoch, use_container_width=True)

    st.markdown("### Correlation matrix (daily aggregated variables)")
    daily_df = pd.DataFrame({
        "temp": df_hourly["temperature"].astype(float).resample("D").mean(),
        "apparent": df_hourly["apparent_temperature"].astype(float).resample("D").mean(),
        "humidity": df_hourly["humidity"].astype(float).resample("D").mean(),
        "wind": df_hourly["windspeed"].astype(float).resample("D").mean(),
        "precip": df_hourly["precipitation"].astype(float).resample("D").sum(),
        "clouds": df_hourly["cloudcover"].astype(float).resample("D").mean(),
    }).dropna()
    corr = daily_df.corr()

    fig_corr = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="Viridis",
        aspect="auto",
        title="Correlation between weather variables (daily base)",
    )
    fig_corr.update_layout(
        template="plotly_dark",
        margin=dict(l=60, r=60, t=60, b=40),
    )
    st.plotly_chart(fig_corr, use_container_width=True)

# ---------------------------------
# TAB 6 : OTHER VARIABLES
# ---------------------------------
with tab6:
    st.subheader("Other weather variables (averages / sums)")

    col_t5a, col_t5b = st.columns(2)
    with col_t5a:
        other_tf_label = st.selectbox(
            "Aggregation timeframe",
            ["Day", "Week", "Month"],
            index=0,
            key="tf_other",
        )
    other_tf = {"Day": "D", "Week": "W", "Month": "ME"}[other_tf_label]

    show_humidity = st.checkbox("Show relative humidity", True)
    show_wind = st.checkbox("Show wind speed", True)
    show_precip = st.checkbox("Show precipitation", True)
    show_cloud = st.checkbox("Show cloud cover", False)

    base = temp_hourly.resample(other_tf).mean().dropna()
    other_df = pd.DataFrame({"temp": base})

    if show_humidity:
        other_df["humidity"] = df_hourly["humidity"].astype(float).resample(other_tf).mean()
    if show_wind:
        other_df["windspeed"] = df_hourly["windspeed"].astype(float).resample(other_tf).mean()
    if show_precip:
        other_df["precipitation"] = df_hourly["precipitation"].astype(float).resample(other_tf).sum()
    if show_cloud:
        other_df["cloudcover"] = df_hourly["cloudcover"].astype(float).resample(other_tf).mean()

    fig5 = go.Figure()
    fig5.add_trace(
        go.Scatter(x=other_df.index, y=other_df["temp"], mode="lines", name="Temperature (°C)")
    )

    y2_used = False
    y3_used = False

    if "humidity" in other_df:
        fig5.add_trace(
            go.Scatter(
                x=other_df.index,
                y=other_df["humidity"],
                mode="lines",
                name="Humidity (%)",
                yaxis="y2",
            )
        )
        y2_used = True

    if "windspeed" in other_df:
        fig5.add_trace(
            go.Scatter(
                x=other_df.index,
                y=other_df["windspeed"],
                mode="lines",
                name="Wind",
                yaxis="y3",
            )
        )
        y3_used = True

    fig5_layout = dict(
        template="plotly_dark",
        title=f"Other weather variables ({other_tf_label}) at {full_name}",
        xaxis_title="Date",
        yaxis=dict(title="Temperature (°C)", side="left"),
        hovermode="x unified",
        margin=dict(l=60, r=30, t=60, b=40),
    )

    if y2_used:
        fig5_layout["yaxis2"] = dict(
            title="Humidity (%)",
            overlaying="y",
            side="right",
            position=1.0,
        )
    if y3_used:
        fig5_layout["yaxis3"] = dict(
            title="Wind",
            overlaying="y",
            side="right",
            position=0.95,
        )

    fig5.update_layout(**fig5_layout)
    st.plotly_chart(fig5, use_container_width=True)

    st.markdown("#### Aggregated data table")
    st.dataframe(other_df)

# ---------------------------------
# TAB 7 : SIMPLE TREND & PROJECTION
# ---------------------------------
with tab7:
    st.subheader("Linear trend & naive projection")

    reg_tf_label = st.selectbox(
        "Regression timeframe",
        ["Day", "Week", "Month"],
        index=0,
        key="tf_reg",
    )
    reg_tf = {"Day": "D", "Week": "W", "Month": "ME"}[reg_tf_label]

    series_reg = temp_hourly.resample(reg_tf).mean().dropna()
    reg_df = series_reg.to_frame(name="temp").reset_index()
    reg_df["day_index"] = (
        reg_df[reg_df.columns[0]] - reg_df[reg_df.columns[0]].min()
    ).dt.days

    if len(reg_df) > 10:
        x = reg_df["day_index"].values
        y = reg_df["temp"].values

        a, b = np.polyfit(x, y, 1)
        reg_df["trend"] = a * x + b

        last_day_index = reg_df["day_index"].max()
        future_days = np.arange(last_day_index + 1, last_day_index + 366)
        future_dates = reg_df[reg_df.columns[0]].min() + pd.to_timedelta(
            future_days, unit="D"
        )
        future_temp = a * future_days + b

        fig6 = go.Figure()
        fig6.add_trace(
            go.Scatter(
                x=reg_df[reg_df.columns[0]],
                y=reg_df["temp"],
                mode="lines",
                name="Temp",
            )
        )
        fig6.add_trace(
            go.Scatter(
                x=reg_df[reg_df.columns[0]],
                y=reg_df["trend"],
                mode="lines",
                name="Trend",
            )
        )
        fig6.add_trace(
            go.Scatter(
                x=future_dates,
                y=future_temp,
                mode="lines",
                name="Projection (1 year)",
                line=dict(dash="dash"),
            )
        )

        fig6.update_layout(
            template="plotly_dark",
            title=f"Trend ({reg_tf_label}) & naive projection at {full_name}",
            xaxis_title="Date",
            yaxis_title="Temperature (°C)",
            hovermode="x unified",
            margin=dict(l=60, r=30, t=60, b=40),
        )
        st.plotly_chart(fig6, use_container_width=True)

        st.markdown(
            """
            ⚠️ For your oral exam, you can insist on this idea:  
            this linear regression is a **very simplified model**.  
            It shows the *overall tendency* but does **not** capture the full complexity of the climate system.
            """
        )
    else:
        st.warning("Not enough points to compute a reliable regression.")

# ---------------------------------
# TAB 8 : LIVE & LOCAL FORECAST
# ---------------------------------
with tab8:
    st.subheader("Live situation & local forecast")

    with st.spinner("Fetching live weather / forecast data..."):
        current, df_forecast = fetch_forecast(lat, lon, forecast_days=forecast_days)

    if current:
        st.markdown("### Current conditions")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Temperature now", f"{current.get('temperature', '?')} °C")
        c2.metric("Wind speed", f"{current.get('windspeed', '?')} km/h")
        c3.metric("Wind direction", f"{current.get('winddirection', '?')}°")
        c4.metric("Observation time", current.get("time", "?"))

    if not df_forecast.empty:
        col_t7a, col_t7b = st.columns(2)
        with col_t7a:
            horizon = st.selectbox(
                "Forecast horizon to display",
                ["24 hours", "3 days", "7 days"],
                index=2,
            )
        with col_t7b:
            chart_choice = st.selectbox(
                "Chart type",
                [
                    "Temperature only",
                    "Temperature + precipitation",
                    "Temperature + cloud cover",
                ],
                index=0,
            )

        max_hours = {"24 hours": 24, "3 days": 72, "7 days": 24 * forecast_days}[horizon]
        dff = df_forecast.iloc[:max_hours].copy()

        fig7 = go.Figure()
        fig7.add_trace(
            go.Scatter(
                x=dff.index,
                y=dff["temperature"],
                mode="lines+markers",
                name="Temperature (°C)",
            )
        )

        if chart_choice == "Temperature + precipitation":
            fig7.add_trace(
                go.Bar(
                    x=dff.index,
                    y=dff["precipitation"],
                    name="Precipitation",
                    yaxis="y2",
                    opacity=0.4,
                )
            )
        elif chart_choice == "Temperature + cloud cover":
            fig7.add_trace(
                go.Scatter(
                    x=dff.index,
                    y=dff["cloudcover"],
                    mode="lines",
                    name="Cloud cover (%)",
                    yaxis="y2",
                )
            )

        layout7 = dict(
            template="plotly_dark",
            title=f"Temperature forecast at {full_name} ({horizon})",
            xaxis_title="Date / time",
            yaxis=dict(title="Temperature (°C)"),
            hovermode="x unified",
            margin=dict(l=60, r=30, t=60, b=40),
        )

        if chart_choice != "Temperature only":
            layout7["yaxis2"] = dict(
                title="Precipitation (mm) / Cloud cover (%)",
                overlaying="y",
                side="right",
            )

        fig7.update_layout(**layout7)
        st.plotly_chart(fig7, use_container_width=True)

        with st.expander("Show raw forecast data"):
            st.dataframe(dff)
    else:
        st.warning("No forecast data available.")

# ---------------------------------
# TAB 9 : WORLD MAP
# ---------------------------------
with tab9:
    st.subheader("World map of current temperatures")

    st.markdown(
        "We sample a few major cities worldwide and fetch their current temperature."
    )

    world_cities = [
        ("Paris", 48.8566, 2.3522),
        ("London", 51.5074, -0.1278),
        ("New York", 40.7128, -74.0060),
        ("Tokyo", 35.6895, 139.6917),
        ("Sydney", -33.8688, 151.2093),
        ("Moscow", 55.7558, 37.6173),
        ("Cairo", 30.0444, 31.2357),
        ("Rio de Janeiro", -22.9068, -43.1729),
        ("Johannesburg", -26.2041, 28.0473),
        ("Mexico City", 19.4326, -99.1332),
        ("Buenos Aires", -34.6037, -58.3816),
        ("Mumbai", 19.0760, 72.8777),
        ("Beijing", 39.9042, 116.4074),
        ("Los Angeles", 34.0522, -118.2437),
        ("Toronto", 43.6532, -79.3832),
    ]

    temps = []
    lats = []
    lons = []
    names = []

    with st.spinner("Fetching current temperatures for major cities..."):
        for name, la, lo in world_cities:
            try:
                current_city, _ = fetch_forecast(la, lo, forecast_days=1)
                t = current_city.get("temperature", None)
                if t is not None:
                    temps.append(t)
                    lats.append(la)
                    lons.append(lo)
                    names.append(name)
            except Exception:
                continue

    if temps:
        df_map = pd.DataFrame(
            {"city": names, "lat": lats, "lon": lons, "temp": temps}
        )

        fig_map = px.scatter_geo(
            df_map,
            lat="lat",
            lon="lon",
            color="temp",
            hover_name="city",
            size=None,
            color_continuous_scale="thermal",
            projection="natural earth",
            title="Current temperature in selected major cities",
        )

        fig_map.update_layout(
            margin=dict(l=0, r=0, t=40, b=0),
            template="plotly_dark",
        )

        st.plotly_chart(fig_map, use_container_width=True)

        with st.expander("Show cities / temperatures table"):
            st.dataframe(df_map)
    else:
        st.warning("Could not fetch data for the world map.")
