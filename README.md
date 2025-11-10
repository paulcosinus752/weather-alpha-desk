# 🌡️🧠 Weather Alpha Desk

**Weather Alpha Desk** is a Streamlit app that treats **temperature like a traded asset**.

It pulls historical and forecast weather data from the **Open-Meteo API** and visualizes it using tools normally used in **algorithmic trading** and **quant finance**.

Built as a personal project for the French *Grand Oral* exam to explore one question:

> _Can we analyse and “predict” temperatures using the same tools as financial markets?_

---

## ✨ Key features

- 📊 **Trading-style dashboard**
  - Temperature as **OHLC candlesticks**
  - Customizable timeframes: Hour / Day / Week / Month  
  - Short / long **moving averages** on candles

- 📉 **Trend & volatility analysis**
  - Rolling moving averages on aggregated timeframes  
  - **Bollinger Bands** on temperature  
  - **Rolling volatility** (standard deviation)

- 📐 **Technical indicators on weather**
  - **RSI** (Relative Strength Index) on temperature
  - **MACD** (Moving Average Convergence Divergence)
  - **Stochastic oscillator**
  - Daily **correlation matrix**: temperature, apparent temperature, humidity, wind, precipitation, cloud cover

- 🌍 **Weather variables & global view**
  - Humidity, wind speed, precipitation, cloud cover (aggregated by day / week / month)
  - **Global map** of current temperatures in major cities worldwide

- ⏱️ **Live & forecast**
  - Current weather for the selected city
  - Hourly forecast (24h / 3 days / 7 days)
  - Combined views: temperature + precipitation / cloud cover

- 🔮 **Simple trend & projection**
  - Linear regression on aggregated temperatures  
  - 1-year **naive projection** to illustrate the difference between simple models and real climate complexity

---

## 🧱 Tech stack

- **Python**
- **Streamlit** for the web app & UI
- **Pandas / NumPy** for data handling
- **Plotly** for interactive charts (candles, indicators, map)
- **Open-Meteo API** for historical & forecast weather data

---

## 🚀 Run locally

```bash
git clone https://github.com/<your-username>/weather-alpha-desk.git
cd weather-alpha-desk
pip install -r requirements.txt
streamlit run meteo_app.py
