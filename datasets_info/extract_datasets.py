import yfinance as yf
import pandas as pd
import ta
from ta.trend import MACD, EMAIndicator
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands, AverageTrueRange
import os

# Create folder
folder = "10_years_datasets"
if not os.path.exists(folder):
    os.makedirs(folder)

print("Downloading NIFTY 50 (10 years)...")
# 1. NIFTY 50 Historical Dataset
nifty = yf.download("^NSEI", period="10y", progress=False)
if isinstance(nifty.columns, pd.MultiIndex):
    nifty.columns = nifty.columns.droplevel(1)
nifty.to_csv(f"{folder}/nifty50_historical.csv")

print("Downloading GIFT NIFTY proxies (10 years)...")
# 2. GIFT NIFTY Dataset (Proxy)
gift = yf.download("NIFTYBEES.NS", period="10y", progress=False)
if isinstance(gift.columns, pd.MultiIndex):
    gift.columns = gift.columns.droplevel(1)
gift.to_csv(f"{folder}/gift_nifty.csv")

print("Computing Technical Indicators...")
# 3. Technical Indicator Dataset
ti_df = pd.DataFrame(index=nifty.index)

# Ensure close is float
close = nifty["Close"].astype(float)
high = nifty["High"].astype(float)
low = nifty["Low"].astype(float)

ti_df["RSI"] = RSIIndicator(close, window=14).rsi()
macd_indicator = MACD(close)
ti_df["MACD"] = macd_indicator.macd()

bb_indicator = BollingerBands(close)
ti_df["Bollinger_Upper"] = bb_indicator.bollinger_hband()
ti_df["Bollinger_Lower"] = bb_indicator.bollinger_lband()

ti_df["ATR"] = AverageTrueRange(high, low, close, window=14).average_true_range()
ti_df["EMA_20"] = EMAIndicator(close, window=20).ema_indicator()

ti_df.to_csv(f"{folder}/technical_indicators.csv")

print("Downloading Macroeconomic Data (10 years)...")
# 4. Macroeconomic Dataset
macro_symbols = {"India VIX": "^INDIAVIX", "USD/INR": "INR=X", "S&P 500": "^GSPC", "Gold": "GC=F"}
macro_data = {}
for name, sym in macro_symbols.items():
    df = yf.download(sym, period="10y", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    if "Close" in df.columns:
        macro_data[name] = df["Close"]

macro_df = pd.DataFrame(macro_data)
macro_df.ffill(inplace=True)
macro_df.to_csv(f"{folder}/macroeconomic_data.csv")

print("Constructing Asset Graph...")
# 5. Asset Graph Dataset (Correlation Matrix of NIFTY and Macro features)
assets_df = pd.DataFrame({
    "NIFTY50": nifty["Close"],
    **{k: macro_df[k] for k in macro_df.columns}
})
correlation_matrix = assets_df.corr()
correlation_matrix.to_csv(f"{folder}/asset_graph.csv")

print(f"All datasets have been saved to '{folder}/'")
