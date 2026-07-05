import yfinance as yf
import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller, acf, pacf



def fetch_stock_data(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:

    raw_data = yf.download(ticker, start=start_date, end=end_date)

    if raw_data.empty:
        raise ValueError(f"No data found for ticker {ticker} between {start_date} and {end_date}.") 
    
    data = raw_data[['Close']].copy()
    data["Returns"] = np.log(data["Close"] / data["Close"].shift(1))
    data = data.dropna()
    
    return data



def adf_test(series: pd.Series) -> dict:

    result = adfuller(series.dropna(), maxlag=12)

    return {
        "ADF Statistic": round(result[0], 3),
        "p-value": round(result[1], 3),
        "Critical Values (5%)": round(result[4]["5%"], 3),
        "is_stationary": result[1] < 0.05  # True if p-value < 0.05, indicating stationarity
    }



def autocorr(series: pd.Series, nlags: int = 20) -> dict:

    acf_vals = acf(series.dropna(), nlags=nlags)
    pacf_vals = pacf(series.dropna(), nlags=nlags, method='ols')

    return {
        "ACF": acf_vals.tolist(),
        "PACF": pacf_vals.tolist()
    }



if __name__ == "__main__":

    # Test using Apple stock data
    print("Fetching Apple (AAPL) stock data...")
    stock_data = fetch_stock_data("AAPL", "2023-01-01", "2026-01-01")
    
    print("\n--- Testing Raw Closing Prices for Stationarity ---")
    raw_test = adf_test(stock_data['Close'])
    print(f"P-Value: {raw_test['p-value']} | Stationary? {raw_test['is_stationary']}")
    
    print("\n--- Testing Calculated Log Returns for Stationarity ---")
    returns_test = adf_test(stock_data['Returns'])
    print(f"P-Value: {returns_test['p-value']} | Stationary? {returns_test['is_stationary']}")
