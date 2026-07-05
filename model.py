import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import diag



def create_lag_features(series: pd.Series, lags: int = 5) -> pd.DataFrame:

    df = pd.DataFrame(series)
    df.columns = ["Target"]

    for i in range(1, lags+1):
        df[f"lag_{i}"] = df["Target"].shift(i)

    return df.dropna()



def train_test_split(df: pd.DataFrame, test_size: float = 0.2) -> tuple:

    split_index = int(len(df) * (1 - test_size))
    train = df.iloc[:split_index]
    test = df.iloc[split_index:]

    return train, test



def eval_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict:

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)

    return {
        "RMSE": round(rmse, 3),
        "MAE": round(mae, 3)
    }



def fit_arima_forecast(train: pd.Series, test: pd.Series, order=(1, 0, 1)) -> tuple:

    model = ARIMA(train.values, order=order)
    model_fit = model.fit()

    forecast = model_fit.forecast(steps=len(test))

    return forecast



def fit_xgboost_forecast(train_df: pd.Series, test_df: pd.Series, lags: int = 5) -> tuple:

    X_train, y_train = train_df.drop("Target", axis=1), train_df["Target"]
    X_test = test_df.drop("Target", axis=1)

    model = XGBRegressor(n_estimators=100, learning_rate=.05, random_state=42)
    model.fit(X_train, y_train)

    forecast = model.predict(X_test)

    return forecast



if __name__ == "__main__":

    raw_data = diag.fetch_stock_data("AAPL", "2023-01-01", "2026-01-01")
    returns_data = raw_data["Returns"]

    train_data, test_data = train_test_split(returns_data, test_size=.2)

    print("\n--- Fitting ARIMA Model on Log Returns ---")
    arima_forecast = fit_arima_forecast(train_data, test_data)
    eval_metrics_arima = eval_predictions(test_data, arima_forecast)
    print(f"\nEvaluation Metrics for ARIMA: RMSE = {eval_metrics_arima['RMSE']}, MAE = {eval_metrics_arima['MAE']}")

    print("\n--- Fitting XGBoost Model on Lagged Features ---")
    lag_df = create_lag_features(returns_data, lags=5)
    train_lagged, test_lagged = train_test_split(lag_df, test_size=.2)
    xgb_forecast = fit_xgboost_forecast(train_lagged, test_lagged, lags=5)
    eval_metrics_xgb = eval_predictions(test_lagged["Target"], xgb_forecast)
    print(f"\nEvaluation Metrics for XGBoost: RMSE = {eval_metrics_xgb['RMSE']}, MAE = {eval_metrics_xgb['MAE']}")
