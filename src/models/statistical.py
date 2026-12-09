"""Các mô hình thống kê cổ điển: ARIMA, SARIMA và VAR (statsmodels)."""

import pickle
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX


class ARIMAModel:
    """Wrapper cho mô hình ARIMA(p, d, q) sử dụng statsmodels."""

    def __init__(self, order: Tuple[int, int, int] = (1, 1, 1)):
        self.order = order
        self.fitted_model = None

    def fit(self, series: pd.Series):
        self.fitted_model = ARIMA(series, order=self.order).fit()
        return self

    def forecast(self, steps: int = 1) -> np.ndarray:
        if self.fitted_model is None:
            raise RuntimeError("Cần gọi fit() trước khi forecast().")
        return np.asarray(self.fitted_model.forecast(steps=steps), dtype=np.float64)

    @property
    def residuals(self) -> np.ndarray:
        if self.fitted_model is None:
            raise RuntimeError("Mô hình chưa được huấn luyện.")
        return np.asarray(self.fitted_model.resid, dtype=np.float64)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.fitted_model, f)


class SARIMAModel:
    """Wrapper cho mô hình SARIMA(p, d, q)(P, D, Q, s)."""

    def __init__(
        self,
        order: Tuple[int, int, int] = (1, 1, 1),
        seasonal_order: Tuple[int, int, int, int] = (0, 0, 0, 5),
    ):
        self.order = order
        self.seasonal_order = seasonal_order
        self.fitted_model = None

    def fit(self, series: pd.Series):
        self.fitted_model = SARIMAX(
            series,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        return self

    def forecast(self, steps: int = 1) -> np.ndarray:
        if self.fitted_model is None:
            raise RuntimeError("Cần gọi fit() trước khi forecast().")
        return np.asarray(self.fitted_model.forecast(steps=steps), dtype=np.float64)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.fitted_model, f)


class VARModel:
    """Wrapper cho mô hình Vector Autoregression (VAR) cho dữ liệu đa biến."""

    def __init__(self, maxlags: int = 5):
        self.maxlags = maxlags
        self.fitted_model = None

    def fit(self, df: pd.DataFrame):
        self.fitted_model = VAR(df).fit(maxlags=self.maxlags, ic="aic")
        return self

    def forecast(self, history: np.ndarray, steps: int = 1) -> np.ndarray:
        if self.fitted_model is None:
            raise RuntimeError("Cần gọi fit() trước khi forecast().")
        lag_order = self.fitted_model.k_ar
        return np.asarray(
            self.fitted_model.forecast(y=history[-lag_order:], steps=steps),
            dtype=np.float64,
        )

