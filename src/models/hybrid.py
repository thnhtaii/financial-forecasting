"""Mô hình lai tuyến tính + phi tuyến: ARIMA/VAR dự báo thành phần tuyến tính, mạng nơ-ron học phần dư."""

from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from src.models.deep_learning import LSTMForecaster
from src.models.statistical import ARIMAModel


class HybridLinearNNModel:
    """Mô hình lai y_hat = L_hat (tuyến tính từ ARIMA) + N_hat (phần dư phi tuyến từ mạng nơ-ron)."""

    def __init__(
        self,
        linear_model: Optional[ARIMAModel] = None,
        residual_model: Optional[nn.Module] = None,
        window_size: int = 20,
        lr: float = 1e-3,
        epochs: int = 50,
    ):
        self.linear_model = linear_model or ARIMAModel(order=(1, 1, 1))
        self.residual_model = residual_model or LSTMForecaster(input_size=1, hidden_size=32)
        self.window_size = window_size
        self.lr = lr
        self.epochs = epochs

    def _build_residual_windows(self, residuals: np.ndarray):
        X, y = [], []
        for i in range(len(residuals) - self.window_size):
            X.append(residuals[i : i + self.window_size])
            y.append(residuals[i + self.window_size])
        X_arr = np.asarray(X, dtype=np.float32)[..., np.newaxis]
        y_arr = np.asarray(y, dtype=np.float32)
        return torch.tensor(X_arr), torch.tensor(y_arr)

    def fit(self, train_series) -> "HybridLinearNNModel":
        self.linear_model.fit(train_series)
        residuals = self.linear_model.residuals
        if len(residuals) <= self.window_size:
            raise ValueError("Chuỗi phần dư quá ngắn so với window_size.")

        X_res, y_res = self._build_residual_windows(residuals)
        optimizer = torch.optim.Adam(self.residual_model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        self.residual_model.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            preds = self.residual_model(X_res)
            loss = criterion(preds, y_res)
            loss.backward()
            optimizer.step()

        return self

    def combine_predictions(
        self, linear_preds: np.ndarray, residual_preds: np.ndarray
    ) -> np.ndarray:
        """Kết hợp thành phần dự báo tuyến tính và phi tuyến."""
        return np.asarray(linear_preds, dtype=np.float64) + np.asarray(
            residual_preds, dtype=np.float64
        )

