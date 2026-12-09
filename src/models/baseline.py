"""Các mô hình cơ sở (Naive Baseline): Persistence và Moving Average."""

import numpy as np


class NaivePersistenceModel:
    """Dự báo giá trị kỳ tới bằng chính giá trị kỳ liền trước (y_hat_t = y_{t-1})."""

    def predict(self, series: np.ndarray) -> np.ndarray:
        values = np.asarray(series, dtype=np.float64)
        if len(values) < 2:
            raise ValueError("Chuỗi đầu vào phải có ít nhất 2 quan sát.")
        return values[:-1]


class MovingAverageModel:
    """Dự báo giá trị kỳ tới bằng trung bình trượt k kỳ gần nhất."""

    def __init__(self, window: int = 5):
        if window < 1:
            raise ValueError("window phải >= 1.")
        self.window = window

    def predict(self, series: np.ndarray) -> np.ndarray:
        values = np.asarray(series, dtype=np.float64)
        if len(values) <= self.window:
            raise ValueError("Độ dài chuỗi phải lớn hơn kích thước cửa sổ window.")
        preds = [
            np.mean(values[i - self.window : i])
            for i in range(self.window, len(values))
        ]
        return np.asarray(preds, dtype=np.float64)

