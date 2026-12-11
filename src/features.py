"""Trích xuất chỉ báo kỹ thuật chuyên sâu (Log Return, RSI, Momentum/ROC, MACD)."""

import numpy as np
import pandas as pd
import ta


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Trích xuất các chỉ báo kỹ thuật tài chính từ dữ liệu OHLCV.

    Đầu vào df phải được sắp xếp tăng dần theo cột 'time'.
    """
    data = df.copy()

    # 1. Lợi suất logarit (Log Return) - giúp ổn định phương sai chuỗi giá
    data["log_return"] = np.log(data["close"] / data["close"].shift(1))

    # 2. Chỉ báo sức mạnh tương đối RSI (chu kỳ 14 phiên)
    data["rsi_14"] = ta.momentum.RSIIndicator(close=data["close"], window=14).rsi()

    # 3. Chỉ báo động lượng Momentum / ROC (chu kỳ 10 phiên)
    data["momentum_10"] = ta.momentum.ROCIndicator(close=data["close"], window=10).roc()

    # 4. Chỉ báo MACD (12, 26, 9)
    macd = ta.trend.MACD(close=data["close"], window_slow=26, window_fast=12, window_sign=9)
    data["macd"] = macd.macd()
    data["macd_signal"] = macd.macd_signal()
    data["macd_diff"] = macd.macd_diff()

    # Loại bỏ các dòng NaN sinh ra ở giai đoạn khởi tạo cửa sổ chỉ báo (26 phiên đầu)
    data = data.dropna().reset_index(drop=True)
    return data
