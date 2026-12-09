"""Tính toán các chỉ báo kỹ thuật (RSI, MACD, Momentum, lợi suất log, đường trung bình động)."""

import numpy as np
import pandas as pd

from src.config import TARGET_COL


def compute_log_return(series: pd.Series) -> pd.Series:
    """Tính lợi suất logarit ngày r_t = ln(P_t / P_{t-1})."""
    return np.log(series / series.shift(1))


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Tính chỉ báo sức mạnh tương đối RSI."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def compute_macd(
    series: pd.Series,
    fast_span: int = 12,
    slow_span: int = 26,
    signal_span: int = 9,
) -> pd.DataFrame:
    """Tính MACD Line, Signal Line và MACD Histogram."""
    ema_fast = series.ewm(span=fast_span, adjust=False).mean()
    ema_slow = series.ewm(span=slow_span, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal_span, adjust=False).mean()
    macd_hist = macd_line - signal_line
    return pd.DataFrame(
        {
            "macd": macd_line,
            "macd_signal": signal_line,
            "macd_hist": macd_hist,
        },
        index=series.index,
    )


def compute_momentum(series: pd.Series, period: int = 10) -> pd.Series:
    """Tính chỉ báo động lượng Momentum = P_t - P_{t-period}."""
    return series - series.shift(period)


def add_technical_indicators(
    df: pd.DataFrame,
    price_col: str = TARGET_COL,
    dropna: bool = True,
) -> pd.DataFrame:
    """Bổ sung đầy đủ bộ đặc trưng kỹ thuật cho chuỗi giá tài chính."""
    feat = df.copy()
    price = feat[price_col]

    feat["log_return"] = compute_log_return(price)
    feat["rsi_14"] = compute_rsi(price, period=14)

    macd_df = compute_macd(price)
    feat["macd"] = macd_df["macd"]
    feat["macd_signal"] = macd_df["macd_signal"]
    feat["macd_hist"] = macd_df["macd_hist"]

    feat["momentum_10"] = compute_momentum(price, period=10)
    feat["sma_5"] = price.rolling(window=5).mean()
    feat["sma_20"] = price.rolling(window=20).mean()
    feat["volatility_20"] = feat["log_return"].rolling(window=20).std()

    if dropna:
        feat = feat.dropna().reset_index(drop=True)
    return feat

