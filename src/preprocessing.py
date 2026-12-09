"""Tiền xử lý chuỗi thời gian, chia tập 70:20:10, chuẩn hóa tránh data leakage và tạo Sliding Window."""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.config import DATE_COL, TARGET_COL, TEST_RATIO, TRAIN_RATIO, VAL_RATIO, WINDOW_SIZE


def clean_time_series(
    df: pd.DataFrame,
    date_col: str = DATE_COL,
    fill_method: str = "ffill",
) -> pd.DataFrame:
    """Sắp xếp theo trục thời gian, loại trùng lặp ngày và xử lý giá trị thiếu."""
    cleaned = df.copy()
    cleaned[date_col] = pd.to_datetime(cleaned[date_col])
    cleaned = cleaned.sort_values(date_col).drop_duplicates(subset=[date_col], keep="last")

    if fill_method == "ffill":
        cleaned = cleaned.ffill().bfill()
    elif fill_method == "interpolate":
        num_cols = cleaned.select_dtypes(include=[np.number]).columns
        cleaned[num_cols] = cleaned[num_cols].interpolate(method="linear").bfill().ffill()

    return cleaned.reset_index(drop=True)


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chia tập dữ liệu tuần tự theo thời gian (không xáo trộn) theo tỷ lệ 70:20:10."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Tổng train_ratio + val_ratio + test_ratio phải bằng 1.0.")

    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = df.iloc[:train_end].copy().reset_index(drop=True)
    val_df = df.iloc[train_end:val_end].copy().reset_index(drop=True)
    test_df = df.iloc[val_end:].copy().reset_index(drop=True)
    return train_df, val_df, test_df


def fit_transform_scalers(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    scaler_type: str = "standard",
):
    """Chỉ fit Scaler trên tập Train, sau đó transform trên Val và Test để tránh data leakage."""
    scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()

    train_scaled = train_df.copy()
    val_scaled = val_df.copy()
    test_scaled = test_df.copy()

    train_scaled[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    val_scaled[feature_cols] = scaler.transform(val_df[feature_cols])
    test_scaled[feature_cols] = scaler.transform(test_df[feature_cols])
    return train_scaled, val_scaled, test_scaled, scaler


def create_sliding_windows(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    target_col: str = TARGET_COL,
    window_size: int = WINDOW_SIZE,
    horizon: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Tạo cặp đầu vào X (N, window_size, n_features) và nhãn y (N, horizon)."""
    cols = feature_cols if feature_cols is not None else [target_col]
    features = df[cols].to_numpy(dtype=np.float32)
    targets = df[target_col].to_numpy(dtype=np.float32)

    X, y = [], []
    max_idx = len(df) - window_size - horizon + 1
    for i in range(max_idx):
        X.append(features[i : i + window_size])
        target_slice = targets[i + window_size : i + window_size + horizon]
        y.append(target_slice if horizon > 1 else target_slice[0])

    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)

