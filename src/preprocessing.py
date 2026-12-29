"""Tiền xử lý chuỗi thời gian, chia tập 70:20:10, chuẩn hóa tránh data leakage và tạo Sliding Window."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.config import (
    DATE_COL,
    TARGET_COL,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
    VNINDEX_CLEANED_PATH,
    VNINDEX_RAW_PATH,
    WINDOW_SIZE,
)


def clean_time_series(
    df: pd.DataFrame,
    date_col: str = DATE_COL,
    fill_method: str = "ffill",
) -> pd.DataFrame:
    """Làm sạch chuỗi thời gian: chuẩn hóa ngày, sắp xếp tăng dần, loại trùng lặp và xử lý missing.

    Lưu ý chống rò rỉ dữ liệu (data leakage):
    - Chỉ sử dụng điền xuôi theo chiều thời gian (forward-fill) và loại bỏ các dòng
      thiếu ở đầu chuỗi (nếu có), tuyệt đối không dùng backward-fill (bfill).
    """
    cleaned = df.copy()
    cleaned[date_col] = pd.to_datetime(cleaned[date_col], errors="coerce")
    cleaned = cleaned.dropna(subset=[date_col])

    # Chuẩn hóa về ngày không múi giờ (YYYY-MM-DD theo giờ Việt Nam)
    if cleaned[date_col].dt.tz is not None:
        cleaned[date_col] = (
            cleaned[date_col].dt.tz_convert("Asia/Ho_Chi_Minh").dt.tz_localize(None)
        )
    cleaned[date_col] = cleaned[date_col].dt.normalize()

    # Sắp xếp tăng dần theo thời gian và loại ngày trùng lặp
    cleaned = cleaned.sort_values(date_col).drop_duplicates(
        subset=[date_col], keep="last"
    )

    # Xử lý giá trị thiếu theo đúng chiều nhân quả (không dùng bfill)
    if fill_method == "ffill":
        cleaned = cleaned.ffill()
    elif fill_method == "interpolate":
        num_cols = cleaned.select_dtypes(include=[np.number]).columns
        cleaned[num_cols] = cleaned[num_cols].interpolate(
            method="linear", limit_direction="forward"
        )
    elif fill_method != "drop":
        raise ValueError("fill_method chỉ hỗ trợ 'ffill', 'interpolate' hoặc 'drop'.")

    cleaned = cleaned.dropna().reset_index(drop=True)
    return cleaned


def validate_cleaned_series(
    df: pd.DataFrame,
    date_col: str = DATE_COL,
) -> Dict[str, object]:
    """Kiểm tra chất lượng chuỗi thời gian OHLCV sau khi làm sạch."""
    dates = pd.to_datetime(df[date_col])
    report: Dict[str, object] = {
        "rows": int(len(df)),
        "start": dates.min().date().isoformat() if len(df) > 0 else None,
        "end": dates.max().date().isoformat() if len(df) > 0 else None,
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_dates": int(dates.duplicated().sum()),
        "is_sorted": bool(dates.is_monotonic_increasing),
    }

    ohlc_cols = ["open", "high", "low", "close"]
    if all(col in df.columns for col in ohlc_cols):
        ohlc_violations = (
            (df["high"] < df[["open", "close", "low"]].max(axis=1))
            | (df["low"] > df[["open", "close", "high"]].min(axis=1))
        )
        report["ohlc_violations"] = int(ohlc_violations.sum())
        report["non_positive_prices"] = int((df[ohlc_cols] <= 0).any(axis=1).sum())

    if "volume" in df.columns:
        report["non_positive_volume"] = int((df["volume"] <= 0).sum())

    return report


def preprocess_vnindex(
    raw_path: Path = VNINDEX_RAW_PATH,
    output_path: Path = VNINDEX_CLEANED_PATH,
    fill_method: str = "ffill",
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Đọc dữ liệu VN-Index gốc, làm sạch và xuất tệp chuẩn ra data/processed/."""
    raw_path = Path(raw_path)
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu gốc tại {raw_path}. "
            "Hãy chạy `python -m src.data_loader --fetch` trước."
        )

    raw_df = pd.read_csv(raw_path)
    cleaned_df = clean_time_series(raw_df, date_col=DATE_COL, fill_method=fill_method)
    report = validate_cleaned_series(cleaned_df, date_col=DATE_COL)
    report["raw_rows"] = int(len(raw_df))
    report["dropped_rows"] = int(len(raw_df) - len(cleaned_df))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(output_path, index=False)
    return cleaned_df, report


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


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Tiền xử lý dữ liệu VN-Index gốc và xuất data/processed/vnindex_cleaned.csv."
    )
    parser.add_argument(
        "--fill-method",
        choices=["ffill", "interpolate", "drop"],
        default="ffill",
        help="Phương pháp xử lý giá trị thiếu theo chiều nhân quả (mặc định: ffill).",
    )
    args = parser.parse_args()

    _, report = preprocess_vnindex(fill_method=args.fill_method)
    print(f"=== Đã xuất dữ liệu sạch: {VNINDEX_CLEANED_PATH} ===")
    for key, value in report.items():
        print(f"  {key}: {value}")

