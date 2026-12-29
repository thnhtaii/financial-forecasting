"""Tiền xử lý chuỗi thời gian, chia tập 70:20:10, chuẩn hóa tránh data leakage và tạo Sliding Window."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.config import (
    DATE_COL,
    GLOBAL_DIFF_COLS,
    GLOBAL_MARKET_RAW_PATH,
    MULTIVARIATE_DAILY_PATH,
    MULTIVARIATE_STATIONARY_PATH,
    SECTOR_STOCKS_RAW_PATH,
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


def _normalize_date_series(series: pd.Series) -> pd.Series:
    """Chuyển cột thời gian về ngày chuẩn YYYY-MM-DD không múi giờ (theo giờ Việt Nam)."""
    dt = pd.to_datetime(series, errors="coerce")
    if dt.dt.tz is not None:
        dt = dt.dt.tz_convert("Asia/Ho_Chi_Minh").dt.tz_localize(None)
    return dt.dt.normalize()


def _merge_strict_past_columns(
    base_df: pd.DataFrame,
    exog_df: pd.DataFrame,
    exog_date_col: str,
    value_cols: List[str],
    base_date_col: str = DATE_COL,
    suffix: str = "_lag1",
) -> pd.DataFrame:
    """Ghép các biến ngoại sinh theo nguyên tắc nhân quả chặt (strictly past: date_exog < date_vn).

    Dùng `pd.merge_asof(..., direction='backward', allow_exact_matches=False)` trên từng biến
    (đã bỏ NaN ngày nghỉ lễ) nên:
    1. Tuyệt đối không gây look-ahead bias (mọi biến ngoại sinh ở dòng ngày t đều đóng cửa
       trước khi phiên HOSE ngày t mở cửa).
    2. Tự động lấy phiên đóng cửa gần nhất trước đó khi thị trường nước ngoài nghỉ lễ
       (tương đương forward-fill, không bao giờ backward-fill).
    """
    result = base_df.copy()
    exog_work = exog_df.copy()
    exog_work[exog_date_col] = _normalize_date_series(exog_work[exog_date_col])

    for col in value_cols:
        if col not in exog_work.columns:
            continue
        sub = (
            exog_work[[exog_date_col, col]]
            .dropna(subset=[exog_date_col, col])
            .sort_values(exog_date_col)
            .drop_duplicates(subset=[exog_date_col], keep="last")
            .rename(columns={exog_date_col: "_exog_date", col: f"{col}{suffix}"})
        )
        merged = pd.merge_asof(
            result[[base_date_col]],
            sub,
            left_on=base_date_col,
            right_on="_exog_date",
            direction="backward",
            allow_exact_matches=False,
        )
        result[f"{col}{suffix}"] = merged[f"{col}{suffix}"].to_numpy()

    return result


def build_multivariate_dataset(
    vnindex_df: pd.DataFrame,
    global_df: pd.DataFrame,
    sector_df: Optional[pd.DataFrame] = None,
    date_col: str = DATE_COL,
) -> pd.DataFrame:
    """Ghép bảng đa biến chuẩn theo trục ngày giao dịch VN-Index (chống look-ahead bias).

    Gồm:
    - VN-Index OHLCV tại ngày t (`open`, `high`, `low`, `close`, `volume`).
    - 11 yếu tố liên thị trường quốc tế từ phiên gần nhất trước ngày t (`*_lag1`).
    - 10 cổ phiếu trụ theo ngành tại Việt Nam từ phiên gần nhất trước ngày t (`*_lag1`).
    """
    base = vnindex_df.copy()
    base[date_col] = _normalize_date_series(base[date_col])
    base = (
        base.dropna(subset=[date_col])
        .sort_values(date_col)
        .drop_duplicates(subset=[date_col], keep="last")
        .reset_index(drop=True)
    )

    # 1. Ghép các yếu tố liên thị trường quốc tế (tất cả strictly < ngày t)
    global_date_col = "date" if "date" in global_df.columns else global_df.columns[0]
    global_cols = [c for c in global_df.columns if c != global_date_col]
    merged = _merge_strict_past_columns(
        base,
        global_df,
        exog_date_col=global_date_col,
        value_cols=global_cols,
        base_date_col=date_col,
        suffix="_lag1",
    )

    # 2. Pivot và ghép rổ cổ phiếu trụ theo ngành (strictly < ngày t để tránh target leakage)
    if sector_df is not None and not sector_df.empty:
        sec = sector_df.copy()
        sec[date_col] = _normalize_date_series(sec[date_col])
        sec_pivot = (
            sec.pivot_table(
                index=date_col,
                columns="symbol",
                values="close",
                aggfunc="last",
            )
            .sort_index()
            .reset_index()
        )
        sec_pivot.columns = [
            date_col if c == date_col else str(c).lower() for c in sec_pivot.columns
        ]
        sector_cols = [c for c in sec_pivot.columns if c != date_col]
        merged = _merge_strict_past_columns(
            merged,
            sec_pivot,
            exog_date_col=date_col,
            value_cols=sector_cols,
            base_date_col=date_col,
            suffix="_lag1",
        )

    # Loại các dòng đầu tiên (thường là dòng đầu 2020-01-02 chưa có cổ phiếu trụ t-1)
    merged = merged.dropna().reset_index(drop=True)
    return merged


def build_stationary_multivariate(
    multivariate_df: pd.DataFrame,
    date_col: str = DATE_COL,
    target_col: str = TARGET_COL,
    diff_base_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Chuyển bảng đa biến sang chuỗi dừng phục vụ kiểm định Tương quan, VIF, Granger và BIC.

    - Chuỗi giá / chỉ số -> lợi suất logarit: ln(x_t / x_{t-1}).
    - Biến lãi suất / chỉ số biến động (vix, us10y) -> sai phân bậc 1: x_t - x_{t-1}.
    """
    diff_set = set(diff_base_cols if diff_base_cols is not None else GLOBAL_DIFF_COLS)
    df = multivariate_df.sort_values(date_col).reset_index(drop=True)

    out = pd.DataFrame({date_col: df[date_col]})
    out["vnindex_log_return"] = np.log(df[target_col] / df[target_col].shift(1))

    exog_cols = [c for c in df.columns if c.endswith("_lag1")]
    for col in exog_cols:
        base_name = col[: -len("_lag1")]
        if base_name in diff_set:
            out[f"{col}_diff"] = df[col].diff()
        else:
            out[f"{col}_log_return"] = np.log(df[col] / df[col].shift(1))

    out = out.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    return out


def preprocess_multivariate(
    vnindex_path: Path = VNINDEX_CLEANED_PATH,
    global_path: Path = GLOBAL_MARKET_RAW_PATH,
    sector_path: Path = SECTOR_STOCKS_RAW_PATH,
    daily_output_path: Path = MULTIVARIATE_DAILY_PATH,
    stationary_output_path: Path = MULTIVARIATE_STATIONARY_PATH,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Tạo và lưu đồng bộ 2 bảng đa biến chuẩn vào data/processed/."""
    vnindex_path = Path(vnindex_path)
    if not vnindex_path.exists():
        vnindex_df, _ = preprocess_vnindex()
    else:
        vnindex_df = pd.read_csv(vnindex_path)

    global_path = Path(global_path)
    if not global_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu quốc tế tại {global_path}. "
            "Hãy chạy `python -m src.data_loader --fetch-global` trước."
        )
    global_df = pd.read_csv(global_path)

    sector_df = None
    sector_path = Path(sector_path)
    if sector_path.exists():
        sector_df = pd.read_parquet(sector_path)

    daily_df = build_multivariate_dataset(vnindex_df, global_df, sector_df)
    stationary_df = build_stationary_multivariate(daily_df)

    daily_output_path = Path(daily_output_path)
    stationary_output_path = Path(stationary_output_path)
    daily_output_path.parent.mkdir(parents=True, exist_ok=True)
    daily_df.to_parquet(daily_output_path, index=False)
    stationary_df.to_parquet(stationary_output_path, index=False)

    report: Dict[str, object] = {
        "daily_rows": int(len(daily_df)),
        "daily_cols": int(daily_df.shape[1]),
        "daily_start": daily_df[DATE_COL].min().date().isoformat(),
        "daily_end": daily_df[DATE_COL].max().date().isoformat(),
        "daily_missing": int(daily_df.isna().sum().sum()),
        "stationary_rows": int(len(stationary_df)),
        "stationary_cols": int(stationary_df.shape[1]),
        "stationary_start": stationary_df[DATE_COL].min().date().isoformat(),
        "stationary_end": stationary_df[DATE_COL].max().date().isoformat(),
        "stationary_missing": int(stationary_df.isna().sum().sum()),
    }
    return daily_df, stationary_df, report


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
        description="Tiền xử lý dữ liệu VN-Index và ghép bảng đa biến chuẩn vào data/processed/."
    )
    parser.add_argument(
        "--fill-method",
        choices=["ffill", "interpolate", "drop"],
        default="ffill",
        help="Phương pháp xử lý giá trị thiếu theo chiều nhân quả (mặc định: ffill).",
    )
    parser.add_argument(
        "--multivariate",
        action="store_true",
        help="Ghép bảng đa biến (VN-Index + quốc tế + cổ phiếu ngành dịch trễ t-1) và bảng chuỗi dừng.",
    )
    args = parser.parse_args()

    _, report = preprocess_vnindex(fill_method=args.fill_method)
    print(f"=== Đã xuất dữ liệu sạch: {VNINDEX_CLEANED_PATH} ===")
    for key, value in report.items():
        print(f"  {key}: {value}")

    if args.multivariate:
        _, _, mv_report = preprocess_multivariate()
        print(f"\n=== Đã xuất bảng đa biến: {MULTIVARIATE_DAILY_PATH.name} & {MULTIVARIATE_STATIONARY_PATH.name} ===")
        for key, value in mv_report.items():
            print(f"  {key}: {value}")

