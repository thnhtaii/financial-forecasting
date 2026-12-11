"""Script chạy luồng huấn luyện tự động (end-to-end pipeline)."""

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import (
    RANDOM_SEED,
    SAVED_MODELS_DIR,
    TARGET_COL,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
    VAL_DATA_PATH,
    VNINDEX_CLEANED_PATH,
    VNINDEX_FEATURES_PATH,
    VNINDEX_RAW_PATH,
)
from src.features import add_technical_indicators
from src.metrics import evaluate_predictions
from src.models.baseline import NaivePersistenceModel
from src.models.statistical import ARIMAModel
from src.preprocessing import chronological_split, clean_time_series


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Cố định seed để đảm bảo khả năng tái lập kết quả thực nghiệm."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_datasets(raw_path: Path = VNINDEX_RAW_PATH):
    """Đọc dữ liệu thô, làm sạch, tạo chỉ báo kỹ thuật và chia 70:20:10."""
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu thô tại {raw_path}. "
            "Hãy chạy src.data_loader.fetch_vnindex_data() trước."
        )

    raw_df = pd.read_csv(raw_path)
    cleaned_df = clean_time_series(raw_df)
    VNINDEX_CLEANED_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(VNINDEX_CLEANED_PATH, index=False)

    feat_df = add_technical_indicators(cleaned_df)
    feat_df.to_parquet(VNINDEX_FEATURES_PATH, index=False)

    train_df, val_df, test_df = chronological_split(feat_df)
    train_df.to_parquet(TRAIN_DATA_PATH, index=False)
    val_df.to_parquet(VAL_DATA_PATH, index=False)
    test_df.to_parquet(TEST_DATA_PATH, index=False)
    return train_df, val_df, test_df


def run_pipeline() -> None:
    """Chạy luồng chuẩn bị dữ liệu và huấn luyện mô hình cơ sở/thống kê mẫu."""
    set_seed(RANDOM_SEED)
    train_df, val_df, test_df = prepare_datasets()

    # 1. Đánh giá Naive Baseline trên tập Test
    naive = NaivePersistenceModel()
    test_vals = test_df[TARGET_COL].to_numpy()
    naive_preds = naive.predict(test_vals)
    naive_metrics = evaluate_predictions(test_vals[1:], naive_preds, model_name="Naive Baseline")
    print(f"[Naive Baseline] Test metrics: {naive_metrics}")

    # 2. Huấn luyện và lưu ARIMA(1,1,1) mẫu
    arima = ARIMAModel(order=(1, 1, 1)).fit(train_df[TARGET_COL])
    arima.save(SAVED_MODELS_DIR / "arima_111.pkl")
    print(f"Đã lưu mô hình ARIMA tại {SAVED_MODELS_DIR / 'arima_111.pkl'}")


if __name__ == "__main__":
    run_pipeline()

