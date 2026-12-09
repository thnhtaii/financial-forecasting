"""Script tổng hợp bảng so sánh sai số (RMSE, MAE, MAPE) giữa các mô hình trên tập Test."""

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from src.config import COMPARISON_RESULTS_PATH
from src.metrics import compute_all_metrics


def build_comparison_table(
    y_true: np.ndarray,
    model_predictions: Dict[str, np.ndarray],
    output_path: Path = COMPARISON_RESULTS_PATH,
) -> pd.DataFrame:
    """Tính RMSE, MAE, MAPE cho từng mô hình và lưu bảng kết quả ra CSV."""
    rows = []
    for model_name, y_pred in model_predictions.items():
        scores = compute_all_metrics(y_true, y_pred)
        rows.append({"Model": model_name, **scores})

    results_df = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)
    return results_df


if __name__ == "__main__":
    if COMPARISON_RESULTS_PATH.exists():
        print(pd.read_csv(COMPARISON_RESULTS_PATH).to_string(index=False))
    else:
        print(
            f"Chưa có tệp kết quả tại {COMPARISON_RESULTS_PATH}. "
            "Hãy chạy huấn luyện và gọi build_comparison_table()."
        )

