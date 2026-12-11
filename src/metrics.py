"""Bộ 3 thước đo đánh giá chuẩn đề tài: RMSE, MAE, MAPE."""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
) -> dict:
    """Tính toán bộ 3 chỉ số sai số chuẩn của đề tài: RMSE, MAE, MAPE."""
    y_true = np.asarray(y_true, dtype=float).flatten()
    y_pred = np.asarray(y_pred, dtype=float).flatten()

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)

    # Tránh chia cho 0 khi tính MAPE
    non_zero_mask = y_true != 0
    mape = (
        np.mean(
            np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask])
        )
        * 100
    )

    return {
        "Model": model_name,
        "RMSE": round(float(rmse), 4),
        "MAE": round(float(mae), 4),
        "MAPE (%)": round(float(mape), 4),
    }


# Alias tương thích ngược nếu có notebook/script cũ gọi compute_all_metrics
compute_all_metrics = evaluate_predictions
