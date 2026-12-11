"""Quản lý tham số tập trung cho cả nhóm (3 thành viên)."""

from pathlib import Path

# Đường dẫn gốc của dự án
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
OUTPUTS_DIR = ROOT_DIR / "outputs"
OUTPUT_FIGURES_DIR = OUTPUTS_DIR / "figures"
SAVED_MODELS_DIR = OUTPUTS_DIR / "saved_models"

# Alias tương thích với các module khác
PROJECT_ROOT = ROOT_DIR
RAW_DATA_DIR = DATA_RAW_DIR
PROCESSED_DATA_DIR = DATA_PROCESSED_DIR
FIGURES_DIR = OUTPUT_FIGURES_DIR

# Đường dẫn tệp dữ liệu gốc (tuyệt đối không chỉnh sửa tay)
VNINDEX_RAW_PATH = DATA_RAW_DIR / "vnindex_daily_2020_2026.csv"
SECTOR_STOCKS_RAW_PATH = DATA_RAW_DIR / "sector_stocks_raw.parquet"
GDP_RAW_DIR = DATA_RAW_DIR / "API_NY.GDP.MKTP.KD.ZG_DS2_en_csv_v2_258059"
GDP_RAW_CSV_PATH = GDP_RAW_DIR / "API_NY.GDP.MKTP.KD.ZG_DS2_en_csv_v2_258059.csv"

# Đường dẫn tệp dữ liệu đã xử lý
VNINDEX_CLEANED_PATH = DATA_PROCESSED_DIR / "vnindex_cleaned.csv"
VNINDEX_FEATURES_PATH = DATA_PROCESSED_DIR / "vnindex_features.parquet"
TRAIN_DATA_PATH = DATA_PROCESSED_DIR / "train.parquet"
VAL_DATA_PATH = DATA_PROCESSED_DIR / "val.parquet"
TEST_DATA_PATH = DATA_PROCESSED_DIR / "test.parquet"

# Đường dẫn bảng tổng hợp kết quả
COMPARISON_RESULTS_PATH = OUTPUTS_DIR / "comparison_results.csv"

# Cấu hình dữ liệu chứng khoán (vnstock 6.x dùng nguồn 'dnse' đã cấu hình API key)
SYMBOL = "VNINDEX"
INDEX_SYMBOL = SYMBOL
SOURCE = "dnse"
SECTOR_SYMBOLS = ["VCB", "BID", "VHM", "VIC", "HPG", "FPT", "MWG", "GAS", "VNM", "MSN"]
START_DATE = "2020-01-01"
END_DATE = "2026-12-01"
DATE_COL = "time"
TARGET_COL = "close"

# Tỷ lệ chia dữ liệu theo trục thời gian (không shuffle)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.20
TEST_RATIO = 0.10

# Cấu hình trượt cửa sổ (Sliding Window) cho Deep Learning
WINDOW_SIZE = 20        # Dùng 20 phiên quá khứ để dự báo phiên tiếp theo
FORECAST_HORIZON = 1    # Dự báo trước 1 phiên (t+1)
RANDOM_SEED = 42
FIGURE_DPI = 300
