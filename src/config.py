"""Cấu hình trung tâm cho toàn bộ pipeline dự báo tài chính."""

from pathlib import Path

# Đường dẫn thư mục dự án
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SAVED_MODELS_DIR = OUTPUTS_DIR / "saved_models"
FIGURES_DIR = OUTPUTS_DIR / "figures"

# Đường dẫn tệp dữ liệu gốc (không chỉnh sửa tay)
VNINDEX_RAW_PATH = RAW_DATA_DIR / "vnindex_daily_2020_2026.csv"
SECTOR_STOCKS_RAW_PATH = RAW_DATA_DIR / "sector_stocks_raw.parquet"
GDP_RAW_DIR = RAW_DATA_DIR / "API_NY.GDP.MKTP.KD.ZG_DS2_en_csv_v2_258059"
GDP_RAW_CSV_PATH = GDP_RAW_DIR / "API_NY.GDP.MKTP.KD.ZG_DS2_en_csv_v2_258059.csv"

# Đường dẫn tệp dữ liệu đã xử lý
VNINDEX_CLEANED_PATH = PROCESSED_DATA_DIR / "vnindex_cleaned.csv"
VNINDEX_FEATURES_PATH = PROCESSED_DATA_DIR / "vnindex_features.parquet"
TRAIN_DATA_PATH = PROCESSED_DATA_DIR / "train.parquet"
VAL_DATA_PATH = PROCESSED_DATA_DIR / "val.parquet"
TEST_DATA_PATH = PROCESSED_DATA_DIR / "test.parquet"

# Đường dẫn kết quả đầu ra
COMPARISON_RESULTS_PATH = OUTPUTS_DIR / "comparison_results.csv"

# Tham số thị trường & thời gian
INDEX_SYMBOL = "VNINDEX"
SECTOR_SYMBOLS = ["VCB", "BID", "VHM", "VIC", "HPG", "FPT", "MWG", "GAS", "VNM", "MSN"]
START_DATE = "2020-01-01"
END_DATE = "2026-12-31"
TARGET_COL = "close"
DATE_COL = "time"

# Tỷ lệ chia tập dữ liệu theo trục thời gian (70% : 20% : 10%)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.20
TEST_RATIO = 0.10

# Tham số huấn luyện và tái lập thực nghiệm
RANDOM_SEED = 42
WINDOW_SIZE = 20
FORECAST_HORIZON = 1
FIGURE_DPI = 300

