# Hệ thống Dự báo Chuỗi thời gian Tài chính (`financial-forecasting`)

Tài liệu hướng dẫn cài đặt, tổ chức mã nguồn và vận hành hệ thống thực nghiệm dự báo chuỗi thời gian tài chính (phục vụ Báo cáo tổng kết - Mục 17.2).

## 1. Cấu trúc thư mục

```text
financial-forecasting/
├── data/
│   ├── raw/                                 # Dữ liệu gốc (tuyệt đối không chỉnh sửa tay)
│   │   ├── API_NY.GDP.MKTP.KD.ZG_DS2_en_csv_v2_258059/  # Dữ liệu GDP gốc World Bank (NY.GDP.MKTP.KD.ZG)
│   │   ├── vnindex_daily_2020_2026.csv      # Dữ liệu VN-Index tải từ vnstock (sinh khi chạy loader)
│   │   └── sector_stocks_raw.parquet        # Dữ liệu rổ cổ phiếu ngành (tùy chọn đa biến)
│   └── processed/                           # Dữ liệu sau tiền xử lý & đặc trưng kỹ thuật
│       ├── vnindex_cleaned.csv
│       ├── vnindex_features.parquet
│       ├── train.parquet                    # 70% đầu
│       ├── val.parquet                      # 20% tiếp theo
│       └── test.parquet                     # 10% cuối
├── notebooks/                               # Notebook khám phá, kiểm định và phân tích
│   ├── 01_data_collection_eda.ipynb
│   ├── 02_statistical_tests.ipynb
│   ├── 03_baseline_and_arima.ipynb
│   └── 04_residual_and_error_analysis.ipynb
├── src/                                     # Mã nguồn chính dạng Python package
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── metrics.py
│   ├── train.py
│   ├── evaluate.py
│   └── models/
│       ├── baseline.py
│       ├── statistical.py
│       ├── deep_learning.py
│       └── hybrid.py
├── outputs/                                 # Kết quả thực nghiệm đưa vào báo cáo
│   ├── saved_models/                        # Trọng số mô hình (.pt, .pkl)
│   ├── figures/                             # Biểu đồ độ phân giải cao (300 dpi)
│   └── comparison_results.csv               # Bảng tổng hợp RMSE, MAE, MAPE
├── app.py                                   # Giao diện trực quan hóa Streamlit
├── requirements.txt                         # Danh sách thư viện cố định phiên bản
└── README.md
```

## 2. Cài đặt môi trường

```bash
# Tạo và kích hoạt môi trường ảo (khuyến nghị Python 3.10+)
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

# Cài đặt thư viện
pip install -r requirements.txt
```

## 3. Hướng dẫn vận hành

1. **Tải và kiểm tra dữ liệu gốc (VN-Index + GDP World Bank):**
   ```bash
   # Chỉ kiểm tra chất lượng dữ liệu gốc đã có (không ghi đè)
   python -m src.data_loader
   # Tải mới khi data/raw/ chưa có tệp (tệp đã tồn tại sẽ được bảo vệ, cần --overwrite nếu thực sự muốn tải lại)
   python -m src.data_loader --fetch
   ```
2. **Chạy pipeline tiền xử lý & huấn luyện:**
   ```bash
   python -m src.train
   ```
3. **Tổng hợp và xem bảng so sánh sai số (RMSE, MAE, MAPE):**
   ```bash
   python -m src.evaluate
   ```
4. **Mở giao diện trực quan hóa Streamlit:**
   ```bash
   streamlit run app.py
   ```
5. **Chạy phân tích chuyên sâu & kiểm định trên Notebook:**
   ```bash
   jupyter notebook notebooks/
   ```

## 4. Quy tắc quản lý dữ liệu

- Mọi tệp trong `data/raw/` là dữ liệu thô nguyên bản (bao gồm bộ dữ liệu World Bank GDP `API_NY.GDP.MKTP.KD.ZG_DS2_en_csv_v2_258059`), **không chỉnh sửa thủ công**.
- Quá trình chuẩn hóa (`StandardScaler` / `MinMaxScaler`) chỉ `fit` trên tập `train` và `transform` trên `val`/`test` để tránh rò rỉ dữ liệu (data leakage).

