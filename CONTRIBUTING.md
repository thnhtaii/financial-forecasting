# Hướng dẫn GitHub, Quy ước Đặt tên & Quy tắc Dự án (`financial-forecasting`)

Tài liệu này tổng hợp **toàn bộ lệnh Git/GitHub thường dùng**, **quy ước đặt tên** và **quy tắc kỹ thuật – phối hợp bắt buộc** cho đề tài NCKH Sinh viên 2027: *"Nghiên cứu hệ thống dự báo trong lĩnh vực kinh tế tài chính"* (`https://github.com/thnhtaii/financial-forecasting.git`).

---

## 1. Thông tin chung & Phân công vùng mã nguồn

| Thành viên                     | Mã tên nhánh | Vai trò chính                                                      | Vùng làm việc trọng tâm                                                                                                                                                                        |
| :------------------------------- | :-------------: | :------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Đỗ Thanh Thành Tài** |     `tai`     | Pipeline, Deep Learning, Review PR                                   | `src/config.py`, `src/data_loader.py`, `src/preprocessing.py`, `src/metrics.py`, `src/train.py`, `src/evaluate.py`, `src/models/deep_learning.py`                                     |
| **Võ Ngọc Như Ý**      |      `y`      | EDA, Mô hình lai (Hybrid), Tối ưu tham số, Demo UI              | `notebooks/01_data_collection_eda.ipynb`, `src/models/hybrid.py`, `app.py`, `outputs/figures/`                                                                                              |
| **Nguyễn Thị Huệ**      |     `hue`     | Đặc trưng kỹ thuật, Kiểm định, Kinh tế lượng, Đánh giá | `src/features.py`, `src/models/baseline.py`, `src/models/statistical.py`, `notebooks/02_statistical_tests.ipynb`, `03_baseline_and_arima.ipynb`, `04_residual_and_error_analysis.ipynb` |

---

## 2. Các lệnh Git & GitHub dùng cho dự án này

> Toàn bộ lệnh dưới đây chạy tại thư mục gốc `financial-forecasting/` trên **Windows PowerShell** hoặc **Git Bash**.

### 2.1. Thiết lập lần đầu trên máy mới

```powershell
# Tạo môi trường ảo Python và cài đúng phiên bản thư viện
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2.2. Quy trình chuẩn mỗi khi thực hiện nhiệm vụ tuần (8 bước)

```powershell
# Bước 1: Quay về nhánh main và kéo code mới nhất của cả nhóm
git checkout main
git pull origin main

# Bước 2: Tạo nhánh riêng theo đúng quy ước (KHÔNG code trực tiếp trên main)
git checkout -b feat/y-eda-vnindex

# --- (Thực hiện viết code / chỉnh notebook / chạy kiểm thử) ---

# Bước 3: Kiểm tra những file nào đã thay đổi hoặc mới tạo
git status
git diff --stat

# Bước 4: Đưa ĐÚNG các file cần nộp vào vùng chuẩn bị (staging)
git add notebooks/01_data_collection_eda.ipynb outputs/figures/eda_vnindex_price_300dpi.png

# Bước 5: Tạo commit với mô tả ngắn gọn, rõ mục tiêu
git commit -m "eda: bo sung thong ke mo ta va bieu do gia dong cua VN-Index"

# Bước 6: Đẩy nhánh lên GitHub
git push -u origin feat/y-eda-vnindex
```

- **Bước 7 (trên trình duyệt GitHub):** Vào trang repo → bấm **Compare & pull request** → chọn đích là `main` → ghi rõ đã làm gì & kết quả chạy thử → gán **Reviewer** là `tai`→ tạo **Pull Request (PR)**.
- **Bước 8 (sau khi PR đã được merge vào `main`):** Dọn nhánh cũ cho gọn:

```powershell
git checkout main
git pull origin main
git branch -d feat/y-eda-vnindex
git fetch --prune
```

### 2.3. Cập nhật code mới từ `main` vào nhánh đang làm & xử lý xung đột (Conflict)

Khi đang làm trên nhánh riêng mà nhánh `main` đã có cập nhật mới từ thành viên khác:

```powershell
# Đảm bảo đang đứng ở nhánh của mình (vd: feat/hue-arima-tests)
git fetch origin
git merge origin/main
```

Nếu Git báo `CONFLICT` ở một file:

1. Mở file đó trong VS Code, tìm các khối `<<<<<<< HEAD` … `=======` … `>>>>>>> origin/main`.
2. Giữ lại phần code đúng (trao đổi nhanh với thành viên liên quan nếu sửa chung 1 hàm), xóa sạch các dòng đánh dấu conflict.
3. Chạy lại code/notebook kiểm tra không lỗi, rồi hoàn tất merge:

```powershell
git add <file_da_giai_quyet_conflict>
git commit -m "chore: merge main va giai quyet conflict"
git push
```

### 2.4. Các lệnh xử lý sự cố thường gặp

```powershell
# Bỏ một file vừa lỡ 'git add' (chưa commit) ra khỏi staging
git restore --staged <duong_dan_file>

# Hoàn tác toàn bộ chỉnh sửa chưa commit của 1 file về bản gần nhất (CẨN THẬN: mất sửa đổi chưa lưu)
git restore <duong_dan_file>

# Sửa lại nội dung lời nhắn của commit cuối cùng (CHỈ dùng khi CHƯA push)
git commit --amend -m "cap nhat mo ta so phien NaN khoi tao"

# Cất tạm công việc đang làm dở để chuyển sang nhánh khác gấp
git stash push -m "tam cat notebook dang chay do"
# ... (làm việc khác) ...
git stash pop

# Xem lịch sử commit dạng cây trực quan
git log --oneline --graph --decorate -n 15

# Xem danh sách tất cả nhánh (local + remote)
git branch -a
```

### 2.5. Lệnh gắn Tag đóng băng mốc nghiệm thu (Chủ nhiệm thực hiện)

Theo `ROADMAP.md`, dự án có **4 mốc đóng băng chính thức** trên nhánh `main`:

| Tag              | Thời điểm | Ý nghĩa mốc đóng băng                                                                         |
| :--------------- | :----------: | :-------------------------------------------------------------------------------------------------- |
| `v1.0-data`    |   Tuần 11   | Đóng băng bộ dữ liệu chuẩn (`data/processed/`) & Sliding Window                            |
| `v2.0-models`  |   Tuần 28   | Nghiệm thu trọn bộ mã nguồn 3 nhóm mô hình (`src/models/`, `metrics.py`, `train.py`)  |
| `v3.0-results` |   Tuần 36   | Đóng băng bảng kết quả chính thức (`outputs/comparison_results.csv`) & biểu đồ 300 DPI |
| `v4.0-release` |   Tuần 38   | Đóng gói hoàn chỉnh mã nguồn mở & giao diện `app.py` phục vụ bảo vệ                  |

```powershell
git checkout main
git pull origin main
git tag -a v1.0-data -m "Dong bang bo du lieu chuan VN-Index va pipeline Giai doan 1"
git push origin v1.0-data

# Xem toàn bộ tag đã tạo
git tag -l
```

### 2.6. Danh mục NÊN commit và TUYỆT ĐỐI KHÔNG commit

| NÊN commit lên GitHub                                                                                               | TUYỆT ĐỐI KHÔNG commit lên GitHub                                                                       |
| :-------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------- |
| Toàn bộ mã nguồn trong `src/` và `app.py`                                                                    | Tệp `.env` chứa API key `vnstock` hoặc mật khẩu                                                     |
| Các notebook sạch trong `notebooks/`                                                                              | Môi trường ảo `.venv/`, `venv/`, `ENV/`                                                            |
| `requirements.txt`, `.gitignore`, `README.md`, `ROADMAP.md`, `CONTRIBUTING.md`                              | Thư mục cache `__pycache__/`, `*.pyc`, `.ipynb_checkpoints/`                                         |
| Dữ liệu gốc chuẩn nhỏ trong `data/raw/` (`vnindex_daily_2020_2026.csv`, CSV GDP World Bank)                  | Cấu hình IDE cá nhân (`.vscode/`, `.idea/`) và file rác OS (`.DS_Store`, `Thumbs.db`)          |
| Bảng kết quả chốt `outputs/comparison_results.csv` và các biểu đồ chốt 300 DPI trong `outputs/figures/` | Tệp tạm Word (`~$*.docx`), file nháp/rác, log thử nghiệm dung lượng lớn                           |
| Các tệp `.gitkeep` để giữ cấu trúc thư mục rỗng                                                           | Trọng số mô hình thử nghiệm nặng (`.pt`/`.pkl` nháp); chỉ lưu checkpoint chốt khi cần thiết |

> **Lưu ý về tài liệu Word/PDF (`.docx`, `.pdf`):** Kho GitHub ưu tiên quản lý **mã nguồn, cấu hình, dữ liệu chuẩn và kết quả thực nghiệm**. Các tệp báo cáo tiến độ tuần, bài báo PDF tham khảo và tệp Zotero (`.rdf`/`.bib`) lưu tập trung trên **Google Drive `BaoCao_NCKH`**, không đẩy rải rác bản nháp `.docx` lên repo.

---

## 3. Quy ước đặt tên

### 3.1. Đặt tên nhánh Git

Cấu trúc bắt buộc: **`<loại>/<mã-thành-viên>-<mô-tả-ngắn>`** (chữ thường không dấu, nối bằng dấu gạch ngang `-`).

| Tiền tố `<loại>` | Khi nào dùng                                                           | Ví dụ chuẩn cho nhóm                                                 |
| :-------------------- | :----------------------------------------------------------------------- | :----------------------------------------------------------------------- |
| `feat/`             | Thêm tính năng, mô hình, notebook hoặc biểu đồ mới             | `feat/tai-tcn-model`, `feat/y-hybrid-arch`, `feat/hue-arima-tests` |
| `fix/`              | Sửa lỗi code, sửa công thức, sửa lỗi data leakage                 | `fix/tai-inverse-transform`, `fix/hue-roc-formula`                   |
| `docs/`             | Cập nhật `README.md`, `ROADMAP.md`, `CONTRIBUTING.md`, docstring | `docs/y-update-readme-demo`                                            |
| `refactor/`         | Tối ưu/dọn code không thay đổi kết quả đầu ra                  | `refactor/tai-clean-train-pipeline`                                    |
| `exp/`              | Thử nghiệm siêu tham số, ablation study trong notebook               | `exp/y-gridsearch-hybrid`                                              |

### 3.2. Đặt tên Commit Message

Cấu trúc khuyến nghị: **`<type>(<scope>): <mô tả ngắn gọn hành động>`** (tối đa ~72 ký tự, rõ ý, 1 commit chỉ phục vụ 1 mục tiêu).

- **Các `<type>` chuẩn:** `feat`, `fix`, `docs`, `refactor`, `exp`, `chore`, `test`.
- **Các `<scope>` chuẩn theo dự án:** `config`, `data`, `preprocess`, `features`, `eda`, `stat`, `baseline`, `arima`, `dl`, `hybrid`, `train`, `eval`, `app`, `docs`.
- **Ví dụ tốt:**
  - `feat(data): tai du lieu goc VN-Index 2020-2026 qua vnstock DNSE`
  - `feat(features): cai dat log_return, rsi_14, macd va momentum_10`
  - `fix(hybrid): chong look-ahead bias khi tinh phan du ARIMA rolling`
  - `docs(readme): bo sung huong dan chay streamlit app.py`
- **Tránh đặt kiểu:** `update`, `fix bug`, `done`, `asdf`, `sua lai`.

### 3.3. Đặt tên tệp dữ liệu, notebook và kết quả đầu ra

1. **Tệp dữ liệu (`data/` — đồng bộ với `src/config.py`):**
   - `data/raw/`: `vnindex_daily_2020_2026.csv`, `sector_stocks_raw.parquet`, `API_NY.GDP.MKTP.KD.ZG_DS2_en_csv_v2_258059/`
   - `data/processed/`: `vnindex_cleaned.csv`, `vnindex_features.parquet`, `train.parquet`, `val.parquet`, `test.parquet`
2. **Notebook (`notebooks/`):** định dạng `NN_mo_ta_ngan.ipynb` (chữ thường, gạch dưới `snake_case`):
   - `01_data_collection_eda.ipynb`
   - `02_statistical_tests.ipynb`
   - `03_baseline_and_arima.ipynb`
   - `04_residual_and_error_analysis.ipynb`
3. **Trọng số mô hình (`outputs/saved_models/`):** `<ten_mo_hinh>_<cau_hinh>.<pkl|pt>`
   - Thống kê (`.pkl`): `arima_111.pkl`, `sarima_111_0005.pkl`, `var_lag3.pkl`
   - Học sâu / Lai (`.pt`): `lstm_w20_h64_l2.pt`, `gru_w20_h64_l2.pt`, `tcn_w20_k3.pt`, `hybrid_arima_lstm_w20.pt`
4. **Biểu đồ xuất báo cáo (`outputs/figures/`):** `<nhom>_<noi_dung>_300dpi.png`
   - Ví dụ: `eda_vnindex_price_volume_300dpi.png`, `eda_return_distribution_300dpi.png`, `stat_acf_pacf_300dpi.png`, `eval_actual_vs_pred_test_300dpi.png`, `eval_residual_qq_300dpi.png`
5. **Bảng kết quả so sánh:** cố định tên `outputs/comparison_results.csv` với các cột chuẩn từ `src/metrics.py`: `Model`, `RMSE`, `MAE`, `MAPE (%)`.

### 3.4. Quy ước đặt tên trong mã nguồn Python (`src/`)

Tuân thủ **PEP 8** và khớp với cấu trúc hiện có trong `src/`:

| Thành phần                             | Quy ước            | Ví dụ thực tế trong dự án                                                                                                                             |
| :--------------------------------------- | :------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Tên file module, hàm, biến            | `snake_case`       | `data_loader.py`, `chronological_split()`, `create_sliding_windows()`                                                                                 |
| Hằng số cấu hình (`src/config.py`) | `UPPER_SNAKE_CASE` | `SYMBOL`, `TRAIN_RATIO`, `WINDOW_SIZE`, `FORECAST_HORIZON`, `RANDOM_SEED`, `FIGURE_DPI`                                                         |
| Tên lớp mô hình (`src/models/`)    | `PascalCase`       | `NaivePersistenceModel`, `ARIMAModel`, `SARIMAModel`, `VARModel`, `LSTMForecaster`, `GRUForecaster`, `TCNForecaster`, `HybridLinearNNModel` |
| Hàm/lớp nội bộ (private)             | `_ten_ham`         | `_load_vnstock_module()`, `_TemporalBlock`, `_build_residual_windows()`                                                                               |
| Tên cột DataFrame chuẩn               | `snake_case`       | `time`, `close`, `log_return`, `rsi_14`, `macd`, `macd_signal`, `macd_diff`, `momentum_10`                                                  |

---

## 4. Các quy tắc bắt buộc của dự án

### 4.1. Quy tắc quản lý Git & Chất lượng mã nguồn

1. **Không push trực tiếp lên `main`:** Mọi thay đổi (kể cả sửa nhỏ) đều đi qua nhánh riêng và **Pull Request** để ít nhất 1 thành viên khác (mặc định là Chủ nhiệm) kiểm tra.
2. **Tách biệt bản nháp và mã nguồn chính:** Mọi khám phá, thử nghiệm chạy trong `notebooks/`; chỉ đưa hàm/lớp đã kiểm chứng vào `src/` khi sạch lỗi và có docstring + type hints rõ ràng.
3. **Tập trung tham số tại `src/config.py`:** Tuyệt đối **không hardcode** đường dẫn máy cá nhân (như `D:\ky1_nam3\...`), mốc ngày, tỷ lệ `70/20/10`, `WINDOW_SIZE = 20`, hay `seed = 42` rải rác trong nhiều file — luôn `import` từ `src.config`.
4. **Khóa phiên bản thư viện:** Mọi thư viện mới cài thêm bắt buộc phải ghi rõ phiên bản vào `requirements.txt` (không để tình trạng *"máy mình chạy được, máy bạn lỗi"*).
5. **Chạy module từ thư mục gốc:** Luôn chạy bằng `python -m src.train`, `python -m src.evaluate`, `streamlit run app.py` tại thư mục gốc `financial-forecasting/` để tránh lỗi `ModuleNotFoundError: No module named 'src'`.

### 4.2. Quy tắc Dữ liệu & Chống rò rỉ dữ liệu (Data Leakage)

1. **Bảo toàn tuyệt đối dữ liệu thô (`data/raw/`):** Không chỉnh sửa thủ công bất kỳ tệp nào trong `data/raw/`. Mọi thao tác làm sạch chỉ ghi ra `data/processed/`.
2. **Chia tập tuần tự theo trục thời gian (`70:20:10`):** Dùng `chronological_split()` — **tuyệt đối không xáo trộn (`shuffle=False`)** để không dùng dữ liệu tương lai dự báo quá khứ.
3. **Chuẩn hóa không rò rỉ (`fit_transform_scalers`):** Mọi `StandardScaler` / `MinMaxScaler` **chỉ được `fit` trên tập `train.parquet`**, sau đó mới `transform` sang `val.parquet` và `test.parquet`.
4. **Cửa sổ trượt sạch ranh giới:** `create_sliding_windows()` (`WINDOW_SIZE = 20`, `HORIZON = 1`) áp dụng sau khi chia tập/scale chuẩn; kiểm tra chặt shape đầu vào `(N, 20, F)` và nhãn `(N,)` tránh lỗi lệch 1 bước thời gian (*off-by-one*).
5. **Chống Look-ahead Bias trong Mô hình lai (`src/models/hybrid.py`):** Phần dư của ARIMA/VAR đưa vào mạng nơ-ron phải được tính đúng theo thứ tự thời gian (không ước lượng tham số tuyến tính trên cả tập Test).
6. **Nghịch đảo chuẩn hóa trước khi chấm điểm:** Trước khi tính `RMSE`, `MAE`, `MAPE` bằng `src/metrics.py`, dự báo `y_pred` bắt buộc phải gọi `inverse_transform` về **thang điểm VN-Index gốc** để so sánh công bằng giữa Baseline, ARIMA/SARIMA/VAR, Deep Learning và Hybrid.

### 4.3. Quy tắc Thực nghiệm, Tái lập & Trực quan hóa

1. **Cố định hạt giống ngẫu nhiên:** Mọi script/notebook huấn luyện phải gọi `set_seed(RANDOM_SEED)` (`RANDOM_SEED = 42`) cho `random`, `numpy`, và `torch`.
2. **Đánh giá công bằng trên 1 thước đo & 1 tập Test:** Tất cả mô hình dùng chung `evaluate_predictions()` trong `src/metrics.py` trên cùng tập `test.parquet` và lưu tổng hợp vào `outputs/comparison_results.csv`.
3. **Chuẩn biểu đồ báo cáo:** Mọi hình ảnh dùng cho Báo cáo tổng kết và bài báo khoa học phải xuất ở độ phân giải **`FIGURE_DPI = 300` DPI**, nhãn trục rõ đơn vị, tiêu đề và chú giải dễ đọc.
4. **Notebook gọn sạch trước khi commit:** Trước khi push `.ipynb`, chạy **Restart Kernel & Run All Cells** để bảo đảm notebook chạy tuần tự từ trên xuống dưới không lỗi, không để cell nháp thừa.
5. **Bảo mật thông tin nhạy cảm:** API key `vnstock` lưu trong `.env` cục bộ (đã nằm trong `.gitignore`), tuyệt đối không dán trực tiếp key vào code hoặc notebook.

### 4.4. Quy tắc Phối hợp nhóm & Chuẩn học thuật

1. **Họp ngắn định kỳ (30 phút – tối Chủ nhật hằng tuần):** Mỗi thành viên báo cáo 3 ý: *(1) Tuần qua đã xong gì? (2) Tuần tới làm gì? (3) Đang vướng chỗ nào?* Chủ nhiệm cập nhật tiến độ vào GitHub Issues / Projects.
2. **Nhất quán giữa Code và Báo cáo:** Mọi công thức trong báo cáo Word (ví dụ `ROC(10)` cho cột `momentum_10`, số phiên `NaN` khởi tạo, siêu tham số mô hình) và số liệu trong bảng/slide phải **khớp 100%** với mã nguồn `src/` và `outputs/comparison_results.csv`.
3. **Chuẩn trích dẫn học thuật:** Toàn bộ tài liệu tổng quan và báo cáo sử dụng thống nhất chuẩn trích dẫn **IEEE** khớp với mã số trong `BM01. Thuyết minh đề tài NCKH SV năm 2027.docx`.
