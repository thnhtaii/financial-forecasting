"""Giao diện trực quan hóa kết quả dự báo chuỗi thời gian tài chính bằng Streamlit."""

import pandas as pd
import streamlit as st

from src.config import (
    COMPARISON_RESULTS_PATH,
    GDP_RAW_CSV_PATH,
    VNINDEX_CLEANED_PATH,
)
from src.data_loader import load_worldbank_gdp

st.set_page_config(
    page_title="Financial Forecasting Dashboard",
    layout="wide",
)

st.title("Hệ thống Trực quan hóa & Dự báo Chuỗi thời gian Tài chính")

tab_macro, tab_market, tab_models = st.tabs(
    ["Dữ liệu vĩ mô (GDP)", "Dữ liệu VN-Index", "So sánh mô hình"]
)

with tab_macro:
    st.subheader("Tăng trưởng GDP hàng năm (%) - World Bank WDI")
    if GDP_RAW_CSV_PATH.exists():
        gdp_all = load_worldbank_gdp(country_code=None)
        countries = sorted(gdp_all["Country Code"].dropna().unique().tolist())
        default_idx = countries.index("VNM") if "VNM" in countries else 0
        selected_code = st.selectbox("Chọn mã quốc gia (ISO-3):", countries, index=default_idx)

        gdp_sel = gdp_all[gdp_all["Country Code"] == selected_code].dropna(
            subset=["gdp_growth_pct"]
        )
        st.line_chart(gdp_sel.set_index("year")["gdp_growth_pct"])
        st.dataframe(gdp_sel.tail(15), use_container_width=True)
    else:
        st.warning(f"Không tìm thấy tệp dữ liệu GDP tại {GDP_RAW_CSV_PATH}.")

with tab_market:
    st.subheader("Chuỗi giá lịch sử VN-Index")
    if VNINDEX_CLEANED_PATH.exists():
        df_vn = pd.read_csv(VNINDEX_CLEANED_PATH)
        st.dataframe(df_vn.tail(20), use_container_width=True)
    else:
        st.info(
            "Chưa có dữ liệu đã xử lý `data/processed/vnindex_cleaned.csv`. "
            "Hãy tải dữ liệu từ `vnstock` và chạy `python -m src.train`."
        )

with tab_models:
    st.subheader("Bảng tổng hợp sai số (RMSE, MAE, MAPE) trên tập Test")
    if COMPARISON_RESULTS_PATH.exists():
        results_df = pd.read_csv(COMPARISON_RESULTS_PATH)
        st.dataframe(results_df, use_container_width=True)
    else:
        st.info(
            "Chưa có bảng kết quả `outputs/comparison_results.csv`. "
            "Hãy chạy thực nghiệm và tổng hợp kết quả từ `src/evaluate.py`."
        )

