"""Tải và nạp dữ liệu thị trường chứng khoán (vnstock) và dữ liệu vĩ mô (World Bank)."""

import importlib
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from src.config import (
    END_DATE,
    GDP_RAW_CSV_PATH,
    SECTOR_STOCKS_RAW_PATH,
    SECTOR_SYMBOLS,
    SOURCE,
    START_DATE,
    SYMBOL,
    VNINDEX_RAW_PATH,
)


def _load_vnstock_module():
    """Nạp động gói vnstock để tránh lỗi import khi chưa cài đặt."""
    try:
        return importlib.import_module("vnstock")
    except ImportError as exc:
        raise ImportError(
            "Chưa cài đặt 'vnstock'. Hãy cài từ kho chính thức Vnstock:\n"
            'pip install -U --extra-index-url https://vnstocks.com/api/packages "vnstock>=6.0.0,<7" "vnstock-oapi>=0.1.0,<1"'
        ) from exc


def _fetch_history_via_vnstock(
    symbol: str,
    start_date: str,
    end_date: str,
    source: str,
    is_index: bool = False,
) -> pd.DataFrame:
    """Tải dữ liệu lịch sử OHLCV tương thích cả vnstock 6.x (Market API) và 3.x."""
    vnstock_mod = _load_vnstock_module()

    # vnstock >= 6.0 (dùng Market API; các nguồn hỗ trợ: dnse, tcbs, ssi, fhsc)
    if hasattr(vnstock_mod, "Market"):
        market = vnstock_mod.Market(source=source)
        asset = market.index(symbol) if is_index else market.equity(symbol)
        return asset.history(start=start_date, end=end_date, interval="1D")

    # Tương thích ngược với vnstock 3.x
    if hasattr(vnstock_mod, "Vnstock"):
        stock = vnstock_mod.Vnstock().stock(symbol=symbol, source=source)
        return stock.quote.history(start=start_date, end=end_date, interval="1D")

    raise RuntimeError("Phiên bản vnstock hiện tại không hỗ trợ Market API hoặc Vnstock API.")


def fetch_vnindex_data(
    symbol: str = SYMBOL,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    output_path: Path = VNINDEX_RAW_PATH,
    source: str = SOURCE,
) -> pd.DataFrame:
    """Tải dữ liệu lịch sử VN-Index từ thư viện vnstock và lưu vào data/raw/."""
    df = _fetch_history_via_vnstock(
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        source=source,
        is_index=True,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def fetch_sector_stocks(
    symbols: Iterable[str] = SECTOR_SYMBOLS,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    output_path: Path = SECTOR_STOCKS_RAW_PATH,
    source: str = SOURCE,
) -> pd.DataFrame:
    """Tải dữ liệu rổ cổ phiếu ngành phục vụ thử nghiệm đa biến và lưu dạng Parquet."""
    frames = []
    for sym in symbols:
        df = _fetch_history_via_vnstock(
            symbol=sym,
            start_date=start_date,
            end_date=end_date,
            source=source,
            is_index=False,
        )
        df["symbol"] = sym
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(output_path, index=False)
    return combined


def load_worldbank_gdp(
    csv_path: Path = GDP_RAW_CSV_PATH,
    country_code: Optional[str] = "VNM",
) -> pd.DataFrame:
    """Đọc dữ liệu tăng trưởng GDP (annual %) từ file gốc World Bank WDI.

    Args:
        csv_path: Đường dẫn tới file CSV gốc trong data/raw/.
        country_code: Mã quốc gia ISO-3 (vd: 'VNM'). Nếu None, trả về toàn bộ bảng dài.

    Returns:
        DataFrame dạng long với các cột ['Country Name', 'Country Code', 'year', 'gdp_growth_pct'].
    """
    raw_df = pd.read_csv(csv_path, skiprows=4)
    year_cols = [c for c in raw_df.columns if c.isdigit()]

    long_df = raw_df.melt(
        id_vars=["Country Name", "Country Code", "Indicator Name", "Indicator Code"],
        value_vars=year_cols,
        var_name="year",
        value_name="gdp_growth_pct",
    )
    long_df["year"] = long_df["year"].astype(int)
    long_df["gdp_growth_pct"] = pd.to_numeric(long_df["gdp_growth_pct"], errors="coerce")

    if country_code is not None:
        long_df = long_df[long_df["Country Code"] == country_code].copy()

    return long_df.sort_values(["Country Code", "year"]).reset_index(drop=True)
