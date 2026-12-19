"""Tải và nạp dữ liệu thị trường chứng khoán (vnstock) và dữ liệu vĩ mô (World Bank)."""

import importlib
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from src.config import (
    DATE_COL,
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
    overwrite: bool = False,
) -> pd.DataFrame:
    """Tải dữ liệu lịch sử VN-Index từ thư viện vnstock và lưu vào data/raw/.

    Để bảo toàn dữ liệu gốc đã commit, hàm từ chối ghi đè tệp đã tồn tại
    trừ khi truyền overwrite=True (hoặc chọn output_path khác để đối chiếu).
    """
    output_path = Path(output_path)
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"{output_path} đã tồn tại (dữ liệu gốc, không ghi đè). "
            "Dùng overwrite=True nếu thực sự cần tải lại, hoặc truyền output_path khác."
        )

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


def validate_vnindex_raw(csv_path: Path = VNINDEX_RAW_PATH, max_gap_weekdays: int = 3) -> dict:
    """Kiểm tra nhanh chất lượng tệp VN-Index gốc (chỉ đọc, không sửa dữ liệu).

    Trả về dict gồm số dòng, khoảng thời gian, số giá trị thiếu, ngày trùng,
    vi phạm ràng buộc OHLC, giá/khối lượng không dương và các khoảng trống
    có từ `max_gap_weekdays` ngày làm việc liên tiếp không có phiên (cần đối chiếu
    lịch nghỉ lễ HOSE để phân biệt nghỉ lễ với thiếu phiên).
    """
    df = pd.read_csv(csv_path)
    dates = pd.to_datetime(df[DATE_COL]).dt.tz_localize(None).dt.normalize()
    price_cols = ["open", "high", "low", "close"]

    ohlc_violations = (
        (df["high"] < df[["open", "close", "low"]].max(axis=1))
        | (df["low"] > df[["open", "close", "high"]].min(axis=1))
    )

    gaps = []
    for prev, curr in zip(dates.iloc[:-1], dates.iloc[1:]):
        missing = len(pd.bdate_range(prev, curr)) - 2
        if missing >= max_gap_weekdays:
            gaps.append((prev.date().isoformat(), curr.date().isoformat(), missing))

    return {
        "rows": len(df),
        "start": dates.min().date().isoformat(),
        "end": dates.max().date().isoformat(),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_dates": int(dates.duplicated().sum()),
        "is_sorted": bool(dates.is_monotonic_increasing),
        "weekend_rows": int((dates.dt.dayofweek >= 5).sum()),
        "ohlc_violations": int(ohlc_violations.sum()),
        "non_positive_prices": int((df[price_cols] <= 0).any(axis=1).sum()),
        "non_positive_volume": int((df["volume"] <= 0).sum()),
        "rows_per_year": dates.dt.year.value_counts().sort_index().to_dict(),
        "gaps": gaps,
    }


def _print_report() -> None:
    """In báo cáo kiểm tra dữ liệu gốc VN-Index và GDP World Bank."""
    print(f"=== VN-Index: {VNINDEX_RAW_PATH.name} ===")
    report = validate_vnindex_raw()
    for key, value in report.items():
        if key != "gaps":
            print(f"  {key}: {value}")
    print("  Khoảng trống >= 3 ngày làm việc (đối chiếu lịch nghỉ lễ):")
    for prev, curr, missing in report["gaps"]:
        print(f"    {prev} -> {curr}: {missing} ngày làm việc không có phiên")

    print(f"\n=== GDP World Bank: {GDP_RAW_CSV_PATH.name} ===")
    gdp = load_worldbank_gdp().dropna(subset=["gdp_growth_pct"])
    print(f"  Việt Nam: {len(gdp)} năm có số liệu ({gdp['year'].min()}–{gdp['year'].max()})")
    print(gdp[gdp["year"] >= 2019][["year", "gdp_growth_pct"]].to_string(index=False))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Tải và kiểm tra dữ liệu gốc của dự án.")
    parser.add_argument("--fetch", action="store_true", help="Tải dữ liệu VN-Index từ vnstock.")
    parser.add_argument("--output", type=Path, default=VNINDEX_RAW_PATH, help="Đường dẫn lưu CSV.")
    parser.add_argument("--overwrite", action="store_true", help="Cho phép ghi đè tệp đã có.")
    args = parser.parse_args()

    if args.fetch:
        data = fetch_vnindex_data(output_path=args.output, overwrite=args.overwrite)
        print(f"Đã tải {len(data)} phiên VN-Index vào {args.output}")
    _print_report()
