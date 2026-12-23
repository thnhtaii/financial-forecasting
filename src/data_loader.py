"""Tải và nạp dữ liệu thị trường chứng khoán (vnstock), liên thị trường quốc tế (yfinance) và vĩ mô (World Bank)."""

import importlib
import time
from pathlib import Path
from typing import Dict, Iterable, Optional

import pandas as pd

from src.config import (
    DATE_COL,
    END_DATE,
    GDP_RAW_CSV_PATH,
    GLOBAL_MARKET_RAW_PATH,
    GLOBAL_START_DATE,
    GLOBAL_TICKERS,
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


def _fetch_yahoo_chart_close(
    ticker: str,
    start_date: str,
    end_date: str,
    timeout: int = 15,
) -> pd.Series:
    """Tải chuỗi giá đóng cửa hàng ngày từ Yahoo Finance Chart API v8."""
    import json
    import urllib.parse
    import urllib.request

    period1 = int(pd.Timestamp(start_date, tz="UTC").timestamp())
    # Cộng thêm 1 ngày để bao gồm cả ngày end_date
    period2 = int((pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1)).timestamp())
    encoded_ticker = urllib.parse.quote(ticker, safe="")
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded_ticker}"
        f"?period1={period1}&period2={period2}&interval=1d&events=history"
    )
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
            )
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    chart = payload.get("chart", {})
    if chart.get("error"):
        raise RuntimeError(f"Yahoo API error for {ticker}: {chart['error']}")

    results = chart.get("result") or []
    if not results:
        return pd.Series(dtype=float)

    res = results[0]
    timestamps = res.get("timestamp") or []
    quote = (res.get("indicators", {}).get("quote") or [{}])[0]
    closes = quote.get("close") or []
    if not timestamps or not closes:
        return pd.Series(dtype=float)

    dates = pd.to_datetime(timestamps, unit="s", utc=True).tz_localize(None).normalize()
    series = pd.Series(closes, index=dates, dtype=float).dropna()
    return series[~series.index.duplicated(keep="last")]


def fetch_global_market_data(
    tickers: Dict[str, str] = GLOBAL_TICKERS,
    start_date: str = GLOBAL_START_DATE,
    end_date: str = END_DATE,
    output_path: Path = GLOBAL_MARKET_RAW_PATH,
    overwrite: bool = False,
    max_retries: int = 3,
    timeout: int = 15,
) -> pd.DataFrame:
    """Tải giá đóng cửa hàng ngày của các yếu tố liên thị trường quốc tế từ Yahoo Finance.

    Hỗ trợ tự động thử lại (retry) khi mạng chập chờn và bảo vệ tệp gốc đã có
    trong data/raw/ trừ khi truyền overwrite=True.
    """
    output_path = Path(output_path)
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"{output_path} đã tồn tại (dữ liệu gốc, không ghi đè). "
            "Dùng overwrite=True nếu thực sự cần tải lại."
        )

    series_dict = {}
    for col_name, ticker in tickers.items():
        close = pd.Series(dtype=float)
        for attempt in range(1, max_retries + 1):
            try:
                close = _fetch_yahoo_chart_close(
                    ticker=ticker,
                    start_date=start_date,
                    end_date=end_date,
                    timeout=timeout,
                )
            except Exception as exc:
                print(f"  [{col_name}] Lần thử {attempt}/{max_retries} lỗi: {exc}")
                close = pd.Series(dtype=float)

            if not close.empty:
                break
            if attempt < max_retries:
                time.sleep(1.0 * attempt)

        if close.empty:
            print(f"[Cảnh báo] Không tải được dữ liệu cho {col_name} ({ticker}) sau {max_retries} lần thử.")
            continue

        close.name = col_name
        series_dict[col_name] = close
        print(f"  [OK] {col_name:10s} ({ticker:8s}): {len(close)} phiên", flush=True)
        time.sleep(0.3)

    if not series_dict:
        raise RuntimeError("Không tải được bất kỳ mã quốc tế nào từ Yahoo Finance.")

    combined = pd.DataFrame(series_dict).sort_index()
    combined.index.name = "date"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path)
    return combined


def fetch_sector_stocks(
    symbols: Iterable[str] = SECTOR_SYMBOLS,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    output_path: Path = SECTOR_STOCKS_RAW_PATH,
    source: str = SOURCE,
    overwrite: bool = False,
    pause_seconds: float = 0.5,
) -> pd.DataFrame:
    """Tải dữ liệu rổ cổ phiếu ngành phục vụ thử nghiệm đa biến và lưu dạng Parquet."""
    output_path = Path(output_path)
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"{output_path} đã tồn tại (dữ liệu gốc, không ghi đè). "
            "Dùng overwrite=True nếu thực sự cần tải lại."
        )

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
        if pause_seconds > 0:
            time.sleep(pause_seconds)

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


def validate_global_market_raw(csv_path: Path = GLOBAL_MARKET_RAW_PATH) -> dict:
    """Kiểm tra nhanh chất lượng tệp dữ liệu liên thị trường quốc tế."""
    df = pd.read_csv(csv_path, parse_dates=["date"])
    value_cols = [c for c in df.columns if c != "date"]
    return {
        "rows": len(df),
        "columns": value_cols,
        "start": df["date"].min().date().isoformat(),
        "end": df["date"].max().date().isoformat(),
        "missing_per_col": {c: int(df[c].isna().sum()) for c in value_cols},
        "non_positive_per_col": {
            c: int((df[c].dropna() <= 0).sum()) for c in value_cols
        },
    }


def validate_sector_stocks_raw(parquet_path: Path = SECTOR_STOCKS_RAW_PATH) -> dict:
    """Kiểm tra nhanh chất lượng tệp dữ liệu rổ cổ phiếu ngành."""
    df = pd.read_parquet(parquet_path)
    dates = pd.to_datetime(df[DATE_COL]).dt.tz_localize(None).dt.normalize()
    return {
        "rows": len(df),
        "symbols": sorted(df["symbol"].unique().tolist()),
        "rows_per_symbol": df["symbol"].value_counts().sort_index().to_dict(),
        "start": dates.min().date().isoformat(),
        "end": dates.max().date().isoformat(),
        "missing_values": int(df.isna().sum().sum()),
    }


def _print_report() -> None:
    """In báo cáo kiểm tra dữ liệu gốc VN-Index, Quốc tế, Cổ phiếu ngành và GDP World Bank."""
    print(f"=== VN-Index: {VNINDEX_RAW_PATH.name} ===")
    report = validate_vnindex_raw()
    for key, value in report.items():
        if key != "gaps":
            print(f"  {key}: {value}")
    print("  Khoảng trống >= 3 ngày làm việc (đối chiếu lịch nghỉ lễ):")
    for prev, curr, missing in report["gaps"]:
        print(f"    {prev} -> {curr}: {missing} ngày làm việc không có phiên")

    if GLOBAL_MARKET_RAW_PATH.exists():
        print(f"\n=== Liên thị trường quốc tế: {GLOBAL_MARKET_RAW_PATH.name} ===")
        g_rep = validate_global_market_raw()
        for key, value in g_rep.items():
            print(f"  {key}: {value}")

    if SECTOR_STOCKS_RAW_PATH.exists():
        print(f"\n=== Rổ cổ phiếu ngành: {SECTOR_STOCKS_RAW_PATH.name} ===")
        s_rep = validate_sector_stocks_raw()
        for key, value in s_rep.items():
            print(f"  {key}: {value}")

    print(f"\n=== GDP World Bank: {GDP_RAW_CSV_PATH.name} ===")
    gdp = load_worldbank_gdp().dropna(subset=["gdp_growth_pct"])
    print(f"  Việt Nam: {len(gdp)} năm có số liệu ({gdp['year'].min()}–{gdp['year'].max()})")
    print(gdp[gdp["year"] >= 2019][["year", "gdp_growth_pct"]].to_string(index=False))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Tải và kiểm tra dữ liệu gốc của dự án.")
    parser.add_argument("--fetch", action="store_true", help="Tải dữ liệu VN-Index từ vnstock.")
    parser.add_argument("--fetch-global", action="store_true", help="Tải dữ liệu liên thị trường quốc tế từ yfinance.")
    parser.add_argument("--fetch-sectors", action="store_true", help="Tải dữ liệu rổ cổ phiếu ngành từ vnstock.")
    parser.add_argument("--output", type=Path, default=VNINDEX_RAW_PATH, help="Đường dẫn lưu CSV VN-Index.")
    parser.add_argument("--overwrite", action="store_true", help="Cho phép ghi đè tệp đã có.")
    args = parser.parse_args()

    if args.fetch:
        data = fetch_vnindex_data(output_path=args.output, overwrite=args.overwrite)
        print(f"Đã tải {len(data)} phiên VN-Index vào {args.output}")
    if args.fetch_global:
        g_data = fetch_global_market_data(overwrite=args.overwrite)
        print(f"Đã tải {len(g_data)} ngày dữ liệu quốc tế ({g_data.shape[1]} biến) vào {GLOBAL_MARKET_RAW_PATH}")
    if args.fetch_sectors:
        s_data = fetch_sector_stocks(overwrite=args.overwrite)
        print(f"Đã tải {len(s_data)} dòng dữ liệu cổ phiếu ngành vào {SECTOR_STOCKS_RAW_PATH}")
    _print_report()
