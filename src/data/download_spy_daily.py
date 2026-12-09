"""Download raw daily SPY and ^VIX data from Yahoo Finance via yfinance."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf

DEFAULT_TICKER = "SPY"
DEFAULT_START_DATE = "2016-01-01"
DEFAULT_OUTPUT_PATH = Path("data/raw/spy_daily_raw.csv")
DEFAULT_VIX_TICKER = "^VIX"
DEFAULT_VIX_OUTPUT_PATH = Path("data/raw/vix_daily_raw.csv")
REQUIRED_OHLCV_COLUMNS = ("Open", "High", "Low", "Close", "Volume")


def compute_exclusive_end(inclusive_end: date) -> str:
    """Convert an inclusive end date to yfinance's exclusive end date string."""
    return (inclusive_end + timedelta(days=1)).isoformat()


def normalize_raw_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten MultiIndex columns if present and standardize the Date column."""
    if df is None or df.empty:
        raise ValueError("Downloaded DataFrame is empty; no market data returned.")

    cleaned = df.copy()
    if isinstance(cleaned.columns, pd.MultiIndex):
        cleaned.columns = cleaned.columns.get_level_values(0)

    cleaned = cleaned.reset_index()
    if "Date" not in cleaned.columns and "index" in cleaned.columns:
        cleaned = cleaned.rename(columns={"index": "Date"})
    if "Date" not in cleaned.columns:
        raise ValueError(f"Expected 'Date' column in downloaded data, got {list(cleaned.columns)}")

    cleaned["Date"] = pd.to_datetime(cleaned["Date"]).dt.strftime("%Y-%m-%d")
    cleaned = cleaned.sort_values("Date", kind="mergesort").reset_index(drop=True)
    return cleaned


def validate_raw_ohlcv(df: pd.DataFrame) -> dict[str, Any]:
    """Validate basic integrity of raw daily OHLCV data and return summary stats."""
    missing_cols = [col for col in REQUIRED_OHLCV_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required OHLCV columns: {missing_cols}")

    if df.empty:
        raise ValueError("OHLCV DataFrame is empty.")
    if not df["Date"].is_monotonic_increasing:
        raise ValueError("Dates are not sorted in ascending order.")
    if df["Date"].duplicated().any():
        dup_count = int(df["Date"].duplicated().sum())
        raise ValueError(f"Found {dup_count} duplicate dates in raw data.")

    null_counts = {col: int(df[col].isna().sum()) for col in REQUIRED_OHLCV_COLUMNS}
    if any(count > 0 for count in null_counts.values()):
        raise ValueError(f"Found null values in OHLCV columns: {null_counts}")

    price_cols = ["Open", "High", "Low", "Close"]
    if (df[price_cols] <= 0).any().any():
        raise ValueError("Found non-positive prices in OHLCV data.")
    if (df["Volume"] < 0).any():
        raise ValueError("Found negative volume in OHLCV data.")

    ohlc_valid = (
        (df["Low"] <= df["Open"])
        & (df["Low"] <= df["Close"])
        & (df["Open"] <= df["High"])
        & (df["Close"] <= df["High"])
    )
    if not ohlc_valid.all():
        invalid_dates = df.loc[~ohlc_valid, "Date"].tolist()[:5]
        raise ValueError(f"OHLC consistency check failed on dates (first 5): {invalid_dates}")

    return {
        "row_count": int(len(df)),
        "first_date": str(df["Date"].iloc[0]),
        "last_date": str(df["Date"].iloc[-1]),
        "columns": list(df.columns),
        "checks_passed": True,
    }


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_spy_raw(
    start_date: str = DEFAULT_START_DATE,
    inclusive_end_date: date | None = None,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    ticker: str = DEFAULT_TICKER,
) -> tuple[Path, Path, dict[str, Any]]:
    """Download daily raw OHLCV + corporate actions for SPY and save as CSV + metadata."""
    end_inclusive = inclusive_end_date or date.today()
    end_exclusive = compute_exclusive_end(end_inclusive)

    yf_params: dict[str, Any] = {
        "tickers": ticker,
        "start": start_date,
        "end": end_exclusive,
        "interval": "1d",
        "auto_adjust": False,
        "actions": True,
        "multi_level_index": False,
        "progress": False,
    }

    raw_df = yf.download(**yf_params)
    cleaned_df = normalize_raw_dataframe(raw_df)
    summary = validate_raw_ohlcv(cleaned_df)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(output_path, index=False)

    metadata_path = output_path.with_suffix(".metadata.json")
    metadata: dict[str, Any] = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "ticker": ticker,
        "start_date_inclusive": start_date,
        "end_date_inclusive_requested": end_inclusive.isoformat(),
        "end_date_exclusive_yfinance": end_exclusive,
        "yfinance_params": yf_params,
        "package_versions": {
            "yfinance": getattr(yf, "__version__", "unknown"),
            "pandas": getattr(pd, "__version__", "unknown"),
        },
        "csv_path": str(output_path),
        "csv_sha256": compute_sha256(output_path),
        **summary,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return output_path, metadata_path, metadata


def download_vix_raw(
    start_date: str = DEFAULT_START_DATE,
    inclusive_end_date: date | None = None,
    output_path: Path = DEFAULT_VIX_OUTPUT_PATH,
    ticker: str = DEFAULT_VIX_TICKER,
) -> tuple[Path, Path, dict[str, Any]]:
    """Download daily raw ^VIX OHLCV data and save as CSV + metadata under data/raw/."""
    return download_spy_raw(
        start_date=start_date,
        inclusive_end_date=inclusive_end_date,
        output_path=output_path,
        ticker=ticker,
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for SPY and ^VIX raw data download."""
    parser = argparse.ArgumentParser(
        description="Download raw daily SPY (and optionally ^VIX) data from Yahoo Finance into CSV."
    )
    parser.add_argument(
        "--ticker",
        default=DEFAULT_TICKER,
        help=f"Ticker symbol to download (default: {DEFAULT_TICKER}).",
    )
    parser.add_argument(
        "--start",
        default=DEFAULT_START_DATE,
        help=f"Inclusive start date in YYYY-MM-DD format (default: {DEFAULT_START_DATE}).",
    )
    parser.add_argument(
        "--end",
        default=None,
        help="Inclusive end date in YYYY-MM-DD format (default: today).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--vix-only",
        action="store_true",
        help=f"Download only {DEFAULT_VIX_TICKER} into {DEFAULT_VIX_OUTPUT_PATH}.",
    )
    parser.add_argument(
        "--with-vix",
        action="store_true",
        help=f"Also download {DEFAULT_VIX_TICKER} into --vix-output.",
    )
    parser.add_argument(
        "--vix-output",
        type=Path,
        default=DEFAULT_VIX_OUTPUT_PATH,
        help=f"Output CSV path for ^VIX (default: {DEFAULT_VIX_OUTPUT_PATH}).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    inclusive_end = date.fromisoformat(args.end) if args.end else date.today()

    if not args.vix_only:
        csv_path, meta_path, metadata = download_spy_raw(
            start_date=args.start,
            inclusive_end_date=inclusive_end,
            output_path=args.output,
            ticker=args.ticker,
        )
        print(f"Saved raw CSV: {csv_path}")
        print(f"Saved metadata: {meta_path}")
        print(
            f"Rows: {metadata['row_count']} | Range: {metadata['first_date']} -> {metadata['last_date']} | "
            f"SHA256: {metadata['csv_sha256'][:12]}..."
        )

    if args.vix_only or args.with_vix:
        vix_csv, vix_meta_path, vix_meta = download_vix_raw(
            start_date=args.start,
            inclusive_end_date=inclusive_end,
            output_path=args.vix_output,
        )
        print(f"Saved VIX raw CSV: {vix_csv}")
        print(f"Saved VIX metadata: {vix_meta_path}")
        print(
            f"Rows: {vix_meta['row_count']} | Range: {vix_meta['first_date']} -> {vix_meta['last_date']} | "
            f"SHA256: {vix_meta['csv_sha256'][:12]}..."
        )


if __name__ == "__main__":
    main()
