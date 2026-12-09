"""Split raw daily SPY and VIX CSVs into per-year CSV files under train/val/test folders."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

DEFAULT_RAW_CSV = Path("data/raw/spy_daily_raw.csv")
DEFAULT_VIX_RAW_CSV = Path("data/raw/vix_daily_raw.csv")
DEFAULT_OUTPUT_DIR = Path("data/processed")
DEFAULT_PREFIX = "spy_daily"
DEFAULT_VIX_PREFIX = "vix_daily"

SPLIT_YEAR_RANGES: dict[str, tuple[int, int]] = {
    "train": (2016, 2022),
    "val": (2023, 2024),
    "test": (2025, 2026),
}


def resolve_split_for_year(year: int) -> str:
    """Return the split folder ('train', 'val', or 'test') for a given year."""
    for split_name, (start_year, end_year) in SPLIT_YEAR_RANGES.items():
        if start_year <= year <= end_year:
            return split_name
    raise ValueError(f"Year {year} does not fall into any configured split: {SPLIT_YEAR_RANGES}")


def split_csv_by_year(
    raw_csv_path: Path = DEFAULT_RAW_CSV,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    prefix: str = DEFAULT_PREFIX,
) -> list[tuple[str, int, Path, int]]:
    """Read raw CSV (without modifying it) and write one CSV per year into split folders."""
    raw_csv_path = Path(raw_csv_path)
    output_dir = Path(output_dir)

    if not raw_csv_path.is_file():
        raise FileNotFoundError(f"Raw CSV not found: {raw_csv_path}")

    df = pd.read_csv(raw_csv_path)
    if "Date" not in df.columns:
        raise ValueError(f"Expected 'Date' column in {raw_csv_path}, got {list(df.columns)}")

    dates = pd.to_datetime(df["Date"])
    df = df.assign(_year=dates.dt.year).sort_values("Date", kind="mergesort")

    for split_name in SPLIT_YEAR_RANGES:
        (output_dir / split_name).mkdir(parents=True, exist_ok=True)

    written: list[tuple[str, int, Path, int]] = []
    for year, group in df.groupby("_year", sort=True):
        year_int = int(year)
        split_name = resolve_split_for_year(year_int)
        out_path = output_dir / split_name / f"{prefix}_{year_int}.csv"
        group.drop(columns=["_year"]).to_csv(out_path, index=False)
        written.append((split_name, year_int, out_path, len(group)))

    return written


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for splitting raw SPY CSV by year."""
    parser = argparse.ArgumentParser(
        description="Split raw daily SPY CSV into per-year CSVs under data/processed/{train,val,test}/."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_RAW_CSV,
        help=f"Input raw CSV path (default: {DEFAULT_RAW_CSV}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output base directory for split folders (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--prefix",
        default=DEFAULT_PREFIX,
        help=f"Filename prefix for yearly CSVs (default: {DEFAULT_PREFIX}).",
    )
    parser.add_argument(
        "--vix-input",
        type=Path,
        default=DEFAULT_VIX_RAW_CSV,
        help=f"Optional VIX raw CSV path (default: {DEFAULT_VIX_RAW_CSV}).",
    )
    parser.add_argument(
        "--vix-prefix",
        default=DEFAULT_VIX_PREFIX,
        help=f"Filename prefix for yearly VIX CSVs (default: {DEFAULT_VIX_PREFIX}).",
    )
    parser.add_argument(
        "--with-vix",
        action="store_true",
        help="Also split VIX raw CSV into per-year files under data/processed/{train,val,test}/.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    written = split_csv_by_year(
        raw_csv_path=args.input,
        output_dir=args.output_dir,
        prefix=args.prefix,
    )
    total_rows = sum(rows for _, _, _, rows in written)
    print(f"Split {total_rows} rows into {len(written)} yearly CSV files:")
    for split_name, year, path, rows in written:
        print(f"  [{split_name}] {year}: {path} ({rows} rows)")

    if args.with_vix or args.vix_input.is_file():
        vix_written = split_csv_by_year(
            raw_csv_path=args.vix_input,
            output_dir=args.output_dir,
            prefix=args.vix_prefix,
        )
        vix_rows = sum(rows for _, _, _, rows in vix_written)
        print(f"Split {vix_rows} VIX rows into {len(vix_written)} yearly CSV files:")
        for split_name, year, path, rows in vix_written:
            print(f"  [{split_name}] {year}: {path} ({rows} rows)")


if __name__ == "__main__":
    main()
