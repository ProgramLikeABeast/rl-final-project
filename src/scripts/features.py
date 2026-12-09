"""Causal feature engineering and leak-free temporal split utilities for SPY + VIX + q_t.

Aligned with the CS 5180 project proposal:
- State s_t = (x_t, [q_t], w_t, cash_ratio_t, d_t)
- Selectable feature sets via `feature_set`:
  - "market":      21 causal market features (18 SPY OHLCV + 3 VIX)
                   (+ 3 account features [w_t, cash_ratio_t, d_t] in env = 24-D)
  - "market_pred": 21 causal market features + 1 external causal prediction probability q_t
                   (+ 3 account features [w_t, cash_ratio_t, d_t] in env = 25-D)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_RAW_CSV = Path("data/raw/spy_daily_raw.csv")
DEFAULT_VIX_CSV = Path("data/raw/vix_daily_raw.csv")
DEFAULT_PRED_CSV = Path("data/processed/spy_up_prob.csv")
DEFAULT_LOOKBACK = 84

SPY_FEATURE_COLUMNS: tuple[str, ...] = (
    "ret_1d",
    "ret_3d",
    "ret_7d",
    "ret_10d",
    "ret_21d",
    "ret_42d",
    "ret_84d",
    "ma_ratio_10",
    "ma_ratio_21",
    "ma_ratio_42",
    "ma_ratio_84",
    "vol_7d",
    "vol_21d",
    "vol_42d",
    "vol_84d",
    "rel_vol_21",
    "hl_range",
    "oc_ret",
)

VIX_FEATURE_COLUMNS: tuple[str, ...] = (
    "vix_close",
    "vix_ret_1d",
    "vix_ma_ratio_21",
)

MARKET_FEATURE_COLUMNS: tuple[str, ...] = SPY_FEATURE_COLUMNS + VIX_FEATURE_COLUMNS
PRED_FEATURE_COLUMNS: tuple[str, ...] = ("pred_up_prob",)
MARKET_PRED_FEATURE_COLUMNS: tuple[str, ...] = MARKET_FEATURE_COLUMNS + PRED_FEATURE_COLUMNS

# Backward-compatible aliases
BASE_FEATURE_COLUMNS: tuple[str, ...] = MARKET_FEATURE_COLUMNS
FEATURE_COLUMNS: tuple[str, ...] = MARKET_FEATURE_COLUMNS

VALID_FEATURE_SETS = ("market", "market_pred")

SPLIT_RANGES: dict[str, tuple[str, str]] = {
    "train": ("2016-01-01", "2022-12-31"),
    "val": ("2023-01-01", "2024-12-31"),
    "test": ("2025-01-01", "2026-12-31"),
}


@dataclass(frozen=True)
class FeatureScaler:
    """Z-score scaler fitted strictly on the training split."""

    feature_names: tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray
    clip_value: float = 10.0

    def transform(self, values: np.ndarray) -> np.ndarray:
        scaled = (values - self.mean) / self.std
        return np.clip(scaled, -self.clip_value, self.clip_value).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "mean": [float(x) for x in self.mean],
            "std": [float(x) for x in self.std],
            "clip_value": float(self.clip_value),
        }


def compute_vix_features(vix_close: pd.Series) -> pd.DataFrame:
    """Compute strictly causal daily VIX features using only VIX up to close of day t."""
    v = vix_close.astype(float)
    v_arr = v.to_numpy(dtype=np.float64)
    prev_v = v.shift(1).to_numpy(dtype=np.float64)
    vix_ret_1d = np.full(len(v_arr), np.nan, dtype=np.float64)
    pos = np.isfinite(v_arr) & np.isfinite(prev_v) & (v_arr > 0.0) & (prev_v > 0.0)
    vix_ret_1d[pos] = np.log(v_arr[pos] / prev_v[pos])

    vix_sma_21 = v.rolling(window=21, min_periods=21).mean().to_numpy(dtype=np.float64)
    vix_ma_ratio_21 = np.full(len(v_arr), np.nan, dtype=np.float64)
    pos_ma = np.isfinite(v_arr) & np.isfinite(vix_sma_21) & (vix_sma_21 > 0.0)
    vix_ma_ratio_21[pos_ma] = (v_arr[pos_ma] / vix_sma_21[pos_ma]) - 1.0

    return pd.DataFrame(
        {
            "vix_close": v_arr,
            "vix_ret_1d": vix_ret_1d,
            "vix_ma_ratio_21": vix_ma_ratio_21,
        },
        index=vix_close.index,
    )


def merge_market_inputs(
    spy_df: pd.DataFrame,
    vix_df: pd.DataFrame | None = None,
    pred_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Align SPY OHLCV with daily VIX_Close and optional causal pred_up_prob strictly by Date."""
    out = spy_df.copy()
    out["Date"] = pd.to_datetime(out["Date"]).dt.strftime("%Y-%m-%d")
    out = out.sort_values("Date", kind="mergesort").reset_index(drop=True)

    if vix_df is not None:
        vix = vix_df.copy()
        vix["Date"] = pd.to_datetime(vix["Date"]).dt.strftime("%Y-%m-%d")
        vix = vix.sort_values("Date", kind="mergesort").drop_duplicates(subset=["Date"], keep="last")
        vix_col = "VIX_Close" if "VIX_Close" in vix.columns else "Close"
        vix = vix[["Date", vix_col]].rename(columns={vix_col: "VIX_Close"})
        out = out.drop(columns=["VIX_Close"], errors="ignore").merge(vix, on="Date", how="left")
        # Strictly causal forward fill only if a rare holiday mismatch occurs (never backfill)
        out["VIX_Close"] = out["VIX_Close"].ffill()

    if pred_df is not None:
        pred = pred_df.copy()
        pred["Date"] = pd.to_datetime(pred["Date"]).dt.strftime("%Y-%m-%d")
        pred = pred.sort_values("Date", kind="mergesort").drop_duplicates(subset=["Date"], keep="last")
        out = out.drop(columns=["pred_up_prob"], errors="ignore").merge(
            pred[["Date", "pred_up_prob"]], on="Date", how="left"
        )

    return out


def compute_causal_features(
    df: pd.DataFrame,
    feature_set: str = "market",
    vix_df: pd.DataFrame | None = None,
    pred_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute strictly causal daily features using only data up to close of day t."""
    if feature_set not in VALID_FEATURE_SETS:
        raise ValueError(f"Unknown feature_set '{feature_set}'; expected one of {VALID_FEATURE_SETS}")

    work_df = merge_market_inputs(df, vix_df=vix_df, pred_df=pred_df)
    if "VIX_Close" not in work_df.columns:
        raise ValueError("Missing 'VIX_Close' column; pass vix_df or include VIX_Close in df.")

    out = pd.DataFrame(index=work_df.index)
    close = work_df["Close"].astype(float)
    open_p = work_df["Open"].astype(float)
    high = work_df["High"].astype(float)
    low = work_df["Low"].astype(float)
    volume = work_df["Volume"].astype(float).clip(lower=1.0)

    log_ret_1d = np.log(close / close.shift(1))
    out["ret_1d"] = log_ret_1d
    for k in (3, 7, 10, 21, 42, 84):
        out[f"ret_{k}d"] = np.log(close / close.shift(k))

    for k in (10, 21, 42, 84):
        sma = close.rolling(window=k, min_periods=k).mean()
        out[f"ma_ratio_{k}"] = (close / sma) - 1.0

    for k in (7, 21, 42, 84):
        out[f"vol_{k}d"] = log_ret_1d.rolling(window=k, min_periods=k).std(ddof=1)

    vol_sma_21 = volume.rolling(window=21, min_periods=21).mean()
    out["rel_vol_21"] = np.log(volume / vol_sma_21)
    out["hl_range"] = (high - low) / close
    out["oc_ret"] = (close - open_p) / open_p

    vix_feats = compute_vix_features(work_df["VIX_Close"])
    out = pd.concat([out[list(SPY_FEATURE_COLUMNS)], vix_feats], axis=1)

    if feature_set == "market":
        return out[list(MARKET_FEATURE_COLUMNS)]

    if "pred_up_prob" not in work_df.columns:
        raise ValueError("Missing 'pred_up_prob' column for feature_set='market_pred'; pass pred_df.")
    out["pred_up_prob"] = work_df["pred_up_prob"].astype(float)
    return out[list(MARKET_PRED_FEATURE_COLUMNS)]


def fit_scaler_on_train(
    raw_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    train_start: str = SPLIT_RANGES["train"][0],
    train_end: str = SPLIT_RANGES["train"][1],
    clip_value: float = 10.0,
) -> FeatureScaler:
    """Fit mean/std exclusively on finite rows within the training date range."""
    dates = pd.to_datetime(raw_df["Date"])
    in_train = (dates >= pd.Timestamp(train_start)) & (dates <= pd.Timestamp(train_end))
    finite_mask = np.isfinite(feat_df.to_numpy(dtype=np.float64)).all(axis=1)
    fit_rows = feat_df.loc[in_train & finite_mask].to_numpy(dtype=np.float64)
    if len(fit_rows) < 50:
        raise ValueError(f"Insufficient finite training rows to fit scaler: {len(fit_rows)}")
    mean = fit_rows.mean(axis=0)
    std = fit_rows.std(axis=0, ddof=0)
    std = np.where(std < 1e-8, 1.0, std)
    return FeatureScaler(
        feature_names=tuple(feat_df.columns),
        mean=mean,
        std=std,
        clip_value=clip_value,
    )


def prepare_split_dataset(
    raw_csv_path: Path = DEFAULT_RAW_CSV,
    split: str = "train",
    scaler: FeatureScaler | None = None,
    feature_set: str = "market",
    vix_csv_path: Path = DEFAULT_VIX_CSV,
    pred_csv_path: Path = DEFAULT_PRED_CSV,
) -> tuple[pd.DataFrame, np.ndarray, FeatureScaler]:
    """Load SPY + VIX (+ optional q_t), compute causal features, fit/apply train-only scaler, and slice split.

    Every row returned belongs strictly to the requested split's date range, so all
    environment transitions (decision t, execution t+1, settlement t+2) stay strictly
    within the split with zero cross-boundary transitions.
    """
    if split not in SPLIT_RANGES:
        raise ValueError(f"Unknown split '{split}'; expected one of {list(SPLIT_RANGES)}")
    if feature_set not in VALID_FEATURE_SETS:
        raise ValueError(f"Unknown feature_set '{feature_set}'; expected one of {VALID_FEATURE_SETS}")

    spy_df = pd.read_csv(raw_csv_path)
    vix_df = pd.read_csv(vix_csv_path)
    pred_df = pd.read_csv(pred_csv_path) if feature_set == "market_pred" else None

    merged_df = merge_market_inputs(spy_df, vix_df=vix_df, pred_df=pred_df)
    feat_df = compute_causal_features(merged_df, feature_set=feature_set)
    if scaler is None:
        scaler = fit_scaler_on_train(merged_df, feat_df)

    start_str, end_str = SPLIT_RANGES[split]
    dates = pd.to_datetime(merged_df["Date"])
    in_split = (dates >= pd.Timestamp(start_str)) & (dates <= pd.Timestamp(end_str))
    finite_mask = np.isfinite(feat_df.to_numpy(dtype=np.float64)).all(axis=1)
    valid_mask = in_split & finite_mask

    split_df = merged_df.loc[valid_mask].reset_index(drop=True)
    split_feat_raw = feat_df.loc[valid_mask].to_numpy(dtype=np.float64)
    split_feat_scaled = scaler.transform(split_feat_raw)

    if len(split_df) < 3:
        raise ValueError(f"Split '{split}' has too few valid rows ({len(split_df)}) for trading.")

    return split_df, split_feat_scaled, scaler
