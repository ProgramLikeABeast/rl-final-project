"""Generate strictly causal next-day SPY up-direction probability q_t = P(Close[t+1] > Close[t] | F_t).

This script acts as the external prediction model described in the proposal:
- Runs independently of RL training and saves predictions to `data/processed/spy_up_prob.csv`.
- Strictly causal expanding-window Logistic Regression refitted periodically using ONLY
  labels y_j = 1[Close[j+1] > Close[j]] for j <= t_fit - 1 (so Close[t+1] is never used
  when computing q_t at the close of day t).
- Uses short/medium lookback features (max lookback 21d) with min_train_samples=60 so
  q_t is finite by index 82 <= 84, keeping exact date alignment with the RL feature matrix.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

DEFAULT_SPY_CSV = Path("data/raw/spy_daily_raw.csv")
DEFAULT_VIX_CSV = Path("data/raw/vix_daily_raw.csv")
DEFAULT_OUTPUT_CSV = Path("data/processed/spy_up_prob.csv")

PRED_FEATURE_COLUMNS: tuple[str, ...] = (
    "ret_1d",
    "ret_3d",
    "ret_7d",
    "ret_21d",
    "ma_ratio_10",
    "ma_ratio_21",
    "vol_7d",
    "vol_21d",
    "rel_vol_21",
    "hl_range",
    "oc_ret",
    "vix_close",
    "vix_ret_1d",
    "vix_ma_ratio_21",
)


def compute_prediction_features(spy_df: pd.DataFrame, vix_df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly causal predictor features up to Close[t] (max lookback = 21 trading days)."""
    spy = spy_df.copy()
    spy["Date"] = pd.to_datetime(spy["Date"]).dt.strftime("%Y-%m-%d")
    spy = spy.sort_values("Date", kind="mergesort").reset_index(drop=True)

    vix = vix_df.copy()
    vix["Date"] = pd.to_datetime(vix["Date"]).dt.strftime("%Y-%m-%d")
    vix = vix.sort_values("Date", kind="mergesort").drop_duplicates(subset=["Date"], keep="last")
    vix = vix[["Date", "Close"]].rename(columns={"Close": "VIX_Close"})

    merged = spy.drop(columns=["VIX_Close"], errors="ignore").merge(vix, on="Date", how="left")
    merged["VIX_Close"] = merged["VIX_Close"].ffill()

    close = merged["Close"].astype(float)
    open_p = merged["Open"].astype(float)
    high = merged["High"].astype(float)
    low = merged["Low"].astype(float)
    volume = merged["Volume"].astype(float).clip(lower=1.0)
    vix_c = merged["VIX_Close"].astype(float)

    out = pd.DataFrame(index=merged.index)
    log_ret_1d = np.log(close / close.shift(1))
    out["ret_1d"] = log_ret_1d
    for k in (3, 7, 21):
        out[f"ret_{k}d"] = np.log(close / close.shift(k))
    for k in (10, 21):
        sma = close.rolling(window=k, min_periods=k).mean()
        out[f"ma_ratio_{k}"] = (close / sma) - 1.0
    for k in (7, 21):
        out[f"vol_{k}d"] = log_ret_1d.rolling(window=k, min_periods=k).std(ddof=1)
    vol_sma_21 = volume.rolling(window=21, min_periods=21).mean()
    out["rel_vol_21"] = np.log(volume / vol_sma_21)
    out["hl_range"] = (high - low) / close
    out["oc_ret"] = (close - open_p) / open_p

    out["vix_close"] = vix_c
    out["vix_ret_1d"] = np.log(vix_c / vix_c.shift(1))
    vix_sma_21 = vix_c.rolling(window=21, min_periods=21).mean()
    out["vix_ma_ratio_21"] = (vix_c / vix_sma_21) - 1.0

    out["Date"] = merged["Date"]
    out["Close"] = close
    return out


def compute_causal_up_probabilities(
    spy_df: pd.DataFrame,
    vix_df: pd.DataFrame,
    min_train_samples: int = 60,
    refit_every: int = 21,
    c_reg: float = 0.1,
) -> pd.DataFrame:
    """Compute strictly causal expanding-window P(Close[t+1] > Close[t] | F_t).

    At day t, only labeled examples (X_j, y_j) with j <= t - 1 are available because
    y_j = 1[Close[j+1] > Close[j]] requires Close[j+1] <= Close[t].
    """
    feat_df = compute_prediction_features(spy_df, vix_df)
    X_all = feat_df[list(PRED_FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    close = feat_df["Close"].to_numpy(dtype=np.float64)
    n = len(feat_df)

    # Known label for index j becomes available at Close[j+1]: y[j] = 1[Close[j+1] > Close[j]]
    y_all = np.full(n, np.nan, dtype=np.float64)
    if n > 1:
        y_all[:-1] = (close[1:] > close[:-1]).astype(np.float64)

    finite_x = np.isfinite(X_all).all(axis=1)
    probs = np.full(n, np.nan, dtype=np.float64)

    scaler: StandardScaler | None = None
    clf: LogisticRegression | None = None
    last_fit_t: int | None = None

    for t in range(n):
        if not finite_x[t]:
            continue
        # Available labeled rows strictly up to j <= t - 1
        if t < 1:
            continue
        avail_mask = finite_x[:t] & np.isfinite(y_all[:t])
        avail_idx = np.flatnonzero(avail_mask)
        if len(avail_idx) < min_train_samples:
            continue

        need_refit = (clf is None) or (last_fit_t is None) or ((t - last_fit_t) >= refit_every)
        if need_refit:
            X_tr = X_all[avail_idx]
            y_tr = y_all[avail_idx].astype(int)
            if len(np.unique(y_tr)) < 2:
                probs[t] = float(np.mean(y_tr))
                continue
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            clf = LogisticRegression(C=c_reg, max_iter=500, solver="lbfgs", random_state=42)
            clf.fit(X_tr_s, y_tr)
            last_fit_t = t

        assert scaler is not None and clf is not None
        x_t_s = scaler.transform(X_all[t : t + 1])
        probs[t] = float(clf.predict_proba(x_t_s)[0, 1])

    return pd.DataFrame({"Date": feat_df["Date"], "pred_up_prob": probs})


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate strictly causal SPY up-direction probabilities q_t.")
    parser.add_argument("--spy-csv", type=Path, default=DEFAULT_SPY_CSV)
    parser.add_argument("--vix-csv", type=Path, default=DEFAULT_VIX_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--min-train-samples", type=int, default=60)
    parser.add_argument("--refit-every", type=int, default=21)
    parser.add_argument("--c-reg", type=float, default=0.1)
    args = parser.parse_args()

    spy_df = pd.read_csv(args.spy_csv)
    vix_df = pd.read_csv(args.vix_csv)
    pred_df = compute_causal_up_probabilities(
        spy_df=spy_df,
        vix_df=vix_df,
        min_train_samples=args.min_train_samples,
        refit_every=args.refit_every,
        c_reg=args.c_reg,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(args.output, index=False)

    finite = pred_df["pred_up_prob"].dropna()
    first_valid_idx = int(pred_df["pred_up_prob"].first_valid_index())
    meta: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": "Expanding-window L2 LogisticRegression (strictly causal, refitted every 21d on labels j <= t-1)",
        "spy_csv": str(args.spy_csv),
        "vix_csv": str(args.vix_csv),
        "output_csv": str(args.output),
        "output_sha256": _sha256(args.output),
        "min_train_samples": args.min_train_samples,
        "refit_every": args.refit_every,
        "c_reg": args.c_reg,
        "feature_columns": list(PRED_FEATURE_COLUMNS),
        "total_rows": int(len(pred_df)),
        "finite_rows": int(len(finite)),
        "first_finite_index": first_valid_idx,
        "first_finite_date": str(pred_df.loc[first_valid_idx, "Date"]),
        "prob_mean": float(finite.mean()),
        "prob_std": float(finite.std()),
        "prob_min": float(finite.min()),
        "prob_max": float(finite.max()),
    }
    meta_path = args.output.with_suffix(".metadata.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Saved causal predictions: {args.output} ({len(finite)}/{len(pred_df)} finite, first valid idx={first_valid_idx})")
    print(f"  q_t stats: mean={finite.mean():.4f}, std={finite.std():.4f}, range=[{finite.min():.4f}, {finite.max():.4f}]")


if __name__ == "__main__":
    main()
