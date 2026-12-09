"""Run deterministic baseline strategies across cost rates (0, 5, 10 bps) on val and test splits."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
ROUND_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluation import compute_vix_regime_metrics, evaluate_policy, save_json
from features import prepare_split_dataset
from trading_env import SpyTradingEnv


def run_baselines_for_split_and_cost(
    cfg: dict,
    split: str,
    cost_bps: float,
    output_root: Path,
) -> dict:
    raw_csv = Path(cfg["raw_csv"])
    vix_csv = Path(cfg["vix_csv"])
    raw_meta = json.loads(Path(cfg["raw_metadata"]).read_text(encoding="utf-8"))
    initial_cash = float(cfg["env"]["initial_cash"])
    cost_rate = float(cost_bps) / 10_000.0
    liquidate_at_end = bool(cfg["env"]["liquidate_at_end"])
    rf_annual = float(cfg["env"]["risk_free_rate_annual"])
    vix_thresh = float(cfg["env"].get("vix_regime_threshold", 20.0))
    seed = int(cfg["training"]["seed"])

    _, _, scaler = prepare_split_dataset(
        raw_csv, split="train", feature_set="market", vix_csv_path=vix_csv
    )
    split_df, split_x, _ = prepare_split_dataset(
        raw_csv, split=split, scaler=scaler, feature_set="market", vix_csv_path=vix_csv
    )

    bps_tag = f"{int(cost_bps)}" if float(cost_bps).is_integer() else f"{cost_bps:g}"
    out_dir = output_root / f"baselines_{split}_c{bps_tag}bps"
    out_dir.mkdir(parents=True, exist_ok=True)

    baselines = {
        "buy_and_hold": ("Buy & Hold (w=1.0)", lambda _obs: 1.0),
        "all_cash": ("All-Cash (w=0.0)", lambda _obs: 0.0),
        "daily_50_50": ("Daily 50/50 (w=0.5)", lambda _obs: 0.5),
    }

    summary_rows: dict[str, dict] = {}
    vix_regimes: dict[str, dict] = {}
    for key, (label, policy_fn) in baselines.items():
        env = SpyTradingEnv(
            df=split_df,
            features=split_x,
            initial_cash=initial_cash,
            cost_rate=cost_rate,
            liquidate_at_end=liquidate_at_end,
            reward_mode="log",
            reward_scale=1.0,
        )
        daily_df, metrics = evaluate_policy(
            env=env,
            policy_fn=policy_fn,
            seed=seed,
            risk_free_rate_annual=rf_annual,
        )
        daily_df.to_csv(out_dir / f"{key}_daily.csv", index=False)
        metrics["strategy"] = key
        metrics["label"] = label
        summary_rows[key] = metrics
        vix_regimes[key] = compute_vix_regime_metrics(
            daily_df, vix_threshold=vix_thresh, risk_free_rate_annual=rf_annual
        )
        print(
            f"[{split:4s} {bps_tag:>2s}bps] {label:20s} | CumRet={metrics['cumulative_return']:+.2%} | "
            f"Sharpe={metrics['sharpe_ratio']:+.2f} | MaxDD={metrics['max_drawdown']:+.2%} | "
            f"AvgTurn={metrics['avg_daily_turnover']:.4f} | Fees=${metrics['total_fees']:,.2f}"
        )

    payload = {
        "run_id": f"baselines_{split}_c{bps_tag}bps",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_csv": str(raw_csv),
        "vix_csv": str(vix_csv),
        "data_sha256": raw_meta["csv_sha256"],
        "split": split,
        "cost_bps": float(cost_bps),
        "cost_rate": cost_rate,
        "initial_cash": initial_cash,
        "scaler": scaler.to_dict(),
        "metrics": summary_rows,
        "vix_regimes": vix_regimes,
    }
    save_json(out_dir / "summary.json", payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic baselines across splits and cost rates.")
    parser.add_argument("--config", type=Path, default=ROUND_DIR / "configs/experiment.yaml")
    parser.add_argument("--output-root", type=Path, default=ROUND_DIR / "runs")
    parser.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    parser.add_argument("--costs-bps", nargs="+", type=float, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    costs_bps = args.costs_bps if args.costs_bps is not None else [float(x) for x in cfg["env"].get("cost_rates_bps", [0, 5, 10])]

    for split in args.splits:
        for bps in costs_bps:
            run_baselines_for_split_and_cost(cfg, split=split, cost_bps=bps, output_root=args.output_root)
    print(f"Saved baseline results under {args.output_root}")


if __name__ == "__main__":
    main()
