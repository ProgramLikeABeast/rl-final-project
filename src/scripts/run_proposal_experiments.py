"""Run the complete CS 5180 Proposal experiment suite (5 setups x 5 seeds x 0/5/10 bps).

Setups (strictly following proposal.pdf Section 2):
1. Simple baselines: Buy & Hold (w=1.0), Daily 50/50 (w=0.5), All-Cash (w=0.0)
2. ppo_market:       PPO with (x_t [SPY+VIX], w_t, cash_t, d_t), log reward, lambda=0
3. ppo_market_pred:  PPO with (x_t [SPY+VIX], q_t, w_t, cash_t, d_t), log reward, lambda=0
4. ppo_dd_penalty:   PPO with (x_t [SPY+VIX], q_t, w_t, cash_t, d_t), log reward - lambda * max(0, d_{t+1}-d_t)
5. sac_dd_penalty:   SAC with identical inputs and drawdown-penalty reward as Setup 4

Each RL setup is trained independently over 5 seeds (42..46) x 3 cost rates (0, 5, 10 bps) = 60 runs.
Hyperparameter lambda is tuned strictly on the validation split (never touching test).
Once frozen, all checkpoints are evaluated on both Validation (2023-2024) and Frozen Test (2025-2026),
including High-VIX vs Low-VIX regime breakdowns.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
ROUND_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluation import save_json
from run_baselines import run_baselines_for_split_and_cost


def _worker_run_job(job: dict[str, Any]) -> dict[str, Any]:
    """Run one single RL training+evaluation job in an isolated process with 1 CPU thread."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)

    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    from train_eval_rl import run_single_experiment

    summary = run_single_experiment(
        algo=job["algo"],
        cfg=job["cfg"],
        total_timesteps=job["timesteps"],
        seed=job["seed"],
        run_id=job["run_id"],
        output_root=Path(job["output_root"]),
        reward_mode="log",
        reward_scale=float(job["reward_scale"]),
        drawdown_penalty_lambda=float(job["lambda_dd"]),
        cost_rate=float(job["cost_bps"]) / 10_000.0,
        feature_set=job["feature_set"],
        eval_test=bool(job["eval_test"]),
        allow_overwrite=bool(job["allow_overwrite"]),
    )
    return {
        "setup": job["setup"],
        "cost_bps": job["cost_bps"],
        "seed": job["seed"],
        "run_id": job["run_id"],
        "val_metrics": summary["val_metrics"],
        "test_metrics": summary.get("test_metrics"),
        "val_vix_regimes": summary.get("val_vix_regimes"),
        "test_vix_regimes": summary.get("test_vix_regimes"),
    }


def tune_lambda_on_val(
    cfg: dict[str, Any],
    output_root: Path,
    candidates: list[float],
    tune_seeds: list[int],
    workers: int,
    allow_overwrite: bool,
) -> tuple[float, list[dict[str, Any]]]:
    """Select drawdown penalty lambda strictly on validation data (10 bps, never touches test)."""
    tune_root = output_root / "lambda_tuning"
    jobs: list[dict[str, Any]] = []
    for lam in candidates:
        for seed in tune_seeds:
            jobs.append(
                {
                    "setup": f"tune_lam{lam:g}",
                    "algo": "ppo",
                    "cfg": cfg,
                    "timesteps": int(cfg["training"]["total_timesteps"]),
                    "seed": seed,
                    "run_id": f"ppo_tune_lam{lam:g}_c10bps_seed{seed}",
                    "output_root": str(tune_root),
                    "reward_scale": float(cfg["env"].get("reward_scale", 1.0)),
                    "lambda_dd": float(lam),
                    "cost_bps": 10.0,
                    "feature_set": "market_pred",
                    "eval_test": False,
                    "allow_overwrite": allow_overwrite,
                }
            )

    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_worker_run_job, j) for j in jobs]
        for fut in as_completed(futs):
            results.append(fut.result())

    # Aggregate mean val Sharpe and MaxDD per candidate lambda
    rows: list[dict[str, Any]] = []
    for lam in candidates:
        tag = f"tune_lam{lam:g}"
        sub = [r for r in results if r["setup"] == tag]
        sharpes = [r["val_metrics"]["sharpe_ratio"] for r in sub]
        rets = [r["val_metrics"]["cumulative_return"] for r in sub]
        dds = [r["val_metrics"]["max_drawdown"] for r in sub]
        turns = [r["val_metrics"]["avg_daily_turnover"] for r in sub]
        rows.append(
            {
                "lambda": float(lam),
                "mean_val_sharpe": float(np.mean(sharpes)),
                "std_val_sharpe": float(np.std(sharpes, ddof=0)),
                "mean_val_return": float(np.mean(rets)),
                "mean_val_max_dd": float(np.mean(dds)),
                "mean_val_turnover": float(np.mean(turns)),
                "seeds": tune_seeds,
            }
        )

    # Pick lambda with highest validation Sharpe (tie-break: shallower max drawdown)
    best = max(rows, key=lambda r: (r["mean_val_sharpe"], r["mean_val_max_dd"]))
    save_json(
        output_root / "lambda_tuning_val.json",
        {"selected_lambda": best["lambda"], "criterion": "max_mean_val_sharpe_at_10bps", "candidates": rows},
    )
    print("\n=== Validation-Only Lambda Tuning (PPO + q_t, 10 bps, Val 2023-2024) ===")
    for r in rows:
        mark = " <-- SELECTED" if r["lambda"] == best["lambda"] else ""
        print(
            f"  lambda={r['lambda']:<4g} | Val Sharpe={r['mean_val_sharpe']:+.3f} ± {r['std_val_sharpe']:.3f} | "
            f"Ret={r['mean_val_return']:+.2%} | MaxDD={r['mean_val_max_dd']:+.2%} | Turn={r['mean_val_turnover']:.3f}{mark}"
        )
    return float(best["lambda"]), rows


def build_summary_tables(
    output_root: Path,
    setups: list[dict[str, Any]],
    costs_bps: list[float],
    seeds: list[int],
    selected_lambda: float,
) -> dict[str, Any]:
    """Aggregate 5-seed mean/std metrics across all 5 setups x 3 costs x val/test + VIX regimes."""
    summary_rows: list[dict[str, Any]] = []
    structured: dict[str, Any] = {
        "selected_lambda": float(selected_lambda),
        "costs_bps": [float(c) for c in costs_bps],
        "seeds": list(seeds),
        "splits": {},
    }

    for split in ("val", "test"):
        structured["splits"][split] = {}
        for bps in costs_bps:
            bps_tag = f"{int(bps)}"
            structured["splits"][split][bps_tag] = {}

            # 1. Baselines
            b_sum = json.loads((output_root / f"baselines_{split}_c{bps_tag}bps/summary.json").read_text(encoding="utf-8"))
            for bkey in ("buy_and_hold", "daily_50_50", "all_cash"):
                bm = b_sum["metrics"][bkey]
                bv = b_sum["vix_regimes"][bkey]
                entry = {
                    "split": split,
                    "cost_bps": float(bps),
                    "setup": f"baseline_{bkey}",
                    "label": bm["label"],
                    "n_seeds": 1,
                    "cum_ret_mean": float(bm["cumulative_return"]),
                    "cum_ret_std": 0.0,
                    "sharpe_mean": float(bm["sharpe_ratio"]),
                    "sharpe_std": 0.0,
                    "max_dd_mean": float(bm["max_drawdown"]),
                    "max_dd_std": 0.0,
                    "turnover_mean": float(bm["avg_daily_turnover"]),
                    "turnover_std": 0.0,
                    "avg_weight_mean": float(bm["avg_actual_weight"]),
                    "avg_weight_std": 0.0,
                    "fees_mean": float(bm["total_fees"]),
                    "high_vix_sharpe_mean": float(bv["high_vix"]["sharpe_ratio"]),
                    "high_vix_sharpe_std": 0.0,
                    "low_vix_sharpe_mean": float(bv["low_vix"]["sharpe_ratio"]),
                    "low_vix_sharpe_std": 0.0,
                    "high_vix_ret_mean": float(bv["high_vix"]["cumulative_return"]),
                    "low_vix_ret_mean": float(bv["low_vix"]["cumulative_return"]),
                }
                summary_rows.append(entry)
                structured["splits"][split][bps_tag][f"baseline_{bkey}"] = entry

            # 2. Four RL Setups across 5 seeds
            for st in setups:
                sname = st["name"]
                m_list = []
                v_list = []
                run_ids = []
                for seed in seeds:
                    rid = f"{sname}_c{bps_tag}bps_seed{seed}"
                    run_ids.append(rid)
                    s_data = json.loads((output_root / rid / "summary.json").read_text(encoding="utf-8"))
                    m_list.append(s_data[f"{split}_metrics"])
                    v_list.append(s_data[f"{split}_vix_regimes"])

                def _agg(vals: list[float]) -> tuple[float, float]:
                    arr = np.asarray(vals, dtype=np.float64)
                    return float(arr.mean()), float(arr.std(ddof=0))

                ret_m, ret_s = _agg([m["cumulative_return"] for m in m_list])
                sr_m, sr_s = _agg([m["sharpe_ratio"] for m in m_list])
                dd_m, dd_s = _agg([m["max_drawdown"] for m in m_list])
                tu_m, tu_s = _agg([m["avg_daily_turnover"] for m in m_list])
                aw_m, aw_s = _agg([m["avg_actual_weight"] for m in m_list])
                fe_m, _ = _agg([m["total_fees"] for m in m_list])
                hv_sr_m, hv_sr_s = _agg([v["high_vix"]["sharpe_ratio"] for v in v_list])
                lv_sr_m, lv_sr_s = _agg([v["low_vix"]["sharpe_ratio"] for v in v_list])
                hv_ret_m, _ = _agg([v["high_vix"]["cumulative_return"] for v in v_list])
                lv_ret_m, _ = _agg([v["low_vix"]["cumulative_return"] for v in v_list])

                entry = {
                    "split": split,
                    "cost_bps": float(bps),
                    "setup": sname,
                    "label": st["label"],
                    "n_seeds": len(seeds),
                    "run_ids": run_ids,
                    "cum_ret_mean": ret_m,
                    "cum_ret_std": ret_s,
                    "sharpe_mean": sr_m,
                    "sharpe_std": sr_s,
                    "max_dd_mean": dd_m,
                    "max_dd_std": dd_s,
                    "turnover_mean": tu_m,
                    "turnover_std": tu_s,
                    "avg_weight_mean": aw_m,
                    "avg_weight_std": aw_s,
                    "fees_mean": fe_m,
                    "high_vix_sharpe_mean": hv_sr_m,
                    "high_vix_sharpe_std": hv_sr_s,
                    "low_vix_sharpe_mean": lv_sr_m,
                    "low_vix_sharpe_std": lv_sr_s,
                    "high_vix_ret_mean": hv_ret_m,
                    "low_vix_ret_mean": lv_ret_m,
                }
                summary_rows.append(entry)
                structured["splits"][split][bps_tag][sname] = entry

    df_out = pd.DataFrame([{k: v for k, v in r.items() if k != "run_ids"} for r in summary_rows])
    df_out.to_csv(output_root / "proposal_summary.csv", index=False)
    save_json(output_root / "proposal_summary.json", structured)
    return structured


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Proposal 5-setup x 5-seed x 0/5/10bps suite.")
    parser.add_argument("--config", type=Path, default=ROUND_DIR / "configs/experiment.yaml")
    parser.add_argument("--output-root", type=Path, default=ROUND_DIR / "runs/proposal")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lambda-dd", type=float, default=None, help="Fix lambda instead of val tuning.")
    parser.add_argument("--allow-overwrite", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    costs_bps = [float(x) for x in cfg["env"].get("cost_rates_bps", [0, 5, 10])]
    seeds = [int(x) for x in cfg["training"].get("seeds", [42, 43, 44, 45, 46])]
    timesteps = int(cfg["training"]["total_timesteps"])
    reward_scale = float(cfg["env"].get("reward_scale", 1.0))

    args.output_root.mkdir(parents=True, exist_ok=True)

    print("=== Step 1: Running Simple Baselines (0, 5, 10 bps on Val & Test) ===")
    for split in ("val", "test"):
        for bps in costs_bps:
            run_baselines_for_split_and_cost(cfg, split=split, cost_bps=bps, output_root=args.output_root)

    if args.lambda_dd is not None:
        selected_lambda = float(args.lambda_dd)
        print(f"Using fixed drawdown penalty lambda = {selected_lambda}")
    else:
        print("\n=== Step 2: Tuning Drawdown Penalty Lambda Strictly on Validation Split ===")
        selected_lambda, _ = tune_lambda_on_val(
            cfg=cfg,
            output_root=args.output_root,
            candidates=[0.5, 1.0, 2.0, 5.0],
            tune_seeds=[42, 43],
            workers=args.workers,
            allow_overwrite=args.allow_overwrite,
        )

    setups = [
        {
            "name": "ppo_market",
            "label": "Setup 2: PPO (Market + VIX)",
            "algo": "ppo",
            "feature_set": "market",
            "lambda_dd": 0.0,
        },
        {
            "name": "ppo_market_pred",
            "label": "Setup 3: PPO (+ Prediction q_t)",
            "algo": "ppo",
            "feature_set": "market_pred",
            "lambda_dd": 0.0,
        },
        {
            "name": "ppo_dd_penalty",
            "label": f"Setup 4: PPO (+ q_t + DD Penalty λ={selected_lambda:g})",
            "algo": "ppo",
            "feature_set": "market_pred",
            "lambda_dd": selected_lambda,
        },
        {
            "name": "sac_dd_penalty",
            "label": f"Setup 5: SAC (+ q_t + DD Penalty λ={selected_lambda:g})",
            "algo": "sac",
            "feature_set": "market_pred",
            "lambda_dd": selected_lambda,
        },
    ]

    jobs: list[dict[str, Any]] = []
    # Schedule SAC jobs first so long-running jobs overlap cleanly with fast PPO jobs
    for st in reversed(setups):
        for bps in costs_bps:
            bps_tag = f"{int(bps)}"
            for seed in seeds:
                rid = f"{st['name']}_c{bps_tag}bps_seed{seed}"
                jobs.append(
                    {
                        "setup": st["name"],
                        "algo": st["algo"],
                        "cfg": cfg,
                        "timesteps": timesteps,
                        "seed": seed,
                        "run_id": rid,
                        "output_root": str(args.output_root),
                        "reward_scale": reward_scale,
                        "lambda_dd": st["lambda_dd"],
                        "cost_bps": bps,
                        "feature_set": st["feature_set"],
                        "eval_test": True,
                        "allow_overwrite": args.allow_overwrite,
                    }
                )

    print(f"\n=== Step 3: Running {len(jobs)} RL Experiments ({len(setups)} setups x {len(costs_bps)} costs x {len(seeds)} seeds) with {args.workers} workers ===")
    completed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_worker_run_job, j) for j in jobs]
        for fut in as_completed(futs):
            res = fut.result()
            completed += 1
            vm = res["val_metrics"]
            tm = res["test_metrics"]
            print(
                f"  [{completed:2d}/{len(jobs)}] {res['run_id']:34s} | "
                f"VAL {vm['cumulative_return']:+6.2%} (SR {vm['sharpe_ratio']:+.2f}, DD {vm['max_drawdown']:+6.2%}) | "
                f"TEST {tm['cumulative_return']:+6.2%} (SR {tm['sharpe_ratio']:+.2f}, DD {tm['max_drawdown']:+6.2%})",
                flush=True,
            )

    build_summary_tables(
        output_root=args.output_root,
        setups=setups,
        costs_bps=costs_bps,
        seeds=seeds,
        selected_lambda=selected_lambda,
    )
    elapsed = time.perf_counter() - t0
    print(f"\nAll Proposal experiments completed in {elapsed:.1f}s! Summary saved to {args.output_root / 'proposal_summary.csv'}")


if __name__ == "__main__":
    main()
