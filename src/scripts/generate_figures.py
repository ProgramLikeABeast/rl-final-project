"""Generate validation and frozen-test equity curve figures — one per trading cost (0, 5, 10 bps).

Outputs clean split subfolders under src/figures/:
- src/figures/validation/:
    fig_val_equity_0bps.{png,pdf,svg}
    fig_val_equity_5bps.{png,pdf,svg}
    fig_val_equity_10bps.{png,pdf,svg}
- src/figures/frozen_test/:
    fig_test_equity_0bps.{png,pdf,svg}
    fig_test_equity_5bps.{png,pdf,svg}
    fig_test_equity_10bps.{png,pdf,svg}

Each 2x2 figure covers all 5 Proposal setups (Setup 1 baselines + Setups 2-5 RL across
all 5 random seeds 42-46 with individual seed curves and 5-seed mean ± 1 std band).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROUND_DIR = Path(__file__).resolve().parent.parent
DEFAULT_RUNS_DIR = ROUND_DIR / "runs/proposal"
DEFAULT_FIG_DIR = ROUND_DIR / "figures"

SETUP_SPECS = [
    ("ppo_market", "Setup 2: PPO (Market + VIX)", "#0072B2"),
    ("ppo_market_pred", "Setup 3: PPO (+ Prediction q_t)", "#009E73"),
    ("ppo_dd_penalty", "Setup 4: PPO (+ q_t + DD Penalty)", "#D55E00"),
    ("sac_dd_penalty", "Setup 5: SAC (+ q_t + DD Penalty)", "#CC79A7"),
]

SEED_COLORS = ["#2563EB", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6"]


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.2,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.2,
            "axes.edgecolor": "#374151",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "legend.fontsize": 7.9,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#D1D5DB",
            "grid.color": "#E5E7EB",
            "grid.linewidth": 0.7,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(out_dir / f"{stem}.{ext}", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_split_equity_for_bps(
    runs_dir: Path,
    out_dir: Path,
    summary: dict[str, Any],
    split: str,
    bps: int,
) -> None:
    """Plot a 2x2 equity curve figure for one split ('val' or 'test') and one cost level."""
    seeds = [int(s) for s in summary["seeds"]]
    lam = float(summary["selected_lambda"])
    bps_str = str(bps)

    split_label = "Validation" if split == "val" else "Frozen Test"
    split_years = "2023–2024 Validation Split" if split == "val" else "2025–2026 Frozen Test Split"
    stem = f"fig_{split}_equity_{bps}bps"

    bh = pd.read_csv(runs_dir / f"baselines_{split}_c{bps}bps/buy_and_hold_daily.csv")
    f50 = pd.read_csv(runs_dir / f"baselines_{split}_c{bps}bps/daily_50_50_daily.csv")
    cash = pd.read_csv(runs_dir / f"baselines_{split}_c{bps}bps/all_cash_daily.csv")
    for df_b in (bh, f50, cash):
        df_b["settle_date"] = pd.to_datetime(df_b["settle_date"])

    bh_ret = summary["splits"][split][bps_str]["baseline_buy_and_hold"]["cum_ret_mean"]
    f50_ret = summary["splits"][split][bps_str]["baseline_daily_50_50"]["cum_ret_mean"]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 6.6), sharex=True, sharey=True)

    for ax, (sname, slabel, scolor) in zip(axes.flat, SETUP_SPECS):
        ax.plot(
            bh["settle_date"], bh["norm_nav"],
            color="#111827", ls="--", lw=1.65,
            label=f"Buy & Hold (w=1.0): {bh_ret:+.1%}",
        )
        ax.plot(
            f50["settle_date"], f50["norm_nav"],
            color="#6B7280", ls="-.", lw=1.35,
            label=f"Daily 50/50 (w=0.5): {f50_ret:+.1%}",
        )
        ax.plot(
            cash["settle_date"], cash["norm_nav"],
            color="#9CA3AF", ls=":", lw=1.1,
            label="All-Cash (w=0.0): +0.0%",
        )

        nav_matrix = []
        dates = None
        for si, seed in enumerate(seeds):
            rid = f"{sname}_c{bps}bps_seed{seed}"
            df = pd.read_csv(runs_dir / rid / f"{split}_daily.csv")
            s_json = json.loads((runs_dir / rid / "summary.json").read_text(encoding="utf-8"))
            dates = pd.to_datetime(df["settle_date"])
            navs = df["norm_nav"].to_numpy(dtype=np.float64)
            nav_matrix.append(navs)
            seed_ret = s_json[f"{split}_metrics"]["cumulative_return"]
            ax.plot(
                dates, navs,
                color=SEED_COLORS[si % len(SEED_COLORS)], lw=1.1, alpha=0.62,
                label=f"Seed {seed}: {seed_ret:+.1%}",
            )

        arr = np.vstack(nav_matrix)
        mean_nav = arr.mean(axis=0)
        std_nav = arr.std(axis=0, ddof=0)

        st_sum = summary["splits"][split][bps_str][sname]
        ret_m = st_sum["cum_ret_mean"]
        ret_s = st_sum["cum_ret_std"]
        sr_m = st_sum["sharpe_mean"]
        dd_m = st_sum["max_dd_mean"]
        tu_m = st_sum["turnover_mean"]

        ax.fill_between(dates, mean_nav - std_nav, mean_nav + std_nav, color=scolor, alpha=0.18)
        ax.plot(
            dates, mean_nav,
            color=scolor, lw=2.5, zorder=6,
            label=f"5-Seed Mean ± Std: {ret_m:+.1%}±{ret_s:.1%}",
        )

        title_lbl = f"{slabel} (λ={lam:g})" if "dd_penalty" in sname else slabel
        ax.set_title(
            f"{title_lbl}\n"
            f"Mean Ret {ret_m:+.1%} ± {ret_s:.1%}  |  Sharpe {sr_m:+.2f}  |  MaxDD {dd_m:+.1%}  |  Turn {tu_m:.1%}",
            fontsize=10.2,
        )
        ax.grid(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper left", ncol=2, fontsize=7.6)

    for ax in axes[:, 0]:
        ax.set_ylabel("Normalized NAV")
    for ax in axes[1, :]:
        ax.set_xlabel(f"Settlement Date ({split_years})")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.suptitle(
        f"{split_label} Equity Curves — All 5 Proposal Setups & 5 Random Seeds (Trading Cost = {bps} bps)",
        fontsize=12.6, fontweight="bold", y=1.01,
    )
    fig.tight_layout(h_pad=1.0, w_pad=0.8)
    save_figure(fig, out_dir, stem)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Validation and Frozen Test equity curves (0, 5, 10 bps) in split subfolders."
    )
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    args = parser.parse_args()

    configure_style()
    summary = json.loads((args.runs_dir / "proposal_summary.json").read_text(encoding="utf-8"))
    costs_bps = [int(c) for c in summary["costs_bps"]]

    split_folders = {
        "val": args.fig_dir / "validation",
        "test": args.fig_dir / "frozen_test",
    }
    for split, out_dir in split_folders.items():
        for bps in costs_bps:
            plot_split_equity_for_bps(args.runs_dir, out_dir, summary, split=split, bps=bps)

    print(
        f"Generated {len(costs_bps)} validation figures in {split_folders['val']} "
        f"and {len(costs_bps)} frozen-test figures in {split_folders['test']} (PDF/SVG/PNG)."
    )


if __name__ == "__main__":
    main()
