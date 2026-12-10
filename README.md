# Splitting Money Between SPY and Cash with PPO and SAC

CS 5180 Final Project (Northeastern University, Fall 2026) — Yang Xu.

A strictly causal daily portfolio-allocation environment (`SPY` vs. cash) comparing three deterministic baselines (Buy & Hold, Daily 50/50, All-Cash) against four PPO/SAC setups across five random seeds (`42–46`) and three transaction-cost regimes (`0`, `5`, and `10 bps`) over `2016–2026` (`Train: 2016–2022`, `Val: 2023–2024`, `Frozen Test: 2025–2026`).

## Project Structure

```text
.
├── data/
│   ├── raw/                  # Raw daily SPY and ^VIX CSVs + SHA-256 metadata
│   └── processed/            # Yearly train/val/test splits + causal spy_up_prob.csv
├── src/
│   ├── configs/              # experiment.yaml (hyperparameters, seeds, costs)
│   ├── data/                 # Data download and chronological split scripts
│   ├── scripts/              # Features, causal forecast, trading env, training, eval, tests, plotting
│   ├── figures/              # Generated equity curves (validation/ and frozen_test/)
│   └── runs/proposal/        # Saved checkpoints, daily logs, and summary CSV/JSON
├── requirements.txt
└── final-report-1.pdf
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce Results

```bash
# 1. Download raw SPY & ^VIX daily data and split into train / val / test
python src/data/download_spy_daily.py --with-vix
python src/data/split_by_year.py --with-vix

# 2. Generate strictly causal next-day up-direction probability q_t
python src/scripts/generate_predictions.py

# 3. Run unit tests (anti-leakage, execution timing, fee & drawdown accounting)
pytest src/scripts/test_env.py -v

# 4. Run full 5-setup x 5-seed x 0/5/10 bps experiment suite (60 RL runs + baselines)
python src/scripts/run_proposal_experiments.py --allow-overwrite

# 5. Generate Validation and Frozen Test equity curve figures
python src/scripts/generate_figures.py
```

Aggregated results are written to `src/runs/proposal/proposal_summary.csv` and `src/runs/proposal/proposal_summary.json`, and figures are saved under `src/figures/validation/` and `src/figures/frozen_test/`.
