"""Shared deterministic evaluation and metric computation for all SPY strategies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from trading_env import SpyTradingEnv

TRADING_DAYS_PER_YEAR = 252.0


def compute_portfolio_metrics(
    daily_df: pd.DataFrame,
    initial_cash: float,
    cost_rate: float,
    risk_free_rate_annual: float = 0.0,
) -> dict[str, Any]:
    """Compute standardized out-of-sample portfolio metrics from daily evaluation log."""
    returns = daily_df["step_return"].to_numpy(dtype=np.float64)
    navs = daily_df["nav"].to_numpy(dtype=np.float64)
    n_steps = len(daily_df)

    if n_steps == 0:
        raise ValueError("Cannot compute metrics on empty daily evaluation log.")

    final_nav = float(navs[-1])
    cumulative_return = (final_nav / initial_cash) - 1.0
    annualized_return = (final_nav / initial_cash) ** (TRADING_DAYS_PER_YEAR / n_steps) - 1.0

    ret_std = float(np.std(returns, ddof=1)) if n_steps > 1 else 0.0
    annualized_vol = ret_std * np.sqrt(TRADING_DAYS_PER_YEAR)

    rf_daily = risk_free_rate_annual / TRADING_DAYS_PER_YEAR
    excess_mean = float(np.mean(returns - rf_daily))
    if ret_std > 1e-12:
        sharpe_ratio = (excess_mean / ret_std) * np.sqrt(TRADING_DAYS_PER_YEAR)
    else:
        sharpe_ratio = 0.0

    equity_curve = np.concatenate([[initial_cash], navs])
    running_max = np.maximum.accumulate(equity_curve)
    drawdowns = (equity_curve / running_max) - 1.0
    max_drawdown = float(np.min(drawdowns))

    avg_daily_turnover = float(daily_df["turnover"].mean())
    total_fees = float(daily_df["fee"].sum())
    avg_target_weight = float(daily_df["target_weight"].mean())
    avg_actual_weight = float(daily_df["actual_weight"].mean())

    return {
        "num_steps": int(n_steps),
        "first_decision_date": str(daily_df["decision_date"].iloc[0]),
        "first_exec_date": str(daily_df["exec_date"].iloc[0]),
        "last_settle_date": str(daily_df["settle_date"].iloc[-1]),
        "initial_cash": float(initial_cash),
        "final_nav": final_nav,
        "cumulative_return": float(cumulative_return),
        "annualized_return": float(annualized_return),
        "annualized_volatility": float(annualized_vol),
        "sharpe_ratio": float(sharpe_ratio),
        "sharpe_rf_assumption_annual": float(risk_free_rate_annual),
        "max_drawdown": max_drawdown,
        "avg_daily_turnover": avg_daily_turnover,
        "total_fees": total_fees,
        "avg_target_weight": avg_target_weight,
        "avg_actual_weight": avg_actual_weight,
        "cost_rate_bps": float(cost_rate * 10_000.0),
    }


def evaluate_policy(
    env: SpyTradingEnv,
    policy_fn: Callable[[np.ndarray], float],
    seed: int = 42,
    risk_free_rate_annual: float = 0.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Roll out a deterministic policy for one full episode without updating model/scaler."""
    obs, _ = env.reset(seed=seed)
    records: list[dict[str, Any]] = []
    done = False
    while not done:
        weight = float(np.clip(policy_fn(obs), 0.0, 1.0))
        obs, reward, terminated, truncated, info = env.step(np.array([weight], dtype=np.float32))
        if not np.isfinite(obs).all() or not np.isfinite(reward) or not np.isfinite(info["nav"]):
            raise ValueError(f"Non-finite state/reward/nav encountered on {info['decision_date']}")
        records.append(
            {
                "decision_date": info["decision_date"],
                "exec_date": info["exec_date"],
                "settle_date": info["settle_date"],
                "vix_close": info["vix_close"],
                "nav_before": info["nav_before"],
                "nav_after": info["nav_after"],
                "nav": info["nav"],
                "norm_nav": info["nav"] / env.initial_cash,
                "drawdown": info["drawdown"],
                "drawdown_increase": info["drawdown_increase"],
                "drawdown_penalty": info["drawdown_penalty"],
                "target_weight": info["target_weight"],
                "target_position": info["target_position"],
                "weight_before_rebalance": info["weight_before_rebalance"],
                "actual_weight": info["actual_weight"],
                "actual_position": info["actual_position"],
                "fee": info["fee"],
                "transaction_cost": info["transaction_cost"],
                "turnover": info["turnover"],
                "step_return": info["step_return"],
                "net_return": info["net_return"],
                "log_return": info["log_return"],
                "learning_reward": info["learning_reward"],
                "reward_mode": info["reward_mode"],
                "reward_scale": info["reward_scale"],
                "cash": info["cash"],
                "shares": info["shares"],
            }
        )
        done = terminated or truncated

    daily_df = pd.DataFrame(records)
    metrics = compute_portfolio_metrics(
        daily_df=daily_df,
        initial_cash=env.initial_cash,
        cost_rate=env.cost_rate,
        risk_free_rate_annual=risk_free_rate_annual,
    )
    return daily_df, metrics


def replay_action_sequence(
    df: pd.DataFrame,
    features: np.ndarray,
    target_weights: np.ndarray | list[float],
    initial_cash: float = 100_000.0,
    cost_rate: float = 0.001,
    liquidate_at_end: bool = True,
    risk_free_rate_annual: float = 0.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Replay a fixed target-weight sequence under a specified cost rate for cost attribution.

    NOTE: This is fixed-action-sequence cost sensitivity analysis, NOT a policy retrained
    under `cost_rate`.
    """
    weights = [float(w) for w in target_weights]
    env = SpyTradingEnv(
        df=df,
        features=features,
        initial_cash=initial_cash,
        cost_rate=cost_rate,
        liquidate_at_end=liquidate_at_end,
        reward_mode="simple",
        reward_scale=1.0,
    )
    if len(weights) != env.num_steps:
        raise ValueError(f"Expected {env.num_steps} target weights, got {len(weights)}")

    step_idx = {"i": 0}

    def fixed_seq_policy(_obs: np.ndarray) -> float:
        w = weights[step_idx["i"]]
        step_idx["i"] += 1
        return w

    return evaluate_policy(
        env=env,
        policy_fn=fixed_seq_policy,
        seed=0,
        risk_free_rate_annual=risk_free_rate_annual,
    )


def evaluate_constant_exposure(
    df: pd.DataFrame,
    features: np.ndarray,
    weight: float,
    initial_cash: float = 100_000.0,
    cost_rate: float = 0.001,
    liquidate_at_end: bool = True,
    risk_free_rate_annual: float = 0.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate a constant-weight strategy matching a model's validation mean weight (post-hoc diagnostic)."""
    w_clamped = float(np.clip(weight, 0.0, 1.0))
    env = SpyTradingEnv(
        df=df,
        features=features,
        initial_cash=initial_cash,
        cost_rate=cost_rate,
        liquidate_at_end=liquidate_at_end,
        reward_mode="simple",
        reward_scale=1.0,
    )
    return evaluate_policy(
        env=env,
        policy_fn=lambda _obs: w_clamped,
        seed=0,
        risk_free_rate_annual=risk_free_rate_annual,
    )


def compute_vix_regime_metrics(
    daily_df: pd.DataFrame,
    vix_threshold: float = 20.0,
    risk_free_rate_annual: float = 0.0,
) -> dict[str, Any]:
    """Compute High-VIX (VIX >= threshold) vs Low-VIX (VIX < threshold) regime breakdown."""
    if "vix_close" not in daily_df.columns or daily_df["vix_close"].isna().all():
        return {"threshold": float(vix_threshold), "high_vix": None, "low_vix": None}

    rf_daily = risk_free_rate_annual / TRADING_DAYS_PER_YEAR
    regimes: dict[str, Any] = {"threshold": float(vix_threshold)}
    masks = {
        "high_vix": daily_df["vix_close"] >= vix_threshold,
        "low_vix": daily_df["vix_close"] < vix_threshold,
    }
    for name, mask in masks.items():
        sub = daily_df.loc[mask]
        n = len(sub)
        if n == 0:
            regimes[name] = {
                "num_days": 0,
                "cumulative_return": 0.0,
                "annualized_return": 0.0,
                "sharpe_ratio": 0.0,
                "max_drawdown": 0.0,
                "avg_actual_weight": 0.0,
                "avg_daily_turnover": 0.0,
                "mean_vix": float("nan"),
            }
            continue

        rets = sub["step_return"].to_numpy(dtype=np.float64)
        cum_growth = float(np.prod(1.0 + rets))
        cum_ret = cum_growth - 1.0
        ann_ret = (cum_growth ** (TRADING_DAYS_PER_YEAR / n) - 1.0) if cum_growth > 0 else -1.0
        ret_std = float(np.std(rets, ddof=1)) if n > 1 else 0.0
        sharpe = (float(np.mean(rets - rf_daily)) / ret_std) * np.sqrt(TRADING_DAYS_PER_YEAR) if ret_std > 1e-12 else 0.0

        # Regime-only compounded equity curve for regime max drawdown
        eq = np.concatenate([[1.0], np.cumprod(1.0 + rets)])
        dd = (eq / np.maximum.accumulate(eq)) - 1.0
        regimes[name] = {
            "num_days": int(n),
            "cumulative_return": float(cum_ret),
            "annualized_return": float(ann_ret),
            "sharpe_ratio": float(sharpe),
            "max_drawdown": float(np.min(dd)),
            "avg_actual_weight": float(sub["actual_weight"].mean()),
            "avg_daily_turnover": float(sub["turnover"].mean()),
            "mean_vix": float(sub["vix_close"].mean()),
        }
    return regimes


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
