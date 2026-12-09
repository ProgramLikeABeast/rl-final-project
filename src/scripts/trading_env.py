"""Gymnasium continuous position-sizing environment for single-asset SPY trading.

Execution & accounting timeline (zero future leakage):
- At decision step t (after Close[t]):
  - Observation s_t = (x_t, [q_t], w_t, cash_ratio_t, d_t) contains causal market
    features up to Close[t] plus current account weight, cash ratio, and current
    drawdown d_t = 1 - V_t / max_{j <= t} V_j valued strictly at Close[t]
    (never uses Open[t+1] or Open[t+2]).
  - Agent outputs target SPY weight w_target in [0.0, 1.0].
- At Open[t+1] (next trading day open):
  - Mark existing holdings to market: pre_trade_nav = cash + shares * Open[t+1].
  - Overnight return accrues to prior holdings; price drift updates actual weight.
  - Rebalance to target weight w_target with one-way transaction cost `cost_rate`
    applied to actual dollar traded notional |S_new - S_old|, solving exactly so
    S_new / (pre_trade_nav - fee) == w_target and cash >= 0.
- Hold from Open[t+1] to Open[t+2]:
  - Settle portfolio value at Open[t+2]: next_nav = cash + shares * Open[t+2].
  - On the final step of the episode, liquidate remaining shares at Open[t+2]
    and pay `cost_rate` on liquidation notional (if `liquidate_at_end=True`).
  - Reward (Proposal Eq. 2):
      r_{t+1} = reward_scale * (log(V_{t+1} / V_t) - lambda * max(0, d_{t+1} - d_t))
    (or simple net return when reward_mode='simple').
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd


VALID_REWARD_MODES = ("simple", "log")


def compute_drawdown(nav: float, peak_nav: float) -> float:
    """Compute current portfolio drawdown d_t = 1 - V_t / max_{j <= t} V_j in [0, 1].

    Pure helper function usable both for the state observation d_t and the reward
    drawdown-increase penalty max(0, d_{t+1} - d_t).
    """
    if not (np.isfinite(nav) and np.isfinite(peak_nav)):
        raise ValueError(f"nav and peak_nav must be finite: nav={nav}, peak_nav={peak_nav}")
    if peak_nav <= 0.0:
        raise ValueError(f"peak_nav must be strictly positive, got {peak_nav}")
    if nav <= 0.0:
        return 1.0
    effective_peak = max(float(peak_nav), float(nav))
    dd = 1.0 - (float(nav) / effective_peak)
    return float(np.clip(dd, 0.0, 1.0))


def compute_net_return(nav_before: float, nav_after: float) -> float:
    """Compute exact simple net return over a valuation interval without altering accounting."""
    if not (np.isfinite(nav_before) and np.isfinite(nav_after)):
        raise ValueError(f"NAV values must be finite: nav_before={nav_before}, nav_after={nav_after}")
    if nav_before <= 0.0:
        raise ValueError(f"nav_before must be strictly positive, got {nav_before}")
    return float((nav_after / nav_before) - 1.0)


def compute_reward(
    nav_before: float,
    nav_after: float,
    reward_mode: str = "log",
    reward_scale: float = 1.0,
    drawdown_before: float = 0.0,
    drawdown_after: float = 0.0,
    drawdown_penalty_lambda: float = 0.0,
) -> float:
    """Pure reward calculation from realized interval NAVs and drawdowns (Proposal Eq. 2).

    Never modifies positions, trades, fees, or NAV. Supports:
    - reward_mode='log':    reward_scale * (log(V_{t+1} / V_t) - lambda * max(0, d_{t+1} - d_t))
    - reward_mode='simple': reward_scale * (net_return - lambda * max(0, d_{t+1} - d_t))
    """
    if reward_mode not in VALID_REWARD_MODES:
        raise ValueError(f"Unsupported reward_mode '{reward_mode}'; expected one of {VALID_REWARD_MODES}")
    if not np.isfinite(reward_scale) or reward_scale <= 0.0:
        raise ValueError(f"reward_scale must be finite and strictly positive, got {reward_scale}")
    if not np.isfinite(drawdown_penalty_lambda) or drawdown_penalty_lambda < 0.0:
        raise ValueError(
            f"drawdown_penalty_lambda must be finite and >= 0, got {drawdown_penalty_lambda}"
        )
    if not (np.isfinite(drawdown_before) and np.isfinite(drawdown_after)):
        raise ValueError(
            f"drawdown_before and drawdown_after must be finite: {drawdown_before}, {drawdown_after}"
        )

    net_return = compute_net_return(nav_before, nav_after)
    dd_increase = max(0.0, float(drawdown_after) - float(drawdown_before))
    dd_penalty = float(drawdown_penalty_lambda) * dd_increase

    if reward_mode == "simple":
        return float(reward_scale * (net_return - dd_penalty))

    if nav_after <= 0.0:
        raise ValueError(
            f"Log reward requires strictly positive nav_after (bankruptcy/non-positive NAV: {nav_after})"
        )
    return float(reward_scale * (np.log1p(net_return) - dd_penalty))


class SpyTradingEnv(gym.Env):
    """Single-asset continuous position-sizing environment for SPY."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        df: pd.DataFrame,
        features: np.ndarray,
        initial_cash: float = 100_000.0,
        cost_rate: float = 0.001,
        liquidate_at_end: bool = True,
        reward_mode: str = "log",
        reward_scale: float = 1.0,
        drawdown_penalty_lambda: float = 0.0,
    ) -> None:
        super().__init__()
        if len(df) != len(features):
            raise ValueError(f"df length ({len(df)}) != features length ({len(features)})")
        if len(df) < 3:
            raise ValueError("Environment requires at least 3 trading days (t, t+1, t+2).")
        if initial_cash <= 0:
            raise ValueError("initial_cash must be positive.")
        if cost_rate < 0 or cost_rate >= 0.5:
            raise ValueError("cost_rate must be in [0, 0.5).")
        if reward_mode not in VALID_REWARD_MODES:
            raise ValueError(f"Unsupported reward_mode '{reward_mode}'; expected one of {VALID_REWARD_MODES}")
        if not np.isfinite(reward_scale) or reward_scale <= 0.0:
            raise ValueError(f"reward_scale must be finite and strictly positive, got {reward_scale}")
        if not np.isfinite(drawdown_penalty_lambda) or drawdown_penalty_lambda < 0.0:
            raise ValueError(
                f"drawdown_penalty_lambda must be finite and >= 0, got {drawdown_penalty_lambda}"
            )

        self.dates = df["Date"].astype(str).to_numpy()
        self.opens = df["Open"].to_numpy(dtype=np.float64)
        self.closes = df["Close"].to_numpy(dtype=np.float64)
        self.vix_closes = (
            df["VIX_Close"].to_numpy(dtype=np.float64) if "VIX_Close" in df.columns else None
        )
        self.features = np.asarray(features, dtype=np.float32)

        if not np.isfinite(self.opens).all() or not np.isfinite(self.closes).all():
            raise ValueError("Prices must be finite.")
        if not np.isfinite(self.features).all():
            raise ValueError("Features must be finite.")

        self.initial_cash = float(initial_cash)
        self.cost_rate = float(cost_rate)
        self.liquidate_at_end = bool(liquidate_at_end)
        self.reward_mode = str(reward_mode)
        self.reward_scale = float(reward_scale)
        self.drawdown_penalty_lambda = float(drawdown_penalty_lambda)

        # Valid decision indices are t = 0, ..., len(df) - 3
        # Execution is at t + 1, settlement is at t + 2.
        self.num_steps = len(df) - 2
        self.n_market_features = int(self.features.shape[1])

        # Account state: [weight w_t, cash_ratio_t, drawdown d_t]
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.n_market_features + 3,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=np.array([0.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            shape=(1,),
            dtype=np.float32,
        )

        self.t: int = 0
        self.cash: float = self.initial_cash
        self.shares: float = 0.0
        self.nav: float = self.initial_cash
        # Separate peak trackers so _get_obs(idx) NEVER leaks Open[idx+1] or Open[idx+2]:
        self.close_peak_nav: float = self.initial_cash
        self.settle_peak_nav: float = self.initial_cash

    def _get_obs(self, idx: int) -> np.ndarray:
        """Build observation at decision index `idx` using Close[idx] only."""
        close_price = self.closes[idx]
        stock_val = self.shares * close_price
        nav_close = self.cash + stock_val
        if nav_close > 0:
            weight = stock_val / nav_close
            cash_ratio = self.cash / nav_close
        else:
            weight = 0.0
            cash_ratio = 0.0
        self.close_peak_nav = max(self.close_peak_nav, nav_close)
        drawdown_close = compute_drawdown(nav_close, self.close_peak_nav)
        account_state = np.array([weight, cash_ratio, drawdown_close], dtype=np.float32)
        return np.concatenate([self.features[idx], account_state], axis=0).astype(np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.t = 0
        self.cash = self.initial_cash
        self.shares = 0.0
        self.nav = self.initial_cash
        self.close_peak_nav = self.initial_cash
        self.settle_peak_nav = self.initial_cash
        obs = self._get_obs(self.t)
        info = {
            "decision_date": str(self.dates[self.t]),
            "nav": float(self.nav),
            "cash": float(self.cash),
            "shares": float(self.shares),
            "drawdown": 0.0,
        }
        return obs, info

    def _rebalance(self, exec_price: float, target_weight: float) -> tuple[float, float, float, float]:
        """Rebalance portfolio at `exec_price` to `target_weight` net of transaction cost.

        Returns (pre_trade_nav, post_trade_nav, trade_notional, fee).
        """
        old_stock_val = self.shares * exec_price
        pre_trade_nav = self.cash + old_stock_val
        if pre_trade_nav <= 0.0:
            self.shares = 0.0
            self.cash = 0.0
            return pre_trade_nav, 0.0, 0.0, 0.0

        c = self.cost_rate
        w = target_weight
        if w * pre_trade_nav >= old_stock_val:
            # Buying shares: S1 = w * (V0 - c * (S1 - S0))
            new_stock_val = w * (pre_trade_nav + c * old_stock_val) / (1.0 + w * c)
        else:
            # Selling shares: S1 = w * (V0 - c * (S0 - S1))
            new_stock_val = w * (pre_trade_nav - c * old_stock_val) / (1.0 - w * c)

        trade_notional = abs(new_stock_val - old_stock_val)
        fee = c * trade_notional
        new_shares = new_stock_val / exec_price
        new_cash = pre_trade_nav - new_stock_val - fee
        if -1e-9 < new_cash < 0.0:
            new_cash = 0.0

        self.shares = float(new_shares)
        self.cash = float(new_cash)
        post_trade_nav = self.cash + self.shares * exec_price
        return pre_trade_nav, post_trade_nav, trade_notional, fee

    def step(
        self, action: np.ndarray | float
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.t >= self.num_steps:
            raise RuntimeError("Episode already ended; call reset() before step().")

        raw_action = float(np.asarray(action, dtype=np.float64).reshape(-1)[0])
        if not np.isfinite(raw_action):
            raise ValueError(f"Non-finite action received: {raw_action}")
        target_weight = float(np.clip(raw_action, 0.0, 1.0))

        decision_idx = self.t
        exec_idx = self.t + 1
        settle_idx = self.t + 2

        exec_price = float(self.opens[exec_idx])
        settle_price = float(self.opens[settle_idx])

        old_stock_val = self.shares * exec_price
        pre_trade_nav_check = self.cash + old_stock_val
        weight_before_rebalance = (
            old_stock_val / pre_trade_nav_check if pre_trade_nav_check > 0 else 0.0
        )

        pre_trade_nav, post_trade_nav, trade_notional, fee = self._rebalance(
            exec_price, target_weight
        )
        actual_weight_after_trade = (
            (self.shares * exec_price) / post_trade_nav if post_trade_nav > 0 else 0.0
        )

        # Compute next observation at decision index `exec_idx` using ONLY Close[exec_idx]
        # (and close_peak_nav) BEFORE reading settle_price at Open[settle_idx] — zero future leakage!
        next_obs = self._get_obs(exec_idx)
        obs_drawdown_close = float(next_obs[-1])

        # Hold from Open[exec_idx] to Open[settle_idx]
        next_nav = self.cash + self.shares * settle_price

        is_last_step = (self.t + 1) >= self.num_steps
        liq_notional = 0.0
        liq_fee = 0.0
        if is_last_step and self.liquidate_at_end and self.shares > 0.0:
            liq_notional = self.shares * settle_price
            liq_fee = self.cost_rate * liq_notional
            self.cash = self.cash + liq_notional - liq_fee
            self.shares = 0.0
            next_nav = self.cash

        total_notional = trade_notional + liq_notional
        total_fee = fee + liq_fee
        turnover = total_notional / pre_trade_nav if pre_trade_nav > 0 else 0.0

        # Drawdown tracking on settled open-to-open NAV for Proposal Eq. (2)
        self.settle_peak_nav = max(self.settle_peak_nav, pre_trade_nav)
        dd_before = compute_drawdown(pre_trade_nav, self.settle_peak_nav)
        self.settle_peak_nav = max(self.settle_peak_nav, next_nav)
        dd_after = compute_drawdown(next_nav, self.settle_peak_nav)
        dd_increase = max(0.0, dd_after - dd_before)
        dd_penalty = self.drawdown_penalty_lambda * dd_increase

        net_return = compute_net_return(pre_trade_nav, next_nav) if pre_trade_nav > 0 else 0.0
        log_return = float(np.log1p(net_return)) if (pre_trade_nav > 0 and next_nav > 0) else float("-inf")
        if pre_trade_nav > 0 and (self.reward_mode == "simple" or next_nav > 0):
            learning_reward = compute_reward(
                nav_before=pre_trade_nav,
                nav_after=next_nav,
                reward_mode=self.reward_mode,
                reward_scale=self.reward_scale,
                drawdown_before=dd_before,
                drawdown_after=dd_after,
                drawdown_penalty_lambda=self.drawdown_penalty_lambda,
            )
        else:
            # Explicit bankruptcy handling without arbitrary epsilon masking
            learning_reward = float(self.reward_scale * (net_return - dd_penalty))

        self.nav = float(next_nav)
        self.t += 1

        terminated = bool(self.nav <= 0.0)
        truncated = bool(is_last_step and not terminated)

        vix_val = float(self.vix_closes[decision_idx]) if self.vix_closes is not None else float("nan")

        info: dict[str, Any] = {
            "decision_date": str(self.dates[decision_idx]),
            "exec_date": str(self.dates[exec_idx]),
            "settle_date": str(self.dates[settle_idx]),
            "exec_price": exec_price,
            "settle_price": settle_price,
            "vix_close": vix_val,
            "target_weight": target_weight,
            "target_position": target_weight,
            "weight_before_rebalance": float(weight_before_rebalance),
            "actual_weight": float(actual_weight_after_trade),
            "actual_position": float(actual_weight_after_trade),
            "pre_trade_nav": float(pre_trade_nav),
            "nav_before": float(pre_trade_nav),
            "post_trade_nav": float(post_trade_nav),
            "nav": float(self.nav),
            "nav_after": float(self.nav),
            "cash": float(self.cash),
            "shares": float(self.shares),
            "trade_notional": float(total_notional),
            "fee": float(total_fee),
            "transaction_cost": float(total_fee),
            "turnover": float(turnover),
            "drawdown": float(dd_after),
            "drawdown_before": float(dd_before),
            "drawdown_after": float(dd_after),
            "drawdown_increase": float(dd_increase),
            "drawdown_penalty": float(dd_penalty),
            "drawdown_penalty_lambda": float(self.drawdown_penalty_lambda),
            "obs_drawdown_close": obs_drawdown_close,
            "step_return": float(net_return),
            "net_return": float(net_return),
            "log_return": float(log_return),
            "learning_reward": float(learning_reward),
            "reward_mode": self.reward_mode,
            "reward_scale": float(self.reward_scale),
        }
        return next_obs, float(learning_reward), terminated, truncated, info
