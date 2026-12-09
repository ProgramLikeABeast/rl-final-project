"""Unit tests for SPY+VIX+q_t causal features, drawdown state/penalty, and SpyTradingEnv anti-leakage."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from stable_baselines3.common.env_checker import check_env

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluation import compute_vix_regime_metrics, evaluate_policy
from features import (
    MARKET_FEATURE_COLUMNS,
    MARKET_PRED_FEATURE_COLUMNS,
    VALID_FEATURE_SETS,
    compute_causal_features,
    compute_vix_features,
    prepare_split_dataset,
)
from generate_predictions import compute_causal_up_probabilities
from trading_env import SpyTradingEnv, compute_drawdown, compute_net_return, compute_reward


def make_synthetic_df(
    opens: list[float],
    closes: list[float] | None = None,
    vix: list[float] | None = None,
) -> pd.DataFrame:
    n = len(opens)
    closes = closes or opens
    dates = pd.date_range("2023-01-02", periods=n, freq="B").strftime("%Y-%m-%d")
    highs = [max(o, c) * 1.01 for o, c in zip(opens, closes)]
    lows = [min(o, c) * 0.99 for o, c in zip(opens, closes)]
    vix_vals = vix if vix is not None else [18.0 + 0.1 * (i % 7) for i in range(n)]
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": closes,
            "Volume": [1_000_000.0] * n,
            "VIX_Close": vix_vals,
        }
    )


def test_sb3_check_env_and_shapes() -> None:
    df = make_synthetic_df([100.0, 102.0, 101.0, 105.0, 104.0])
    feats = np.zeros((len(df), 4), dtype=np.float32)
    env = SpyTradingEnv(df=df, features=feats, initial_cash=10_000.0, cost_rate=0.001)
    check_env(env, warn=True)
    obs, _ = env.reset(seed=42)
    # 4 market features + 3 account features [weight, cash_ratio, drawdown] = 7
    assert obs.shape == (7,)
    assert obs.dtype == np.float32
    assert obs[-1] == pytest.approx(0.0, abs=1e-12)


def test_compute_drawdown_function_and_validation() -> None:
    assert compute_drawdown(100_000.0, 100_000.0) == pytest.approx(0.0, abs=1e-12)
    assert compute_drawdown(110_000.0, 100_000.0) == pytest.approx(0.0, abs=1e-12)
    assert compute_drawdown(90_000.0, 100_000.0) == pytest.approx(0.10, rel=1e-12)
    assert compute_drawdown(75_000.0, 120_000.0) == pytest.approx(0.375, rel=1e-12)
    assert compute_drawdown(0.0, 100_000.0) == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(ValueError):
        compute_drawdown(100.0, 0.0)
    with pytest.raises(ValueError):
        compute_drawdown(float("nan"), 100.0)


def test_all_cash_keeps_nav_constant() -> None:
    df = make_synthetic_df([100.0, 110.0, 90.0, 120.0, 80.0])
    feats = np.zeros((len(df), 3), dtype=np.float32)
    env = SpyTradingEnv(df=df, features=feats, initial_cash=100_000.0, cost_rate=0.001, reward_mode="log")
    env.reset()
    done = False
    while not done:
        obs, reward, terminated, truncated, info = env.step(np.array([0.0], dtype=np.float32))
        assert reward == pytest.approx(0.0, abs=1e-12)
        assert info["fee"] == pytest.approx(0.0, abs=1e-12)
        assert info["nav"] == pytest.approx(100_000.0, abs=1e-9)
        assert info["drawdown"] == pytest.approx(0.0, abs=1e-12)
        assert obs[-1] == pytest.approx(0.0, abs=1e-12)
        done = terminated or truncated


def test_zero_cost_buy_and_hold_matches_open_to_open_return() -> None:
    opens = [100.0, 105.0, 110.0, 126.0]
    df = make_synthetic_df(opens)
    feats = np.zeros((len(df), 2), dtype=np.float32)
    env = SpyTradingEnv(df=df, features=feats, initial_cash=100_000.0, cost_rate=0.0, reward_mode="simple")
    env.reset()
    rewards = []
    done = False
    while not done:
        _, r, terminated, truncated, info = env.step(np.array([1.0], dtype=np.float32))
        rewards.append(r)
        done = terminated or truncated

    expected_nav = 100_000.0 * (opens[-1] / opens[1])
    assert info["nav"] == pytest.approx(expected_nav, rel=1e-10)
    assert np.prod([1.0 + r for r in rewards]) == pytest.approx(expected_nav / 100_000.0, rel=1e-10)


def test_constant_price_rebalance_charges_exact_fee() -> None:
    df = make_synthetic_df([100.0, 100.0, 100.0, 100.0])
    feats = np.zeros((len(df), 2), dtype=np.float32)
    c = 0.001
    env = SpyTradingEnv(df=df, features=feats, initial_cash=10_000.0, cost_rate=c, reward_mode="simple")
    env.reset()

    expected_s1 = 5000.0 / (1.0 + 0.5 * c)
    expected_fee0 = c * expected_s1
    expected_nav0 = 10_000.0 - expected_fee0
    _, r0, _, trunc0, info0 = env.step(np.array([0.5], dtype=np.float32))
    assert not trunc0
    assert info0["fee"] == pytest.approx(expected_fee0, rel=1e-10)
    assert info0["nav"] == pytest.approx(expected_nav0, rel=1e-10)
    assert info0["actual_weight"] == pytest.approx(0.5, abs=1e-12)
    assert r0 == pytest.approx((expected_nav0 - 10_000.0) / 10_000.0, rel=1e-10)

    expected_fee1 = c * expected_s1
    expected_nav1 = expected_nav0 - expected_fee1
    _, r1, _, trunc1, info1 = env.step(np.array([0.0], dtype=np.float32))
    assert trunc1
    assert info1["fee"] == pytest.approx(expected_fee1, rel=1e-10)
    assert info1["nav"] == pytest.approx(expected_nav1, rel=1e-10)
    assert (1.0 + r0) * (1.0 + r1) == pytest.approx(expected_nav1 / 10_000.0, rel=1e-10)


def test_hand_calculated_price_change_rebalance_and_final_liquidation() -> None:
    df = make_synthetic_df([95.0, 100.0, 120.0, 120.0])
    feats = np.zeros((len(df), 2), dtype=np.float32)
    c = 0.001
    v0 = 10_000.0
    env = SpyTradingEnv(
        df=df, features=feats, initial_cash=v0, cost_rate=c, liquidate_at_end=True, reward_mode="simple"
    )
    env.reset()

    s1 = (0.5 * v0) / (1.0 + 0.5 * c)
    fee0 = c * s1
    shares0 = s1 / 100.0
    cash0 = v0 - s1 - fee0
    nav1 = cash0 + shares0 * 120.0

    _, r0, _, trunc0, info0 = env.step(np.array([0.5], dtype=np.float32))
    assert not trunc0
    assert info0["nav"] == pytest.approx(nav1, rel=1e-10)
    assert r0 == pytest.approx((nav1 - v0) / v0, rel=1e-10)

    old_s = shares0 * 120.0
    s2 = 0.5 * (nav1 - c * old_s) / (1.0 - 0.5 * c)
    trade_fee1 = c * (old_s - s2)
    shares1 = s2 / 120.0
    cash1 = nav1 - s2 - trade_fee1
    liq_notional = shares1 * 120.0
    liq_fee = c * liq_notional
    nav2 = cash1 + liq_notional - liq_fee

    _, r1, _, trunc1, info1 = env.step(np.array([0.5], dtype=np.float32))
    assert trunc1
    assert info1["shares"] == pytest.approx(0.0, abs=1e-12)
    assert info1["fee"] == pytest.approx(trade_fee1 + liq_fee, rel=1e-10)
    assert info1["nav"] == pytest.approx(nav2, rel=1e-10)
    assert (1.0 + r0) * (1.0 + r1) == pytest.approx(nav2 / v0, rel=1e-10)


def test_drawdown_penalty_reward_math_and_accounting_invariance() -> None:
    # Exact check of Proposal Eq. (2): log(V_{t+1}/V_t) - lambda * max(0, d_{t+1} - d_t)
    r_drop = compute_reward(
        100_000.0, 90_000.0, reward_mode="log", reward_scale=1.0,
        drawdown_before=0.0, drawdown_after=0.10, drawdown_penalty_lambda=2.0,
    )
    assert r_drop == pytest.approx(np.log(0.90) - 2.0 * 0.10, rel=1e-12)

    # Recovery (drawdown shrinks from 0.10 -> 0.05) incurs ZERO drawdown penalty
    r_rec = compute_reward(
        90_000.0, 95_000.0, reward_mode="log", reward_scale=1.0,
        drawdown_before=0.10, drawdown_after=0.05, drawdown_penalty_lambda=2.0,
    )
    assert r_rec == pytest.approx(np.log(95_000.0 / 90_000.0), rel=1e-12)

    with pytest.raises(ValueError):
        compute_reward(100.0, 90.0, drawdown_penalty_lambda=-0.5)

    # Verify drawdown penalty changes ONLY learning_reward, NEVER NAV/shares/fees/drawdown state!
    opens = [100.0, 100.0, 110.0, 99.0, 95.0, 105.0]
    closes = [100.0, 105.0, 108.0, 96.0, 97.0, 106.0]
    df = make_synthetic_df(opens, closes)
    feats = np.zeros((len(df), 3), dtype=np.float32)
    actions = [1.0, 1.0, 1.0, 0.5]

    e0 = SpyTradingEnv(df, feats, cost_rate=0.001, reward_mode="log", drawdown_penalty_lambda=0.0)
    e2 = SpyTradingEnv(df, feats, cost_rate=0.001, reward_mode="log", drawdown_penalty_lambda=2.0)
    o0, _ = e0.reset(seed=42)
    o2, _ = e2.reset(seed=42)
    np.testing.assert_allclose(o0, o2, atol=1e-12)

    saw_positive_dd_increase = False
    for a in actions:
        o0, r0, _, _, i0 = e0.step(np.array([a], dtype=np.float32))
        o2, r2, _, _, i2 = e2.step(np.array([a], dtype=np.float32))
        np.testing.assert_allclose(o0, o2, atol=1e-12)
        for key in ("nav_before", "nav_after", "fee", "actual_weight", "drawdown_before", "drawdown_after"):
            assert i0[key] == pytest.approx(i2[key], rel=1e-12, abs=1e-12)
        assert r2 == pytest.approx(r0 - 2.0 * i2["drawdown_increase"], rel=1e-12)
        if i2["drawdown_increase"] > 0.0:
            saw_positive_dd_increase = True
    assert saw_positive_dd_increase


def test_reward_and_obs_drawdown_have_no_future_leakage() -> None:
    opens1 = [100.0, 102.0, 105.0, 103.0, 110.0, 120.0]
    closes1 = [101.0, 103.0, 104.0, 106.0, 112.0, 121.0]
    # Mutate step 0's settlement price Open[2] AND all t>=2 prices:
    # next_obs at t=1 (using Close[1]) MUST remain invariant to Open[2]!
    opens2 = [100.0, 102.0, 500.0, 999.0, 888.0, 777.0]
    closes2 = [101.0, 103.0, 490.0, 990.0, 880.0, 770.0]

    df1 = make_synthetic_df(opens1, closes1)
    df2 = make_synthetic_df(opens2, closes2)
    feats = np.zeros((len(opens1), 2), dtype=np.float32)

    e1 = SpyTradingEnv(df1, feats, reward_mode="log", drawdown_penalty_lambda=1.5)
    e2 = SpyTradingEnv(df2, feats, reward_mode="log", drawdown_penalty_lambda=1.5)
    e1.reset(seed=42)
    e2.reset(seed=42)

    # Step 0 decides t=0, executes Open[1]=102, next_obs is at Close[1]=103 -> must be identical despite Open[2]=500!
    o1_1, _, _, _, _ = e1.step(np.array([0.8], dtype=np.float32))
    o2_1, _, _, _, _ = e2.step(np.array([0.8], dtype=np.float32))
    np.testing.assert_allclose(o1_1, o2_1, atol=1e-12)

    # Mutating t>=3 must not affect step 0 reward or settlement NAV either
    df3 = make_synthetic_df(opens1[:3] + [999.0, 888.0, 777.0], closes1[:3] + [990.0, 880.0, 770.0])
    e1 = SpyTradingEnv(df1, feats, reward_mode="log", drawdown_penalty_lambda=1.5)
    e3 = SpyTradingEnv(df3, feats, reward_mode="log", drawdown_penalty_lambda=1.5)
    e1.reset(seed=42)
    e3.reset(seed=42)
    o1_1, r1, _, _, i1 = e1.step(np.array([0.7], dtype=np.float32))
    o3_1, r3, _, _, i3 = e3.step(np.array([0.7], dtype=np.float32))
    assert r1 == pytest.approx(r3, rel=1e-12)
    assert i1["nav_after"] == pytest.approx(i3["nav_after"], rel=1e-12)
    np.testing.assert_allclose(o1_1, o3_1, atol=1e-12)


def test_market_vix_and_pred_features_strictly_causal() -> None:
    assert VALID_FEATURE_SETS == ("market", "market_pred")
    rng = np.random.default_rng(77)
    n = 160
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, size=n)))
    vix_vals = 15.0 + np.abs(rng.normal(0.0, 4.0, size=n))
    df1 = make_synthetic_df(prices.tolist(), (prices * 1.001).tolist(), vix=vix_vals.tolist())
    df1["Volume"] = rng.uniform(5e5, 2e6, size=n)

    vix_df1 = df1[["Date", "VIX_Close"]].rename(columns={"VIX_Close": "Close"})
    pred1 = compute_causal_up_probabilities(df1, vix_df1, min_train_samples=40, refit_every=10)

    # Mutate all SPY + VIX data strictly after index 100
    df2 = df1.copy()
    df2.loc[101:, ["Open", "High", "Low", "Close", "Volume", "VIX_Close"]] *= 3.5
    vix_df2 = df2[["Date", "VIX_Close"]].rename(columns={"VIX_Close": "Close"})
    pred2 = compute_causal_up_probabilities(df2, vix_df2, min_train_samples=40, refit_every=10)

    # 1. q_t must be 100% invariant up to index 100
    np.testing.assert_allclose(
        pred1["pred_up_prob"].iloc[:101].to_numpy(),
        pred2["pred_up_prob"].iloc[:101].to_numpy(),
        equal_nan=True,
        atol=1e-12,
    )

    # 2. Both feature_set='market' (21) and 'market_pred' (22) must be invariant up to index 100
    f1_m = compute_causal_features(df1, feature_set="market")
    f2_m = compute_causal_features(df2, feature_set="market")
    assert list(f1_m.columns) == list(MARKET_FEATURE_COLUMNS)
    assert f1_m.shape[1] == 21
    np.testing.assert_allclose(f1_m.iloc[:101].to_numpy(), f2_m.iloc[:101].to_numpy(), equal_nan=True, atol=1e-12)

    f1_mp = compute_causal_features(df1, feature_set="market_pred", pred_df=pred1)
    f2_mp = compute_causal_features(df2, feature_set="market_pred", pred_df=pred2)
    assert list(f1_mp.columns) == list(MARKET_PRED_FEATURE_COLUMNS)
    assert f1_mp.shape[1] == 22
    np.testing.assert_allclose(f1_mp.iloc[:101].to_numpy(), f2_mp.iloc[:101].to_numpy(), equal_nan=True, atol=1e-12)


def test_real_spy_vix_pred_splits_disjoint_finite_and_vix_regimes() -> None:
    raw_csv = Path("data/raw/spy_daily_raw.csv")
    vix_csv = Path("data/raw/vix_daily_raw.csv")
    pred_csv = Path("data/processed/spy_up_prob.csv")
    if not (raw_csv.is_file() and vix_csv.is_file() and pred_csv.is_file()):
        pytest.skip("Real SPY/VIX/prediction CSVs not present")

    tr_m_df, tr_m_x, sc_m = prepare_split_dataset(raw_csv, split="train", feature_set="market")
    va_m_df, va_m_x, _ = prepare_split_dataset(raw_csv, split="val", scaler=sc_m, feature_set="market")
    te_m_df, te_m_x, _ = prepare_split_dataset(raw_csv, split="test", scaler=sc_m, feature_set="market")

    tr_p_df, tr_p_x, sc_p = prepare_split_dataset(raw_csv, split="train", feature_set="market_pred")
    va_p_df, va_p_x, _ = prepare_split_dataset(raw_csv, split="val", scaler=sc_p, feature_set="market_pred")
    te_p_df, te_p_x, _ = prepare_split_dataset(raw_csv, split="test", scaler=sc_p, feature_set="market_pred")

    assert tr_m_x.shape[1] == 21
    assert tr_p_x.shape == (len(tr_m_x), 22)
    assert va_p_x.shape == (len(va_m_x), 22)
    assert te_p_x.shape == (len(te_m_x), 22)
    assert list(tr_m_df["Date"]) == list(tr_p_df["Date"])
    assert list(va_m_df["Date"]) == list(va_p_df["Date"])
    assert list(te_m_df["Date"]) == list(te_p_df["Date"])

    assert tr_m_df["Date"].max() < va_m_df["Date"].min()
    assert va_m_df["Date"].max() < te_m_df["Date"].min()
    assert np.isfinite(tr_p_x).all() and np.isfinite(va_p_x).all() and np.isfinite(te_p_x).all()

    env_m = SpyTradingEnv(tr_m_df, tr_m_x)
    env_p = SpyTradingEnv(tr_p_df, tr_p_x)
    assert env_m.observation_space.shape == (24,)
    assert env_p.observation_space.shape == (25,)
    check_env(env_p, warn=True)

    # VIX regime evaluation sanity check on validation Buy & Hold
    va_env = SpyTradingEnv(va_m_df, va_m_x, cost_rate=0.001)
    daily_df, _ = evaluate_policy(va_env, lambda _obs: 1.0, seed=42)
    regimes = compute_vix_regime_metrics(daily_df, vix_threshold=20.0)
    assert regimes["high_vix"]["num_days"] > 0
    assert regimes["low_vix"]["num_days"] > 0
    assert regimes["high_vix"]["num_days"] + regimes["low_vix"]["num_days"] == len(daily_df)
