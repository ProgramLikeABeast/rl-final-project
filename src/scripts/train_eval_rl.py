"""Train and evaluate SB3 SAC or PPO on SPY daily continuous position sizing.

Backward-compatible with Round 1 defaults while supporting Round 2 isolated outputs,
selectable reward_mode/reward_scale, no-overwrite safety, and rich training diagnostics.
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
import time
import traceback
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import stable_baselines3 as sb3
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
import torch
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
ROUND_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluation import compute_vix_regime_metrics, evaluate_policy, save_json
from features import VALID_FEATURE_SETS, prepare_split_dataset
from trading_env import SpyTradingEnv


class SymmetricActionWrapper(gym.ActionWrapper):
    """Map symmetric Box([-1, 1]) actions linearly into target SPY weight [0, 1]."""

    def __init__(self, env: SpyTradingEnv) -> None:
        super().__init__(env)
        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            shape=(1,),
            dtype=np.float32,
        )

    def action(self, action: np.ndarray) -> np.ndarray:
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        return (0.5 * (a + 1.0)).astype(np.float32)


class JsonlEpisodeLogger(BaseCallback):
    """Append completed training episode summaries to a JSONL file without overwriting."""

    def __init__(self, jsonl_path: Path, run_id: str, algo: str) -> None:
        super().__init__()
        self.jsonl_path = jsonl_path
        self.run_id = run_id
        self.algo = algo
        self.episode_idx = 0

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            ep = info.get("episode")
            if ep is not None:
                self.episode_idx += 1
                record = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "run_id": self.run_id,
                    "algo": self.algo,
                    "episode": self.episode_idx,
                    "timesteps": int(self.num_timesteps),
                    "episode_reward": float(ep["r"]),
                    "episode_length": int(ep["l"]),
                    "elapsed_sec": float(ep["t"]),
                }
                with self.jsonl_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record) + "\n")
        return True


class TrainingDiagnosticsCallback(BaseCallback):
    """Record periodic training diagnostics (alpha, losses, Q vs entropy magnitude, rewards)."""

    def __init__(
        self,
        diag_path: Path,
        probe_obs: np.ndarray,
        algo: str,
        interval_steps: int = 1000,
    ) -> None:
        super().__init__()
        self.diag_path = diag_path
        self.probe_obs = np.asarray(probe_obs, dtype=np.float32)
        self.algo = algo.lower()
        self.interval_steps = max(1, int(interval_steps))
        self.recent_rewards: deque[float] = deque(maxlen=self.interval_steps)
        self.recent_net_returns: deque[float] = deque(maxlen=self.interval_steps)
        self.t_start: float = 0.0
        self.last_logged_step: int = 0

    def _on_training_start(self) -> None:
        self.t_start = time.perf_counter()

    def _collect_logger_scalars(self) -> dict[str, float | None]:
        nv = getattr(self.model.logger, "name_to_value", {}) or {}
        keys = [
            "train/actor_loss",
            "train/critic_loss",
            "train/ent_coef",
            "train/ent_coef_loss",
            "train/policy_gradient_loss",
            "train/value_loss",
            "train/entropy_loss",
            "train/approx_kl",
            "train/clip_fraction",
            "train/loss",
        ]
        out: dict[str, float | None] = {}
        for k in keys:
            if k in nv and nv[k] is not None and np.isfinite(float(nv[k])):
                out[k.replace("train/", "")] = float(nv[k])
        return out

    def _probe_sac_magnitudes(self) -> dict[str, float]:
        obs_t = torch.as_tensor(self.probe_obs, device=self.model.device, dtype=torch.float32)
        with torch.no_grad():
            actions, log_prob = self.model.actor.action_log_prob(obs_t)
            mean_actions, log_std, _ = self.model.actor.get_action_dist_params(obs_t)
            policy_std = torch.exp(log_std)
            q_values = torch.cat(self.model.critic(obs_t, actions), dim=1)
            q_min, _ = torch.min(q_values, dim=1)

            if getattr(self.model, "log_ent_coef", None) is not None:
                alpha = float(torch.exp(self.model.log_ent_coef.detach()).item())
            else:
                alpha = float(self.model.ent_coef_tensor.detach().item())

            q_abs_mean = float(q_min.abs().mean().item())
            ent_term = alpha * log_prob
            ent_term_abs_mean = float(ent_term.abs().mean().item())
            return {
                "ent_coef_alpha": alpha,
                "q_mean": float(q_min.mean().item()),
                "q_std": float(q_min.std().item()),
                "q_abs_mean": q_abs_mean,
                "policy_mean_action": float(torch.tanh(mean_actions).mean().item()),
                "policy_std_mean": float(policy_std.mean().item()),
                "neg_log_prob_mean": float((-log_prob).mean().item()),
                "entropy_term_abs_mean": ent_term_abs_mean,
                "entropy_to_q_ratio": float(ent_term_abs_mean / max(q_abs_mean, 1e-12)),
            }

    def _probe_ppo_magnitudes(self) -> dict[str, float]:
        obs_t = torch.as_tensor(self.probe_obs, device=self.model.device, dtype=torch.float32)
        with torch.no_grad():
            dist = self.model.policy.get_distribution(obs_t)
            values = self.model.policy.predict_values(obs_t).squeeze(-1)
            entropy = dist.entropy()
            std = dist.distribution.stddev
            return {
                "ent_coef_alpha": float(self.model.ent_coef),
                "v_mean": float(values.mean().item()),
                "v_std": float(values.std().item()),
                "policy_std_mean": float(std.mean().item()),
                "policy_entropy_mean": float(entropy.mean().item()),
            }

    def _log_snapshot(self) -> None:
        rew_arr = np.asarray(self.recent_rewards, dtype=np.float64)
        net_arr = np.asarray(self.recent_net_returns, dtype=np.float64)
        rec: dict[str, Any] = {
            "timesteps": int(self.num_timesteps),
            "gradient_updates": int(getattr(self.model, "_n_updates", 0)),
            "elapsed_sec": float(time.perf_counter() - self.t_start),
            "reward_mean": float(rew_arr.mean()) if len(rew_arr) > 0 else 0.0,
            "reward_std": float(rew_arr.std()) if len(rew_arr) > 0 else 0.0,
            "net_return_mean": float(net_arr.mean()) if len(net_arr) > 0 else 0.0,
            "net_return_std": float(net_arr.std()) if len(net_arr) > 0 else 0.0,
        }
        rec.update(self._collect_logger_scalars())
        if self.algo == "sac":
            rec.update(self._probe_sac_magnitudes())
        else:
            rec.update(self._probe_ppo_magnitudes())

        with self.diag_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        self.last_logged_step = int(self.num_timesteps)

    def _on_step(self) -> bool:
        rewards = self.locals.get("rewards", [])
        infos = self.locals.get("infos", [])
        for r in rewards:
            self.recent_rewards.append(float(r))
        for info in infos:
            if "net_return" in info:
                self.recent_net_returns.append(float(info["net_return"]))

        if self.num_timesteps - self.last_logged_step >= self.interval_steps:
            self._log_snapshot()
        return True

    def _on_training_end(self) -> None:
        if self.num_timesteps > self.last_logged_step:
            self._log_snapshot()


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_probe_observations(train_x: np.ndarray, n_samples: int = 256) -> np.ndarray:
    """Build a deterministic, shared batch of training observations for cross-run Q/entropy diagnostics."""
    idx = np.linspace(0, len(train_x) - 1, num=min(n_samples, len(train_x)), dtype=int)
    market_part = train_x[idx]
    # Fixed neutral 50/50 account state with zero drawdown: [weight=0.5, cash_ratio=0.5, drawdown=0.0]
    account_part = np.tile(np.array([[0.5, 0.5, 0.0]], dtype=np.float32), (len(idx), 1))
    return np.concatenate([market_part, account_part], axis=1).astype(np.float32)


def run_single_experiment(
    algo: str,
    cfg: dict[str, Any],
    total_timesteps: int,
    seed: int,
    run_id: str,
    output_root: Path = ROUND_DIR / "runs",
    reward_mode: str = "log",
    reward_scale: float = 1.0,
    drawdown_penalty_lambda: float = 0.0,
    cost_rate: float | None = None,
    feature_set: str = "market",
    eval_test: bool = False,
    diag_interval: int = 1000,
    allow_overwrite: bool = False,
    parent_checkpoint: str | None = None,
    command_str: str | None = None,
) -> dict[str, Any]:
    """Execute one controlled training + validation run and save full reproducible artifacts."""
    algo = algo.lower()
    out_dir = Path(output_root) / run_id
    meta_path = out_dir / "run_metadata.json"
    if not allow_overwrite and meta_path.is_file():
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        if existing.get("status") == "completed":
            raise FileExistsError(
                f"Refusing to overwrite completed run '{out_dir}'. Use a unique --run-id."
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = out_dir / "training_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    started_at_utc = datetime.now(timezone.utc).isoformat()
    raw_csv = Path(cfg["raw_csv"])
    vix_csv = Path(cfg["vix_csv"])
    pred_csv = Path(cfg["pred_csv"])
    raw_meta = json.loads(Path(cfg["raw_metadata"]).read_text(encoding="utf-8"))
    eff_cost_rate = float(cost_rate if cost_rate is not None else cfg["env"]["cost_rate"])
    eff_cost_bps = eff_cost_rate * 10_000.0
    vix_thresh = float(cfg["env"].get("vix_regime_threshold", 20.0))

    script_hashes = {
        "trading_env.py": file_sha256(SCRIPT_DIR / "trading_env.py"),
        "features.py": file_sha256(SCRIPT_DIR / "features.py"),
        "evaluation.py": file_sha256(SCRIPT_DIR / "evaluation.py"),
        "train_eval_rl.py": file_sha256(SCRIPT_DIR / "train_eval_rl.py"),
    }

    cmd = command_str or (
        f".venv/bin/python src/scripts/train_eval_rl.py "
        f"--algo {algo} --timesteps {total_timesteps} --seed {seed} --run-id {run_id} "
        f"--output-root {output_root} --reward-mode {reward_mode} --reward-scale {reward_scale} "
        f"--drawdown-penalty {drawdown_penalty_lambda} --cost-bps {eff_cost_bps:g} "
        f"--feature-set {feature_set}" + (" --eval-test" if eval_test else "")
    )
    (out_dir / "command.txt").write_text(cmd + "\n", encoding="utf-8")

    run_config = {
        "run_id": run_id,
        "algo": algo.upper(),
        "seed": seed,
        "total_timesteps": total_timesteps,
        "feature_set": feature_set,
        "reward_mode": reward_mode,
        "reward_scale": float(reward_scale),
        "drawdown_penalty_lambda": float(drawdown_penalty_lambda),
        "cost_rate": eff_cost_rate,
        "cost_bps": float(eff_cost_bps),
        "eval_test": bool(eval_test),
        "env": {**cfg["env"], "cost_rate": eff_cost_rate},
        "splits": cfg["splits"],
        "net_arch": list(cfg["training"]["net_arch"]),
        "device": str(cfg["training"]["device"]),
        "algo_config": cfg["training"][algo],
        "diag_interval": int(diag_interval),
        "parent_checkpoint": parent_checkpoint,
    }
    save_json(out_dir / "config.json", run_config)

    try:
        set_global_seed(seed)

        initial_cash = float(cfg["env"]["initial_cash"])
        liquidate_at_end = bool(cfg["env"]["liquidate_at_end"])
        rf_annual = float(cfg["env"]["risk_free_rate_annual"])
        net_arch = list(cfg["training"]["net_arch"])
        device = str(cfg["training"]["device"])

        train_df, train_x, scaler = prepare_split_dataset(
            raw_csv, split="train", feature_set=feature_set, vix_csv_path=vix_csv, pred_csv_path=pred_csv
        )
        val_df, val_x, _ = prepare_split_dataset(
            raw_csv, split="val", scaler=scaler, feature_set=feature_set, vix_csv_path=vix_csv, pred_csv_path=pred_csv
        )
        save_json(out_dir / "scaler.json", scaler.to_dict())

        train_base_env = SpyTradingEnv(
            df=train_df,
            features=train_x,
            initial_cash=initial_cash,
            cost_rate=eff_cost_rate,
            liquidate_at_end=liquidate_at_end,
            reward_mode=reward_mode,
            reward_scale=reward_scale,
            drawdown_penalty_lambda=drawdown_penalty_lambda,
        )
        train_env = Monitor(SymmetricActionWrapper(train_base_env))

        jsonl_path = logs_dir / "train_history.jsonl"
        diag_path = logs_dir / "diagnostics.jsonl"
        probe_obs = build_probe_observations(train_x, n_samples=256)

        if algo == "sac":
            sac_cfg = cfg["training"]["sac"]
            model = SAC(
                policy="MlpPolicy",
                env=train_env,
                learning_rate=float(sac_cfg["learning_rate"]),
                buffer_size=int(sac_cfg["buffer_size"]),
                learning_starts=int(sac_cfg["learning_starts"]),
                batch_size=int(sac_cfg["batch_size"]),
                tau=float(sac_cfg["tau"]),
                gamma=float(sac_cfg["gamma"]),
                ent_coef=sac_cfg["ent_coef"],
                policy_kwargs={"net_arch": net_arch},
                seed=seed,
                device=device,
                verbose=0,
            )
        elif algo == "ppo":
            ppo_cfg = cfg["training"]["ppo"]
            model = PPO(
                policy="MlpPolicy",
                env=train_env,
                learning_rate=float(ppo_cfg["learning_rate"]),
                n_steps=int(ppo_cfg["n_steps"]),
                batch_size=int(ppo_cfg["batch_size"]),
                n_epochs=int(ppo_cfg["n_epochs"]),
                gamma=float(ppo_cfg["gamma"]),
                gae_lambda=float(ppo_cfg["gae_lambda"]),
                clip_range=float(ppo_cfg["clip_range"]),
                ent_coef=float(ppo_cfg["ent_coef"]),
                policy_kwargs={"net_arch": net_arch},
                seed=seed,
                device=device,
                verbose=0,
            )
        else:
            raise ValueError(f"Unsupported algorithm: {algo!r}. Expected 'sac' or 'ppo'.")

        t0 = time.perf_counter()
        callbacks = CallbackList(
            [
                JsonlEpisodeLogger(jsonl_path=jsonl_path, run_id=run_id, algo=algo),
                TrainingDiagnosticsCallback(
                    diag_path=diag_path,
                    probe_obs=probe_obs,
                    algo=algo,
                    interval_steps=diag_interval,
                ),
            ]
        )
        model.learn(total_timesteps=total_timesteps, callback=callbacks, progress_bar=False)
        elapsed_sec = time.perf_counter() - t0

        ckpt_path = out_dir / f"{algo}_checkpoint.zip"
        model.save(ckpt_path)

        replay_buffer_path: Path | None = None
        if algo == "sac":
            replay_buffer_path = out_dir / "sac_replay_buffer.pkl"
            model.save_replay_buffer(replay_buffer_path)

        # Reload checkpoint from disk to verify integrity before evaluation
        if algo == "sac":
            reloaded = SAC.load(ckpt_path, device=device)
        else:
            reloaded = PPO.load(ckpt_path, device=device)

        # Unified validation environment (realized NAV/net_return never depends on reward_scale/lambda)
        val_env = SpyTradingEnv(
            df=val_df,
            features=val_x,
            initial_cash=initial_cash,
            cost_rate=eff_cost_rate,
            liquidate_at_end=liquidate_at_end,
            reward_mode=reward_mode,
            reward_scale=reward_scale,
            drawdown_penalty_lambda=drawdown_penalty_lambda,
        )

        def deterministic_policy(obs: np.ndarray) -> float:
            action, _ = reloaded.predict(obs, deterministic=True)
            sym_a = float(np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[0], -1.0, 1.0))
            return 0.5 * (sym_a + 1.0)

        daily_df, metrics = evaluate_policy(
            env=val_env,
            policy_fn=deterministic_policy,
            seed=seed,
            risk_free_rate_annual=rf_annual,
        )
        daily_df.to_csv(out_dir / "evaluation.csv", index=False)
        daily_df.to_csv(out_dir / "val_daily.csv", index=False)
        val_vix_regimes = compute_vix_regime_metrics(
            daily_df, vix_threshold=vix_thresh, risk_free_rate_annual=rf_annual
        )
        save_json(out_dir / "val_vix_regimes.json", val_vix_regimes)

        test_metrics: dict[str, Any] | None = None
        test_vix_regimes: dict[str, Any] | None = None
        test_date_range: list[str] | None = None
        if eval_test:
            test_df, test_x, _ = prepare_split_dataset(
                raw_csv,
                split="test",
                scaler=scaler,
                feature_set=feature_set,
                vix_csv_path=vix_csv,
                pred_csv_path=pred_csv,
            )
            test_env = SpyTradingEnv(
                df=test_df,
                features=test_x,
                initial_cash=initial_cash,
                cost_rate=eff_cost_rate,
                liquidate_at_end=liquidate_at_end,
                reward_mode=reward_mode,
                reward_scale=reward_scale,
                drawdown_penalty_lambda=drawdown_penalty_lambda,
            )
            test_daily_df, test_metrics = evaluate_policy(
                env=test_env,
                policy_fn=deterministic_policy,
                seed=seed,
                risk_free_rate_annual=rf_annual,
            )
            test_daily_df.to_csv(out_dir / "test_daily.csv", index=False)
            save_json(out_dir / "test_metrics.json", test_metrics)
            test_vix_regimes = compute_vix_regime_metrics(
                test_daily_df, vix_threshold=vix_thresh, risk_free_rate_annual=rf_annual
            )
            save_json(out_dir / "test_vix_regimes.json", test_vix_regimes)
            test_date_range = [str(test_df["Date"].iloc[0]), str(test_df["Date"].iloc[-1])]

        grad_updates = int(getattr(model, "_n_updates", 0))
        ended_at_utc = datetime.now(timezone.utc).isoformat()

        final_alpha = None
        target_entropy = None
        if algo == "sac":
            target_entropy = float(model.target_entropy)
            if getattr(model, "log_ent_coef", None) is not None:
                final_alpha = float(torch.exp(model.log_ent_coef.detach()).item())
            else:
                final_alpha = float(model.ent_coef_tensor.detach().item())

        impl_desc = f"stable-baselines3 {sb3.__version__} ({algo.upper()} MlpPolicy, not from-scratch)"
        run_metadata = {
            "run_id": run_id,
            "status": "completed",
            "started_at_utc": started_at_utc,
            "ended_at_utc": ended_at_utc,
            "algo": algo.upper(),
            "implementation": impl_desc,
            "seed": seed,
            "device": device,
            "feature_set": feature_set,
            "obs_dim": int(train_env.observation_space.shape[0]),
            "reward_mode": reward_mode,
            "reward_scale": float(reward_scale),
            "drawdown_penalty_lambda": float(drawdown_penalty_lambda),
            "cost_rate": eff_cost_rate,
            "cost_bps": float(eff_cost_bps),
            "requested_timesteps": total_timesteps,
            "actual_timesteps": int(model.num_timesteps),
            "gradient_updates": grad_updates,
            "elapsed_seconds": float(elapsed_sec),
            "steps_per_second": float(model.num_timesteps / max(elapsed_sec, 1e-6)),
            "data_csv": str(raw_csv),
            "vix_csv": str(vix_csv),
            "pred_csv": str(pred_csv) if feature_set == "market_pred" else None,
            "data_sha256": raw_meta["csv_sha256"],
            "script_hashes": script_hashes,
            "library_versions": {
                "stable_baselines3": sb3.__version__,
                "torch": torch.__version__,
                "gymnasium": gym.__version__,
                "numpy": np.__version__,
            },
            "train_date_range": [str(train_df["Date"].iloc[0]), str(train_df["Date"].iloc[-1])],
            "train_num_steps_per_episode": int(train_base_env.num_steps),
            "val_date_range": [str(val_df["Date"].iloc[0]), str(val_df["Date"].iloc[-1])],
            "val_num_steps": int(val_env.num_steps),
            "test_date_range": test_date_range,
            "checkpoint_path": str(ckpt_path),
            "replay_buffer_path": str(replay_buffer_path) if replay_buffer_path else None,
            "replay_buffer_years": "2016-2022" if replay_buffer_path else None,
            "parent_checkpoint": parent_checkpoint,
            "sac_target_entropy": target_entropy,
            "sac_final_ent_coef": final_alpha,
            "command": cmd,
        }
        save_json(meta_path, run_metadata)
        save_json(out_dir / "metrics.json", metrics)

        summary = {
            **run_metadata,
            "algo_config": cfg["training"][algo],
            "net_arch": net_arch,
            "scaler": scaler.to_dict(),
            "val_metrics": metrics,
            "val_vix_regimes": val_vix_regimes,
            "test_metrics": test_metrics,
            "test_vix_regimes": test_vix_regimes,
        }
        save_json(out_dir / "summary.json", summary)

        print(
            f"[{run_id}] {algo.upper()} ({feature_set}, {reward_mode}, lam={drawdown_penalty_lambda:g}, "
            f"cost={eff_cost_bps:g}bps, seed={seed}) | steps={model.num_timesteps} | time={elapsed_sec:.1f}s"
        )
        print(
            f"  VAL:  CumRet={metrics['cumulative_return']:+.2%} | "
            f"Sharpe={metrics['sharpe_ratio']:+.2f} | MaxDD={metrics['max_drawdown']:+.2%} | "
            f"AvgW={metrics['avg_actual_weight']:.2f} | AvgTurn={metrics['avg_daily_turnover']:.4f}"
        )
        if test_metrics is not None:
            print(
                f"  TEST: CumRet={test_metrics['cumulative_return']:+.2%} | "
                f"Sharpe={test_metrics['sharpe_ratio']:+.2f} | MaxDD={test_metrics['max_drawdown']:+.2%} | "
                f"AvgW={test_metrics['avg_actual_weight']:.2f} | AvgTurn={test_metrics['avg_daily_turnover']:.4f}"
            )
        return summary

    except Exception as exc:
        ended_at_utc = datetime.now(timezone.utc).isoformat()
        save_json(
            meta_path,
            {
                "run_id": run_id,
                "status": "failed",
                "started_at_utc": started_at_utc,
                "ended_at_utc": ended_at_utc,
                "algo": algo.upper(),
                "seed": seed,
                "reward_mode": reward_mode,
                "reward_scale": float(reward_scale),
                "requested_timesteps": total_timesteps,
                "data_sha256": raw_meta["csv_sha256"],
                "script_hashes": script_hashes,
                "parent_checkpoint": parent_checkpoint,
                "command": cmd,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            },
        )
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate SAC or PPO on SPY.")
    parser.add_argument("--algo", choices=["sac", "ppo"], required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROUND_DIR / "configs/experiment.yaml",
    )
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--output-root", type=Path, default=ROUND_DIR / "runs")
    parser.add_argument("--reward-mode", choices=["simple", "log"], default="log")
    parser.add_argument("--reward-scale", type=float, default=1.0)
    parser.add_argument("--drawdown-penalty", "--lambda-dd", dest="drawdown_penalty", type=float, default=0.0)
    parser.add_argument("--cost-bps", type=float, default=None, help="One-way transaction cost in bps (e.g., 0, 5, 10).")
    parser.add_argument("--feature-set", choices=list(VALID_FEATURE_SETS), default="market")
    parser.add_argument("--eval-test", action="store_true", help="Also evaluate frozen checkpoint on test split.")
    parser.add_argument("--diag-interval", type=int, default=1000)
    parser.add_argument("--allow-overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(args.seed if args.seed is not None else cfg["training"]["seed"])
    total_timesteps = int(
        args.timesteps if args.timesteps is not None else cfg["training"]["total_timesteps"]
    )
    cost_rate = (float(args.cost_bps) / 10_000.0) if args.cost_bps is not None else float(cfg["env"]["cost_rate"])
    bps_str = f"{int(round(cost_rate * 10_000))}bps"
    run_id = args.run_id or f"{args.algo}_{args.feature_set}_lam{args.drawdown_penalty:g}_c{bps_str}_seed{seed}"
    run_single_experiment(
        algo=args.algo,
        cfg=cfg,
        total_timesteps=total_timesteps,
        seed=seed,
        run_id=run_id,
        output_root=args.output_root,
        reward_mode=args.reward_mode,
        reward_scale=args.reward_scale,
        drawdown_penalty_lambda=float(args.drawdown_penalty),
        cost_rate=cost_rate,
        feature_set=args.feature_set,
        eval_test=bool(args.eval_test),
        diag_interval=args.diag_interval,
        allow_overwrite=args.allow_overwrite,
    )


if __name__ == "__main__":
    main()
