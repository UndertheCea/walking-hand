"""Residual PPO around ``Stand3DController`` (spatial / unlocked).

action = clip(baseline(obs) + residual_scale * policy(obs))

Requires ``stable-baselines3``. Install with::

    pip install stable-baselines3

Usage::

    export PYTHONPATH=.
    python scripts/train_residual_ppo.py --base-mode spatial --timesteps 200000 --out runs/residual_ppo

This script trains; it does not invent evaluation numbers. After training, use
``--eval-only`` with a saved zip to measure survive rate on the chosen base mode.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

import walking_hand  # noqa: F401
from walking_hand.baseline import Stand3DController, ResidualPolicyWrapper


class ResidualBalanceEnv(gym.Wrapper):
    """Expose residual actions; baseline runs inside each step."""

    def __init__(self, env: gym.Env, residual_scale: float = 0.25):
        super().__init__(env)
        self.baseline = Stand3DController()
        self.residual = ResidualPolicyWrapper(self.baseline, residual_scale=residual_scale)
        self.action_space = spaces.Box(-1.0, 1.0, shape=env.action_space.shape, dtype=np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.baseline.set_env(self.env)
        self.baseline.reset()
        return obs, info

    def step(self, residual_action):
        obs_before = self.unwrapped._get_obs()
        action = self.residual.combine(obs_before, residual_action)
        return self.env.step(action)


def make_env(base_mode: str, residual_scale: float):
    env = gym.make(
        "WalkingHand-v2",
        base_mode=base_mode,
        obs_layout="v2",
        forward_reward_weight=10.0 if base_mode != "free" else 0.0,  # stand-first on free
        alive_bonus=0.1,
        lateral_vel_cost_weight=3.0,
        angvel_cost_weight=0.05,
        com_lateral_cost_weight=8.0,
        contact_bonus_weight=0.02,
        height_track_weight=2.0,
        drag_penalty_weight=2.0,
        upright_cost_weight=0.2,
    )
    return ResidualBalanceEnv(env, residual_scale=residual_scale)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-mode", default="spatial", choices=["planar", "spatial", "free"])
    ap.add_argument("--timesteps", type=int, default=100_000)
    ap.add_argument("--residual-scale", type=float, default=0.25)
    ap.add_argument("--out", default="runs/residual_ppo")
    ap.add_argument("--eval-only", default=None, help="path to SB3 zip")
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv
    except ImportError as e:
        raise SystemExit(
            "stable-baselines3 is required for residual PPO. "
            "Install with: pip install stable-baselines3"
        ) from e

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.eval_only:
        env = make_env(args.base_mode, args.residual_scale)
        model = PPO.load(args.eval_only)
        survived = 0
        for seed in range(args.seeds):
            obs, _ = env.reset(seed=seed)
            while True:
                act, _ = model.predict(obs, deterministic=True)
                obs, _, term, trunc, _ = env.step(act)
                if term or trunc:
                    survived += int(not term)
                    break
        print(f"eval survive {survived}/{args.seeds} on base_mode={args.base_mode}")
        env.close()
        return

    venv = DummyVecEnv([lambda: make_env(args.base_mode, args.residual_scale)])
    model = PPO(
        "MlpPolicy",
        venv,
        verbose=1,
        n_steps=1024,
        batch_size=256,
        gamma=0.99,
        learning_rate=3e-4,
        ent_coef=0.0,
        device="cpu",
    )
    model.learn(total_timesteps=args.timesteps)
    ckpt = out / f"residual_ppo_{args.base_mode}.zip"
    model.save(str(ckpt))
    print(f"saved {ckpt}")
    venv.close()


if __name__ == "__main__":
    main()
