"""Lean-feedback stand controller for multi-finger balance (no walking clock).

Holds the stand joint targets and adds small MCP/PIP/abd offsets from the
palm-frame gravity direction (and optional gyro damping) so the fingertips
stay under the mass.

Observation layout matches ``ThingHandWalkEnv._get_obs`` (non-tactile):
    q (n), qd (n), g_palm (3), gyro (3), v_palm (3), height (1), prev_action (n)
with n=9 for index/middle/ring.
"""
from __future__ import annotations

import numpy as np

# Planar stand = env Austin fingertip-balance pose (ring curled off floor for 2F).
# Must match walking_hand.envs.thing_hand_walk.STAND_CTRL / keyframe.
STAND_CTRL = np.array(
    [-0.0696, 0.7723, 0.0860, -0.1107, 1.0872, 0.1367, 0.0000, 1.4500, 1.4000],
    dtype=np.float64,
)
# Gravity direction in the palm frame at that stand (pitch ≈ 0.78 rad).
STAND_G_PALM = np.array([0.7026, 0.0, -0.7116], dtype=np.float64)

# Actuator ctrlrange (same order as STAND_CTRL).
CTRL_LO = np.array(
    [-0.35, -0.3, 0.0, -0.35, -0.3, 0.0, -0.35, -0.3, 0.0], dtype=np.float64
)
CTRL_HI = np.array(
    [0.35, 1.6, 1.6, 0.35, 1.6, 1.6, 0.35, 1.6, 1.6], dtype=np.float64
)

N_ACT = 9
# Obs slices independent of n for g/gyro (after q,qd).
_G_PALM = slice(2 * N_ACT, 2 * N_ACT + 3)
_GYRO = slice(2 * N_ACT + 3, 2 * N_ACT + 6)


def ctrl_to_action(ctrl: np.ndarray) -> np.ndarray:
    """Map joint targets in radians onto the env's [-1, 1] action space."""
    return 2.0 * (ctrl - CTRL_LO) / (CTRL_HI - CTRL_LO) - 1.0


def action_to_ctrl(action: np.ndarray) -> np.ndarray:
    a = np.clip(action, -1.0, 1.0)
    return CTRL_LO + (a + 1.0) * 0.5 * (CTRL_HI - CTRL_LO)


class Stand2DController:
    """Stand pose + lean feedback → 9-D gym action."""

    def __init__(
        self,
        stand_ctrl: np.ndarray | None = None,
        stand_g_palm: np.ndarray | None = None,
        k_pitch_mcp: float = 0.45,
        k_pitch_pip: float = 0.25,
        k_roll_abd: float = 0.35,
        k_roll_mcp: float = 0.30,
        k_gyro_pitch: float = 0.08,
        k_gyro_roll: float = 0.08,
        max_delta: float = 0.35,
    ):
        self.stand_ctrl = np.asarray(
            STAND_CTRL if stand_ctrl is None else stand_ctrl, dtype=np.float64
        ).copy()
        self.stand_g_palm = np.asarray(
            STAND_G_PALM if stand_g_palm is None else stand_g_palm, dtype=np.float64
        ).copy()
        self.k_pitch_mcp = k_pitch_mcp
        self.k_pitch_pip = k_pitch_pip
        self.k_roll_abd = k_roll_abd
        self.k_roll_mcp = k_roll_mcp
        self.k_gyro_pitch = k_gyro_pitch
        self.k_gyro_roll = k_gyro_roll
        self.max_delta = max_delta
        self.nominal_action = ctrl_to_action(self.stand_ctrl)
        self.env = None

    def set_env(self, env) -> None:
        """Optional env attach (API-compatible with Stand3DController)."""
        self.env = env.unwrapped if hasattr(env, "unwrapped") else env

    def reset(self) -> None:
        return None

    def deltas(self, obs: np.ndarray) -> np.ndarray:
        g = np.asarray(obs[_G_PALM], dtype=np.float64)
        w = np.asarray(obs[_GYRO], dtype=np.float64)
        lean = g - self.stand_g_palm
        pitch = lean[0] + self.k_gyro_pitch * w[1]
        roll = lean[1] + self.k_gyro_roll * w[0]

        d = np.zeros(N_ACT, dtype=np.float64)
        # MCP / PIP indices: index 1/2, middle 4/5, ring 7/8; abds 0/3/6.
        for mcp, pip in ((1, 2), (4, 5), (7, 8)):
            d[mcp] += self.k_pitch_mcp * pitch
            d[pip] -= self.k_pitch_pip * pitch
        for abd in (0, 3, 6):
            d[abd] += self.k_roll_abd * roll
        # Differential MCP: lean toward +y (thumb) loads middle/ring, unloads index.
        d[1] -= self.k_roll_mcp * roll
        d[4] += 0.5 * self.k_roll_mcp * roll
        d[7] += 0.5 * self.k_roll_mcp * roll
        return np.clip(d, -self.max_delta, self.max_delta)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        ctrl = np.clip(self.stand_ctrl + self.deltas(obs), CTRL_LO, CTRL_HI)
        return ctrl_to_action(ctrl).astype(np.float64)
