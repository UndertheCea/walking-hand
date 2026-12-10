"""Shared gait primitives for open-loop / closed-loop walk and march.

Phase clock, tip-target builders, and IK clamping to a stand pose. Controllers
in ``tip_walk`` (``TipWalk2D`` / ``TipWalk3D``) compose these with optional lean feedback + recover.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

from walking_hand.baseline.finger_ik import FINGERS, FingerIK
from walking_hand.baseline.stand2d import CTRL_HI, CTRL_LO

FINGER_SLICE = {
    "index": slice(0, 3),
    "middle": slice(3, 6),
    "ring": slice(6, 9),
}

# Alternating two-finger march/walk; ring unused or planted by the caller.
PHASE_OFF_2 = {"index": 0.0, "middle": np.pi, "ring": 2.0 * np.pi / 3.0}

# Same gait controller for march and walk; only step_length changes.
# march = swing in place (L=0); walk = visible forward step (L>0).
GAIT_FREQUENCY = 0.15
# Tip gait defaults — see BASELINE_TUNING.md (fall ≤30%, forward ≥5 cm / 60 s).
# Retune when changing these; sub-cm drift is not acceptable "motion".
GAIT_STEP_HEIGHT = 0.002
GAIT_DUTY = 0.95
GAIT_MAX_JOINT_DELTA = 0.06
GAIT_SETTLE_STEPS = 200
GAIT_BALANCE_SCALE = 0.05
GAIT_RECOVER_STEPS = 100
# Pitch at Austin fingertip-balance keyframe (no root_pitch limit).
GAIT_PITCH_TOL = 0.10
GAIT_PITCH_REF = 0.7815
MARCH_STEP_LENGTH = 0.0
WALK_STEP_LENGTH = 0.0

# Back-compat aliases used by older imports.
MARCH_FREQUENCY = GAIT_FREQUENCY
MARCH_STEP_HEIGHT = GAIT_STEP_HEIGHT
MARCH_DUTY = GAIT_DUTY
MARCH_MAX_JOINT_DELTA = GAIT_MAX_JOINT_DELTA
MARCH_SETTLE_STEPS = GAIT_SETTLE_STEPS
MARCH_BALANCE_SCALE = GAIT_BALANCE_SCALE
MARCH_RECOVER_STEPS = GAIT_RECOVER_STEPS
MARCH_PITCH_TOL = GAIT_PITCH_TOL
MARCH_PITCH_REF = GAIT_PITCH_REF


def step_length_for_gait(gait: str) -> float:
    """``march`` → 0 (in place); ``walk`` → WALK_STEP_LENGTH (forward)."""
    g = str(gait).lower()
    if g == "march":
        return float(MARCH_STEP_LENGTH)
    if g == "walk":
        return float(WALK_STEP_LENGTH)
    raise ValueError(f"gait must be 'march' or 'walk', got {gait!r}")


def smooth01(s: float) -> float:
    s = float(np.clip(s, 0.0, 1.0))
    return s * s * (3.0 - 2.0 * s)


def leg_phase(phi: float, duty: float) -> tuple[str, float]:
    phi = phi % (2.0 * np.pi)
    swing = (1.0 - duty) * 2.0 * np.pi
    if phi < swing:
        return "swing", phi / max(swing, 1e-9)
    return "stance", (phi - swing) / max(2.0 * np.pi - swing, 1e-9)


def capture_tip_palm0(ik: FingerIK, palm_id: int, data) -> dict[str, np.ndarray]:
    """Tip positions in the palm frame at the current pose."""
    R = data.xmat[palm_id].reshape(3, 3)
    p = data.xpos[palm_id]
    out = {}
    for f in FINGERS:
        tip = ik.tip_world(f)
        out[f] = R.T @ (tip - p)
    return out


def march_tip_targets(
    *,
    phase: float,
    duty: float,
    step_length: float,
    step_height: float,
    tip_palm0: dict[str, np.ndarray],
    palm_pos: np.ndarray,
    palm_R: np.ndarray,
    swing_fingers: Iterable[str] = ("index", "middle"),
    plant_fingers: Iterable[str] = (),
    tip_x_plant: float = 0.0,
    phase_off: dict[str, float] | None = None,
) -> tuple[dict[str, np.ndarray] | None, str | None]:
    """Build world tip targets for one micro-lift swing (or None if all stance).

    Returns ``(targets, swing_finger)``. ``targets`` is None when no finger is in swing.
    Planted fingers (e.g. ring in 3D) always get floor contact at tip_palm0 + tip_x_plant.
    """
    offs = phase_off or PHASE_OFF_2
    swing = None
    tip_tgt = None
    for f in swing_fingers:
        mode, s = leg_phase(phase + offs[f], duty)
        if mode == "swing":
            u = smooth01(s)
            tip = (palm_pos + palm_R @ tip_palm0[f]).copy()
            tip[2] = step_height * np.sin(np.pi * u)
            tip[0] += (u - 0.5) * step_length
            swing = f
            tip_tgt = tip
            break

    if swing is None:
        return None, None

    targets: dict[str, np.ndarray] = {}
    plant = set(plant_fingers)
    for f in FINGERS:
        if f == swing:
            targets[f] = tip_tgt
        elif f in plant or f in swing_fingers:
            t = (palm_pos + palm_R @ tip_palm0[f]).copy()
            t[2] = 0.0
            t[0] += tip_x_plant
            targets[f] = t
    return targets, swing


def ik_clamp_to_stand(
    ik: FingerIK,
    targets: dict[str, np.ndarray],
    stand_ctrl: np.ndarray,
    q_seed: np.ndarray,
    swing: str | None,
    max_joint_delta: float,
    stance_delta: float = 0.05,
    lock_fingers: Iterable[str] = (),
) -> np.ndarray:
    """Solve tip IK and clamp joint deltas relative to ``stand_ctrl``."""
    q = stand_ctrl.copy()
    q_ik = ik.solve(targets, q_seed=q_seed)
    lock = set(lock_fingers)
    for f in targets:
        if f in lock:
            q[FINGER_SLICE[f]] = stand_ctrl[FINGER_SLICE[f]]
            continue
        sl = FINGER_SLICE[f]
        lim = max_joint_delta if f == swing else stance_delta
        q[sl] = stand_ctrl[sl] + np.clip(q_ik[sl] - stand_ctrl[sl], -lim, lim)
    return np.clip(q, CTRL_LO, CTRL_HI)
