"""Classical planar walk baselines (tip / com / cp / wbc / force).

Modules
-------
stand2d.py           Stand2D lean helper + joint limits / stand pose
stand3d.py           Stand3D (still imported by shared walk modules / residual PPO)
gait_core.py         Shared phase / tip targets / IK clamp
tip_walk.py          Clocked tip-IK walk
com_fsm_walk.py      CoM-in-support FSM + foothold tip IK
raibert_walk.py      Raibert / capture-point foothold walk
wbc_walk.py          Least-squares tip+CoM velocity WBC
height_force_walk.py Force-MPC / tip-IK with palm-height priority (planar)
finger_ik.py         Finger tip Jacobian IK
force_mpc.py         CoM → tip GRF helpers
tuned_defaults.py    Load ``configs/baseline_defaults.json``

Script: ``scripts/run_2d.py --strategy tip|com|cp|wbc|force``.
"""

from walking_hand.baseline.stand2d import Stand2DController, STAND_CTRL, ctrl_to_action
from walking_hand.baseline.stand3d import Stand3DController, Stand3DGains, ResidualPolicyWrapper
from walking_hand.baseline.force_mpc import ForceMPCGains
from walking_hand.baseline.tip_walk import (
    ClosedLoopTipWalk2D,
    OpenLoopTipWalk2D,
)
from walking_hand.baseline.com_fsm_walk import (
    ClosedLoopComFsmWalk2D,
    OpenLoopComFsmWalk2D,
)
from walking_hand.baseline.raibert_walk import (
    ClosedLoopRaibertWalk2D,
    OpenLoopRaibertWalk2D,
)
from walking_hand.baseline.wbc_walk import (
    ClosedLoopWBCWalk2D,
    OpenLoopWBCWalk2D,
)
from walking_hand.baseline.height_force_walk import (
    HeightForceWalk2D,
    height_force_gains,
)
from walking_hand.baseline.finger_ik import FingerIK

__all__ = [
    "Stand2DController",
    "Stand3DController",
    "Stand3DGains",
    "ResidualPolicyWrapper",
    "OpenLoopTipWalk2D",
    "ClosedLoopTipWalk2D",
    "OpenLoopComFsmWalk2D",
    "ClosedLoopComFsmWalk2D",
    "OpenLoopRaibertWalk2D",
    "ClosedLoopRaibertWalk2D",
    "OpenLoopWBCWalk2D",
    "ClosedLoopWBCWalk2D",
    "HeightForceWalk2D",
    "height_force_gains",
    "ForceMPCGains",
    "FingerIK",
    "STAND_CTRL",
    "ctrl_to_action",
]
