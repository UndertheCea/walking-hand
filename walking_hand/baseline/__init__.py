"""Classical baseline controllers (ready for RL comparison).

Naming note: Python class names cannot start with a digit, so these are
``Stand2DController`` / ``Walk2DController`` / ``Stand3DController`` /
``Walk3DController`` (same meaning as 2DStand / 2DWalk / 3DStand / 3DWalk).

Modules
-------
stand2d.py         Stand2DController + shared joint limits / stand pose
stand3d.py         Stand3DController (+ ResidualPolicyWrapper for residual PPO)
walk2d.py          Walk2DController (elevated IK)
walk3d.py          Walk3DController (force-MPC + Bézier)
finger_ik.py       Finger tip Jacobian IK
force_mpc.py       CoM → tip GRF allocation for 3D walk
viewer_markers.py  Optional MuJoCo viewer overlays

Scripts: ``run_2d.py`` → planar pair; ``run_3d.py`` → spatial pair.
Low-level tracking: MuJoCo position actuators (deferred explicit impedance).
"""

from walking_hand.baseline.stand2d import Stand2DController, STAND_CTRL, ctrl_to_action
from walking_hand.baseline.stand3d import Stand3DController, Stand3DGains, ResidualPolicyWrapper
from walking_hand.baseline.force_mpc import ForceMPCGains
from walking_hand.baseline.walk2d import Walk2DController
from walking_hand.baseline.walk3d import Walk3DController
from walking_hand.baseline.finger_ik import FingerIK

__all__ = [
    "Stand2DController",
    "Walk2DController",
    "Stand3DController",
    "Walk3DController",
    "Stand3DGains",
    "ForceMPCGains",
    "ResidualPolicyWrapper",
    "FingerIK",
    "STAND_CTRL",
    "ctrl_to_action",
]
