"""Walking Hand: Gymnasium environments for the Thing hand.

Importing this package registers:
    WalkingHand-v3 / WalkingHandTactile-v3   planar (locked); classical: run_2d / Stand2D+TipWalk2D
    WalkingHand-v4 / WalkingHandTactile-v4   spatial (unlocked y+yaw); run_3d / Stand3D+TipWalk3D
    WalkingHand-v1 / WalkingHandTactile-v1   aliases of v3 (pre-pitch-fix id)
    WalkingHand-v0 / WalkingHandTactile-v0   aliases of v3
    WalkingHand-v2 / WalkingHandTactile-v2   aliases of v4

v3/v4 remove base rotation joint ``range`` so MuJoCo cannot supply limit torque
as fake fingertip support; stand keyframe is the Austin fingertip-balance pose
(pitch ≈ 0.78). Prefer the new ids in new work; old ids keep working.

Default truncation is 1000 steps (20 s at 50 Hz). Baseline scripts pass
``max_episode_steps=3000`` (60 s). Override ``base_mode`` / ``finger_config`` via ``gym.make``.
"""
from gymnasium.envs.registration import register

from walking_hand.envs import ThingHandWalkEnv

_COMMON = dict(
    entry_point="walking_hand.envs:ThingHandWalkEnv",
    max_episode_steps=1000,
)

# v3 = locked planar two-finger baseline (ring curled; 3 motors × 2 fingers = 6).
_V3 = dict(
    tactile=False,
    base_mode="planar",
    obs_layout="v1",
    finger_config="2",
)
register(id="WalkingHand-v3", **_COMMON, kwargs={**_V3, "tactile": False})
register(id="WalkingHandTactile-v3", **_COMMON, kwargs={**_V3, "tactile": True})
# Pre-pitch-fix ids alias the fixed planar env.
register(id="WalkingHand-v1", **_COMMON, kwargs={**_V3, "tactile": False})
register(id="WalkingHandTactile-v1", **_COMMON, kwargs={**_V3, "tactile": True})
register(id="WalkingHand-v0", **_COMMON, kwargs={**_V3, "tactile": False})
register(id="WalkingHandTactile-v0", **_COMMON, kwargs={**_V3, "tactile": True})

_V4_REWARD = dict(
    obs_layout="v2",
    base_mode="spatial",
    reset_noise_scale=0.01,  # less tip-over from reset noise on unlocked base
    lateral_vel_cost_weight=2.0,
    angvel_cost_weight=0.02,
    com_lateral_cost_weight=5.0,
    contact_bonus_weight=0.01,
    height_track_weight=1.0,
    drag_penalty_weight=1.0,
)

register(id="WalkingHand-v4", **_COMMON, kwargs={"tactile": False, **_V4_REWARD})
register(id="WalkingHandTactile-v4", **_COMMON, kwargs={"tactile": True, **_V4_REWARD})
# Pre-pitch-fix spatial ids alias v4.
register(id="WalkingHand-v2", **_COMMON, kwargs={"tactile": False, **_V4_REWARD})
register(id="WalkingHandTactile-v2", **_COMMON, kwargs={"tactile": True, **_V4_REWARD})

__all__ = ["ThingHandWalkEnv"]
