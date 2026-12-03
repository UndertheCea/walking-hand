"""Walking Hand: Gymnasium environments for the Thing hand.

Importing this package registers:
    WalkingHand-v1 / WalkingHandTactile-v1   planar (locked); classical: run_2d / Stand2D+Walk2D
    WalkingHand-v0 / WalkingHandTactile-v0   aliases of v1
    WalkingHand-v2 / WalkingHandTactile-v2   spatial (unlocked y+yaw) by default; run_3d / Stand3D+Walk3D

Default truncation is 1000 steps (20 s at 50 Hz). Baseline scripts pass
``max_episode_steps=3000`` (60 s). Override ``base_mode`` / ``finger_config`` via ``gym.make``.
"""
from gymnasium.envs.registration import register

from walking_hand.envs import ThingHandWalkEnv

_COMMON = dict(
    entry_point="walking_hand.envs:ThingHandWalkEnv",
    max_episode_steps=1000,
)

# v1 = locked planar two-finger baseline (ring curled; 3 motors × 2 fingers = 6).
_V1 = dict(
    tactile=False,
    base_mode="planar",
    obs_layout="v1",
    finger_config="2",
)
register(id="WalkingHand-v1", **_COMMON, kwargs={**_V1, "tactile": False})
register(id="WalkingHandTactile-v1", **_COMMON, kwargs={**_V1, "tactile": True})
register(id="WalkingHand-v0", **_COMMON, kwargs={**_V1, "tactile": False})
register(id="WalkingHandTactile-v0", **_COMMON, kwargs={**_V1, "tactile": True})

_V2_REWARD = dict(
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

register(id="WalkingHand-v2", **_COMMON, kwargs={"tactile": False, **_V2_REWARD})
register(id="WalkingHandTactile-v2", **_COMMON, kwargs={"tactile": True, **_V2_REWARD})

__all__ = ["ThingHandWalkEnv"]
