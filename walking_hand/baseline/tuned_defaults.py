"""Independent saved parameters for each strategy and loop (planar)."""
from __future__ import annotations

import json
from pathlib import Path

PROFILE_PATH = Path(__file__).resolve().parents[2] / "configs/baseline_defaults.json"


def build_controller(env, strategy, plane, loop, profile):
    """Build the same implementation used by the runners with explicit parameters."""
    from walking_hand.baseline import tip_walk, com_fsm_walk, raibert_walk, wbc_walk
    from walking_hand.baseline.height_force_walk import HeightForceWalk2D
    from walking_hand.baseline.force_mpc import ForceMPCGains

    if plane != "2d":
        raise ValueError("Only planar (2d) tuned baselines are supported")
    params = dict(profile["params"])
    prefix = "OpenLoop" if loop == "ol" else "ClosedLoop"
    modules = {
        "tip": (tip_walk, "TipWalk"),
        "com": (com_fsm_walk, "ComFsmWalk"),
        "cp": (raibert_walk, "RaibertWalk"),
        "wbc": (wbc_walk, "WBCWalk"),
    }
    u = env.unwrapped
    if strategy == "force":
        params["closed_loop"] = loop == "cl"
        walker = HeightForceWalk2D(u.model, u.data, u.dt, **params)
        if profile.get("gains"):
            walker.gains = ForceMPCGains(**profile["gains"])
    else:
        module, name = modules[strategy]
        cls = getattr(module, prefix + name + "2D")
        walker = cls(u.model, u.data, u.dt, **params)
    walker.set_env(u)
    return walker


def saved_controller(env, strategy, plane, loop, step_length=None):
    """Return a saved default or None to let the caller use its existing path."""
    u = env.unwrapped
    if plane != "2d" or u.finger_config != "2":
        return None
    if not PROFILE_PATH.exists():
        return None
    profile = json.loads(PROFILE_PATH.read_text())["profiles"].get(f"{strategy}{plane}_{loop}")
    if profile is None:
        return None
    profile = {**profile, "params": dict(profile["params"])}
    if step_length is not None:
        profile["params"]["step_bias" if strategy == "cp" else "step_length"] = float(step_length)
    return build_controller(env, strategy, plane, loop, profile)
