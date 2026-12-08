"""Sanity checks for the walking envs.

Usage: python scripts/check_env.py [--render out.png]

1. Gymnasium's API checker on both env ids.
2. Same seed, same actions: both envs produce identical physics.
3. Rollouts with a "hold the stand pose" policy and a random policy,
   reporting episode length, distance and why the episode ended.
4. Friction option and pushes take effect.

Action space is always 9 (index/middle/ring × abd/mcp/pip). With
``finger_config=2`` the ring actuators are held curled by the env.
"""
import argparse

import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

import walking_hand  # noqa: F401  (registers the envs)

N_ACT = 9  # 3 motors × 3 finger slots in the MJCF


def rollout(env, policy, seed):
    obs, info = env.reset(seed=seed)
    x0, total, steps = info["x_position"], 0.0, 0
    while True:
        obs, r, term, trunc, info = env.step(policy(obs))
        total += r
        steps += 1
        if term or trunc:
            break
    end = "fell" if term else "time limit"
    return steps, info["x_position"] - x0, total, end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", default=None, help="save a frame from rgb_array rendering")
    args = ap.parse_args()

    for env_id in [
        "WalkingHand-v3",
        "WalkingHandTactile-v3",
        "WalkingHand-v4",
        "WalkingHand-v1",  # alias of v3
        "WalkingHand-v2",  # alias of v4
    ]:
        env = gym.make(env_id)
        check_env(env.unwrapped, skip_render_check=True)
        print(f"{env_id}: check_env passed, obs {env.observation_space.shape}, act {env.action_space.shape}")
        env.close()

    # v4 defaults to unlocked spatial; spot-check free as well.
    e = gym.make("WalkingHand-v4")
    obs, info = e.reset(seed=0)
    assert info["base_mode"] == "spatial", info["base_mode"]
    print(f"WalkingHand-v4 default spatial: obs {obs.shape}, upright={info['upright']:.3f}")
    e.close()
    for mode in ["spatial", "free"]:
        e = gym.make("WalkingHand-v4", base_mode=mode)
        obs, info = e.reset(seed=0)
        assert info["base_mode"] == mode, (info["base_mode"], mode)
        print(f"WalkingHand-v4 base_mode={mode}: obs {obs.shape}, upright={info['upright']:.3f}")
        e.close()

    # Base rotation hinges must have no joint range (no limit-torque support).
    for env_id, joints in [
        ("WalkingHand-v3", ("root_pitch",)),
        ("WalkingHand-v4", ("root_pitch", "root_roll", "root_yaw")),
    ]:
        e = gym.make(env_id)
        m = e.unwrapped.model
        for name in joints:
            j = m.joint(name)
            limited = bool(m.jnt_limited[j.id])
            print(f"{env_id} {name}: limited={limited} range={m.jnt_range[j.id]}")
            if limited:
                raise SystemExit(f"{name} still has a joint limit; remove range= from MJCF")
        e.close()

    # Identical physics across the two variants.
    a, b = gym.make("WalkingHand-v3"), gym.make("WalkingHandTactile-v3")
    oa, _ = a.reset(seed=3)
    ob, _ = b.reset(seed=3)
    rng = np.random.default_rng(0)
    for _ in range(100):
        act = rng.uniform(-1, 1, N_ACT)
        oa, ra, *_ = a.step(act)
        ob, rb, *_ = b.step(act)
    same = np.allclose(oa, ob[: len(oa)]) and np.isclose(ra, rb)
    print(f"same seed + actions -> identical physics: {same}; tactile extra obs = {ob[len(oa):].round(3)}")

    # Hold must use prev_action from the env (tactile obs end with touch, not action).
    env = gym.make("WalkingHand-v3")
    hold = lambda obs: env.unwrapped.prev_action.copy()
    rng = np.random.default_rng(1)
    rand = lambda obs: rng.uniform(-1, 1, N_ACT)
    for name, pol in [("hold stand pose", hold), ("random", rand)]:
        res = [rollout(env, pol, seed) for seed in range(5)]
        steps = [r[0] for r in res]
        dist = [1000 * r[1] for r in res]
        print(f"{name:16s} steps {steps}  distance mm {np.round(dist, 1).tolist()}  ended: {[r[3] for r in res]}")

    # Floor must own contact µ (priority=1). Otherwise tip col µ=1.0 floors low settings.
    def _floor_contact_mu(env_, f_set):
        raw = env_.unwrapped
        env_.reset(seed=0, options={"friction": f_set})
        for _ in range(20):
            env_.step(np.zeros(N_ACT))
        mus = []
        for i in range(raw.data.ncon):
            c = raw.data.contact[i]
            names = {raw.model.geom(c.geom1).name, raw.model.geom(c.geom2).name}
            if "floor" in names:
                mus.append(float(c.friction[0]))
        return mus

    for f_set in (0.3, 1.0, 1.5):
        mus = _floor_contact_mu(env, f_set)
        ok = bool(mus) and all(abs(m - f_set) < 1e-6 for m in mus)
        print(
            f"reset(friction={f_set}) -> info={env.unwrapped.model.geom_friction[env.unwrapped.floor_geom, 0]:.3f}  "
            f"contact_mu={mus[:3]}  {'OK' if ok else 'FAIL (floor priority?)'}"
        )
        if not ok:
            raise SystemExit("floor friction does not control contact µ; set floor geom priority=1")

    pushed = gym.make("WalkingHand-v3", push_force_range=(0.5, 1.0), push_interval_range=(0.2, 0.4))
    pushed.reset(seed=0)
    n_push = sum(pushed.step(np.zeros(N_ACT))[4]["pushing"] for _ in range(50))
    print(f"push test: pushing on {n_push}/50 steps")

    if args.render:
        from render import write_png  # scripts/render.py

        r = gym.make("WalkingHand-v3", render_mode="rgb_array")
        r.reset(seed=0)
        write_png(args.render, r.render())
        print(f"wrote {args.render}")


if __name__ == "__main__":
    main()
