"""Train PPO (Stable-Baselines3) on a Walking Hand env.

Examples (run from the repo root):

    # 2-minute smoke test
    python scripts/train_ppo.py --env WalkingHand-v3 --total-steps 50000 --n-envs 4

    # a real run: tactile policy, seed 1, friction randomization and pushes
    python scripts/train_ppo.py --env WalkingHandTactile-v3 --seed 1 --total-steps 5000000 \
        --friction-range 0.3 1.5 --push-range 0.2 0.8

    # change reward weights (any ThingHandWalkEnv constructor argument works)
    python scripts/train_ppo.py --env WalkingHand-v3 --env-kwarg alive_bonus=0.2

Each run writes runs/<name>/ with:
    config.json          env id, env kwargs, PPO settings, seed, git commit, library versions
    final_model.zip      policy after the last update
    vecnormalize.pkl     observation/reward normalization statistics (needed to run the policy)
    best/                best model by the periodic deterministic evaluation
    checkpoints/         periodic snapshots (model + vecnormalize)
    eval/evaluations.npz SB3 evaluation history
    tb/                  TensorBoard logs (tensorboard --logdir runs)

Pure RL vs tactile RL: train both with identical arguments except --env.
run_matrix.py does that for several seeds.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import rl_common  # noqa: F401  (puts the repo root on sys.path; must come first)
from rl_common import (CONTACT_N, FLIGHT_TOL, MIN_SWING, REPO_ROOT, RESIDUAL_BASES, GuardedEnv, env_family,
                       find_model, load_json, parse_kv, provenance, run_residual_base, save_json, to_tuple_ranges)

# Module level on purpose: Windows worker processes re-import this file (not main()),
# and they need the env ids registered before gym.make runs inside them.
import walking_hand  # noqa: F401,E402


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", default="WalkingHand-v3", help="gym id, e.g. WalkingHand-v3 or WalkingHandTactile-v3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--total-steps", type=int, default=2_000_000, help="environment steps summed over all envs")
    ap.add_argument("--n-envs", type=int, default=8, help="parallel envs (one process each unless --dummy-vec)")
    ap.add_argument("--dummy-vec", action="store_true", help="run all envs in the main process (debugging)")
    ap.add_argument("--out", default=str(REPO_ROOT / "runs"), help="parent folder for run directories")
    ap.add_argument("--name", default=None, help="run folder name (default: <env>_s<seed>_<time>)")
    ap.add_argument("--config", default=None,
                    help="frozen settings file (configs/*.json): its keys set the defaults of these options;"
                         " options given on the command line still win and are recorded")
    ap.add_argument("--skip-preflight", action="store_true", help="train even if preflight.py reports FAIL")
    ap.add_argument("--init-from", default=None,
                    help="earlier run folder to start from (curriculum, e.g. stand -> walk): loads its best model's"
                         " weights and observation-normalization statistics; reward statistics start fresh")

    g = ap.add_argument_group("environment (identical for pure and tactile RL)")
    g.add_argument("--friction-range", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                   help="randomize floor friction each reset")
    g.add_argument("--push-range", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                   help="random horizontal pushes on the palm, newtons")
    g.add_argument("--env-kwarg", action="append", metavar="KEY=VALUE",
                   help="any other ThingHandWalkEnv argument, e.g. alive_bonus=0.2 (repeatable)")
    g.add_argument("--limit-guard", default="terminate", choices=["terminate", "penalty", "off"],
                   help="BaseLimitGuard: end the episode (or penalize) when a base rotation joint presses on its"
                        " range limit, so the policy cannot lean on it (training only; eval measures it)")
    g.add_argument("--limit-penalty", type=float, default=1.0, help="per-step penalty for --limit-guard penalty")
    g.add_argument("--no-palm-drag-guard", action="store_true",
                   help="do not end episodes when the palm drags on the floor")
    g.add_argument("--flight-guard", default="terminate", choices=["terminate", "off"],
                   help="walking rule R1: end the episode when no walking fingertip touches the floor for more"
                        " than 1 control step (a flight = hopping)")
    g.add_argument("--nontip-guard", default="terminate", choices=["terminate", "off"],
                   help="walking rule R3: end the episode when any part other than a walking fingertip carries"
                        " floor load")
    g.add_argument("--alternation-guard", default="penalty", choices=["penalty", "terminate", "off"],
                   help="walking rule R2: the same finger may not step twice in a row; penalty while learning,"
                        " terminate once the policy alternates")
    g.add_argument("--alternation-penalty", type=float, default=1.0, help="reward subtracted per R2 violation")
    g.add_argument("--forward-speed-cap", type=float, default=0.0,
                   help="m/s; forward reward stops growing above this speed (0 = off), so sprinting/lunging"
                        " never pays more than walking at the cap")
    g.add_argument("--overspeed", default="cap", choices=["cap", "penalty"],
                   help="above --forward-speed-cap: cap = excess earns nothing; penalty = excess is a net loss")
    g.add_argument("--slip-penalty", type=float, default=0.0,
                   help="walking rule R4: reward -= this x summed fingertip sliding speed (m/s) per step")
    g.add_argument("--recontact-penalty", type=float, default=0.0,
                   help="walking rule R5: reward -= this per fingertip re-contact after < 0.06 s off the floor")
    g.add_argument("--slip-excess-penalty", type=float, default=0.0,
                   help="R4 hinge: reward -= this x sum over tips of max(0, sliding speed - --slip-excess-threshold)")
    g.add_argument("--slip-excess-threshold", type=float, default=0.008, help="m/s, see --slip-excess-penalty")
    g.add_argument("--stall-penalty", type=float, default=0.0,
                   help="reward -= this per step while the mean forward speed over the last --stall-window steps is"
                        " below --stall-speed (after the first window); = alive_bonus makes standing still earn nothing")
    g.add_argument("--stall-speed", type=float, default=0.01, help="m/s, see --stall-penalty")
    g.add_argument("--stall-window", type=int, default=50, help="control steps (50 = 1 s), see --stall-penalty")
    g.add_argument("--stance-penalty", type=float, default=0.0,
                   help="R6: reward -= up to this per step when one fingertip carries less than its share of the "
                        "fingertip load over the last --stance-window steps (0 = off)")
    g.add_argument("--flight-tol", type=int, default=None,
                   help="R1: no-contact control steps allowed before --flight-guard ends the episode "
                        "(default: rl_common.FLIGHT_TOL, the eval rule)")
    g.add_argument("--flight-penalty", type=float, default=0.0, help="R1: reward -= this per no-contact control step")
    g.add_argument("--stance-window", type=int, default=50, help="control steps (50 = 1 s), see --stance-penalty")
    g.add_argument("--residual-scale", type=float, default=0.0,
                   help="> 0: policy acts as a correction around the stand pose, env action ="
                        " clip(stand + scale * policy, -1, 1) (ResidualAction); 0: absolute joint targets")
    g.add_argument("--residual-base", default="reset", choices=list(RESIDUAL_BASES),
                   help="stand pose of --residual-scale: reset = the env's pose at reset; v1_stand = the planar"
                        " keyframe before the v3 env change, which every earlier planar run was trained around"
                        " (use it to continue or compare with those runs)")
    g.add_argument("--max-episode-steps", type=int, default=None,
                   help="training episode length (default: the env's registered limit, 1000 = 20 s)")

    p = ap.add_argument_group("PPO")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--n-steps", type=int, default=1024, help="rollout length per env")
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--n-epochs", type=int, default=10)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-range", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=None)
    p.add_argument("--log-std-init", type=float, default=-1.0,
                   help="initial log std of the Gaussian policy; -1 gives std ~0.37 on [-1, 1] actions")
    p.add_argument("--net", type=int, nargs="+", default=[256, 256], help="hidden sizes for policy and value nets")
    p.add_argument("--no-norm-reward", action="store_true", help="normalize observations only")
    p.add_argument("--device", default="cpu", help="cpu is usually fastest for small MLPs")
    p.add_argument("--torch-threads", type=int, default=1,
                   help="threads for the PPO update in the main process (1 avoids fighting the env workers)")

    l = ap.add_argument_group("logging")
    l.add_argument("--eval-every", type=int, default=100_000, help="env steps between evaluations (0 = off)")
    l.add_argument("--eval-episodes", type=int, default=5)
    l.add_argument("--checkpoint-every", type=int, default=500_000, help="env steps between checkpoints (0 = off)")
    return ap


def parse_args(argv=None):
    """Parse twice: first to find --config, then with the config file's values as defaults."""
    ap = build_parser()
    pre, _ = ap.parse_known_args(argv)
    file_cfg = {}
    if pre.config:
        import json

        file_cfg = json.loads(Path(pre.config).read_text(encoding="utf-8"))
        known = {a.dest for a in ap._actions}
        unknown = sorted(k for k in file_cfg if k not in known and not k.startswith("_"))
        if unknown:
            raise SystemExit(f"{pre.config}: unknown keys {unknown}")
        ap.set_defaults(**{k: v for k, v in file_cfg.items() if not k.startswith("_")})
    args = ap.parse_args(argv)
    # Record which settings differ from the frozen file (command-line overrides).
    args._overrides = {k: getattr(args, k) for k, v in file_cfg.items()
                       if not k.startswith("_") and getattr(args, k) != v}
    args._file_cfg = file_cfg
    return args


def env_kwargs_from_args(args) -> dict:
    kw = parse_kv(args.env_kwarg)
    if args.friction_range is not None:
        kw["friction_range"] = tuple(args.friction_range)
    if args.push_range is not None:
        kw["push_force_range"] = tuple(args.push_range)
    return kw


def main():
    args = parse_args()

    import numpy as np
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback, EvalCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

    class WalkInfoCallback(BaseCallback):
        """Log walking quantities from the env's info dict to TensorBoard."""

        def _on_training_start(self):
            self.start_x = [None] * self.training_env.num_envs

        def _on_rollout_start(self):
            self.buf = {"x_velocity": [], "palm_height": [], "upright": [], "touch_any": []}

        def _on_step(self):
            for i, (info, done) in enumerate(zip(self.locals["infos"], self.locals["dones"])):
                x = info.get("x_position", np.nan)
                if self.start_x[i] is None:  # first step of an episode (off by one step, fine for logging)
                    self.start_x[i] = x
                self.buf["x_velocity"].append(info.get("x_velocity", np.nan))
                self.buf.setdefault("forward_capped", []).append(float(info.get("forward_capped", False)))
                self.buf.setdefault("gait_slip_speed", []).append(float(info.get("gait_slip_speed", 0.0)))
                self.buf.setdefault("gait_short_recontacts_per_s", []).append(
                    float(info.get("gait_short_recontacts", 0)) * 50.0)
                self.buf["palm_height"].append(info.get("palm_height", np.nan))
                self.buf["upright"].append(info.get("upright", np.nan))
                self.buf.setdefault("base_limit", []).append(float(info.get("base_limit", False)))
                self.buf.setdefault("base_tilt", []).append(float(info.get("base_tilt", False)))
                self.buf.setdefault("stalled", []).append(float(info.get("stalled", False)))
                if info.get("stance_share") is not None:  # R6: smallest fingertip load share over the last 1 s
                    self.buf.setdefault("stance_min_share", []).append(float(info["stance_share"]))
                if info.get("gait_steps"):  # share of steps that repeat the previous finger (R2)
                    self.buf.setdefault("gait_repeat_per_step", []).append(float(info.get("gait_repeat", False)))
                self.buf.setdefault("gait_steps_per_s", []).append(float(info.get("gait_steps", 0)) * 50.0)
                touch = info.get("touch")
                if touch is not None:
                    self.buf["touch_any"].append(float(np.any(np.asarray(touch) > 0)))
                if done:  # infos of a done step still describe the terminal state (before auto-reset)
                    self.logger.record_mean("walk/episode_distance", x - self.start_x[i])
                    self.logger.record_mean("walk/fell", float(not info.get("TimeLimit.truncated", False)))
                    for why in ("base_limit", "tilt", "palm_drag", "flight", "non_tip", "alternation"):
                        self.logger.record_mean(f"guard/end_{why}", float(info.get("guard_end") == why))
                    self.start_x[i] = None
            return True

        def _on_rollout_end(self):
            for k, v in self.buf.items():
                if v:
                    self.logger.record(f"walk/{k}", float(np.nanmean(v)))

    env_kwargs = env_kwargs_from_args(args)

    import preflight

    checks = preflight.run_checks(args.env, args.limit_guard, args.config, walk_guards={
        "flight": args.flight_guard, "alternation": args.alternation_guard, "nontip": args.nontip_guard})
    if not preflight.report(checks) and not args.skip_preflight:
        raise SystemExit(1)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    name = args.name or f"{args.env}_s{args.seed}_{stamp}"
    run_dir = Path(args.out) / name
    run_dir.mkdir(parents=True, exist_ok=False)

    torch.set_num_threads(args.torch_threads)  # many env processes + one small MLP: avoid oversubscription
    vec_cls = DummyVecEnv if (args.dummy_vec or args.n_envs == 1) else SubprocVecEnv
    # Guard inside Monitor (see GuardedEnv), so episodes the guard ends are recorded and evaluated.
    guard_kwargs = dict(mode=args.limit_guard, penalty=args.limit_penalty, palm_drag=not args.no_palm_drag_guard,
                        flight=args.flight_guard, nontip=args.nontip_guard, alternation=args.alternation_guard,
                        alternation_penalty=args.alternation_penalty, forward_speed_cap=args.forward_speed_cap,
                        overspeed=args.overspeed, slip_penalty=args.slip_penalty,
                        recontact_penalty=args.recontact_penalty, stall_penalty=args.stall_penalty,
                        stall_speed=args.stall_speed, stall_window=args.stall_window,
                        slip_excess_penalty=args.slip_excess_penalty, slip_excess_threshold=args.slip_excess_threshold,
                        stance_penalty=args.stance_penalty, stance_window=args.stance_window,
                        flight_tol=args.flight_tol, flight_penalty=args.flight_penalty)
    guarded = GuardedEnv(args.env, residual_scale=args.residual_scale, residual_base=args.residual_base,
                         **guard_kwargs)
    gym_kwargs = {} if args.max_episode_steps is None else {"max_episode_steps": args.max_episode_steps}
    venv = make_vec_env(guarded, n_envs=args.n_envs, seed=args.seed, vec_env_cls=vec_cls,
                        env_kwargs={**to_tuple_ranges(env_kwargs), **gym_kwargs})
    venv = VecNormalize(venv, norm_obs=True, norm_reward=not args.no_norm_reward, clip_obs=10.0, gamma=args.gamma)

    callbacks = [WalkInfoCallback()]
    if args.eval_every > 0:
        eval_env = make_vec_env(guarded, n_envs=1, seed=args.seed + 10_000, vec_env_cls=DummyVecEnv,
                                env_kwargs={**to_tuple_ranges(env_kwargs), **gym_kwargs})
        eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0, training=False)
        callbacks.append(EvalCallback(
            eval_env,
            n_eval_episodes=args.eval_episodes,
            eval_freq=max(args.eval_every // args.n_envs, 1),
            best_model_save_path=str(run_dir / "best"),
            log_path=str(run_dir / "eval"),
            deterministic=True,
            callback_on_new_best=save_vecnormalize_cb(run_dir / "best" / "vecnormalize.pkl"),
        ))
    if args.checkpoint_every > 0:
        callbacks.append(CheckpointCallback(
            save_freq=max(args.checkpoint_every // args.n_envs, 1),
            save_path=str(run_dir / "checkpoints"),
            name_prefix="rl_model",
            save_vecnormalize=True,
        ))

    rollout = args.n_steps * args.n_envs
    batch_size = min(args.batch_size, rollout)
    if batch_size != args.batch_size:
        print(f"batch_size {args.batch_size} > rollout size {rollout} (n_steps x n_envs); using {batch_size}.")
    ppo_kwargs = dict(
        learning_rate=args.lr, n_steps=args.n_steps, batch_size=batch_size, n_epochs=args.n_epochs,
        gamma=args.gamma, gae_lambda=args.gae_lambda, clip_range=args.clip_range, ent_coef=args.ent_coef,
        vf_coef=args.vf_coef, max_grad_norm=args.max_grad_norm, target_kl=args.target_kl,
        policy_kwargs=dict(net_arch=dict(pi=list(args.net), vf=list(args.net)), log_std_init=args.log_std_init),
    )
    config = {
        "env_id": args.env,
        "env_kwargs": env_kwargs,
        "seed": args.seed,
        "total_steps": args.total_steps,
        "n_envs": args.n_envs,
        "norm_reward": not args.no_norm_reward,
        "guard": guard_kwargs,
        "residual_scale": args.residual_scale,
        "residual_base": args.residual_base,
        "forward_speed_cap": args.forward_speed_cap,
        "init_from": args.init_from,
        "walking_rules": {"flight_tol_steps": FLIGHT_TOL, "min_swing_steps": MIN_SWING, "contact_N": CONTACT_N},
        "max_episode_steps": args.max_episode_steps,
        "config_file": args.config,
        "config_file_contents": args._file_cfg,
        "overrides_of_config_file": args._overrides,
        "preflight": checks,
        "preflight_skipped": bool(args.skip_preflight),
        "ppo": ppo_kwargs,
        "command_args": {k: v for k, v in vars(args).items() if not k.startswith("_")},
        **provenance(),
    }
    save_json(run_dir / "config.json", config)
    if config["git"]["dirty"]:
        print("WARNING: uncommitted changes in tracked files; results are tied to commit", config["git"]["commit"][:8],
              "plus local edits.")

    model = PPO("MlpPolicy", venv, seed=args.seed, device=args.device, verbose=1,
                tensorboard_log=str(run_dir / "tb"), **ppo_kwargs)
    if args.init_from:
        import pickle

        src = Path(args.init_from)
        src_cfg = load_json(src / "config.json")
        if env_family(src_cfg["env_id"]) != env_family(args.env):
            raise SystemExit(f"--init-from {src} was trained on {src_cfg['env_id']}, not {args.env}")
        if src_cfg["env_id"] != args.env:  # e.g. v1 -> v3: same env family, base limits removed ([ENV] PR #7)
            print(f"NOTE: --init-from {src} was trained on {src_cfg['env_id']}; continuing on {args.env}.")
        if float(src_cfg.get("residual_scale", 0.0) or 0.0) != float(args.residual_scale):
            raise SystemExit(f"--init-from {src} used residual_scale {src_cfg.get('residual_scale')}, this run"
                             f" {args.residual_scale}; the action meaning would change")
        if args.residual_scale > 0 and run_residual_base(src_cfg) != args.residual_base:
            raise SystemExit(f"--init-from {src} used residual base {run_residual_base(src_cfg)}, this run"
                             f" {args.residual_base}; the action meaning would change")
        src_model, src_vn = find_model(src, "best")
        model.set_parameters(str(src_model), exact_match=True, device=args.device)
        if src_vn is not None:
            with open(src_vn, "rb") as f:
                old = pickle.load(f)
            venv.obs_rms = old.obs_rms  # same observations; reward scale differs, so ret_rms starts fresh
        print(f"Initialized from {src_model}" + (f" (+ obs stats {src_vn.name})" if src_vn else ""))
    print(f"Run folder: {run_dir}")
    print(f"env={args.env} kwargs={env_kwargs} n_envs={args.n_envs} total_steps={args.total_steps}")
    t0 = time.time()
    try:
        model.learn(total_timesteps=args.total_steps, callback=CallbackList(callbacks), progress_bar=False)
    except KeyboardInterrupt:
        print("Interrupted; saving the current model.")
    finally:
        # Ctrl+C on Windows also reaches the worker processes, so closing them may fail;
        # save the model and normalization statistics first and never let close() hide them.
        model.save(str(run_dir / "final_model"))
        venv.save(str(run_dir / "vecnormalize.pkl"))
        try:
            venv.close()
        except Exception as exc:  # noqa: BLE001
            print(f"(ignored error while closing env workers: {exc!r})")
    config["train_seconds"] = round(time.time() - t0, 1)
    config["steps_done"] = int(model.num_timesteps)
    save_json(run_dir / "config.json", config)
    print(f"Done in {config['train_seconds']:.0f} s, {model.num_timesteps} steps. Saved to {run_dir}")
    print(f"Evaluate with: python scripts/eval_policy.py --run {run_dir}")


def save_vecnormalize_cb(path: Path):
    """EvalCallback hook: save the training VecNormalize next to each new best model."""
    from stable_baselines3.common.callbacks import BaseCallback

    class Cb(BaseCallback):
        def _on_step(self):
            vn = self.model.get_vec_normalize_env()
            if vn is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                vn.save(str(path))
            return True

    return Cb()


if __name__ == "__main__":  # required on Windows: SubprocVecEnv spawns workers that re-import this file
    main()
