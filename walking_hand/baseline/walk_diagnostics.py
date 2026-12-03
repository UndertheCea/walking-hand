"""Record and plot walk diagnostics: palm desired vs actual, CoM vs support."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def palm_yaw(env) -> float:
    if getattr(env, "root_yaw_adr", None) is None:
        return 0.0
    return float(env.data.qpos[env.root_yaw_adr])


def palm_xyz(env) -> np.ndarray:
    return np.asarray(env.data.site_xpos[env.imu_site], dtype=np.float64).copy()


def support_tips_xy(env) -> np.ndarray:
    """Contacting active tips in world xy (fallback: all active tips)."""
    tips = env._tip_positions()[env.active_tip_idx]
    contact = env._contact_flags(0.08)[env.active_tip_idx] > 0.5
    if np.any(contact):
        return tips[contact][:, :2].copy()
    return tips[:, :2].copy()


def desired_refs_from_policy(policy, dim: str) -> dict:
    """Nominal references the walk controllers try to hold / track."""
    if dim == "3d":
        g = getattr(policy, "force_gains", None)
        z_des = float(getattr(g, "z_des", 0.10))
        vx_des = float(getattr(g, "vx_des", 0.0))
        pitch_des = float(getattr(g, "pitch_ref", 1.20))
    else:
        # Walk2D: tall planar stand (~10 cm). Pitch hold = keyframe (filled in at record).
        z_des = 0.10
        # Rough open-loop progress: one step length per gait cycle.
        vx_des = float(getattr(policy, "step_length", 0.025)) * (
            float(getattr(policy, "omega", 2 * np.pi * 0.5)) / (2.0 * np.pi)
        )
        pitch_des = None  # set from initial palm pitch in record_walk
    return {
        "z_des": z_des,
        "vx_des": vx_des,
        "y_des": 0.0,
        "roll_des": 0.0,
        "pitch_des": pitch_des,
        "yaw_des": 0.0,
    }


def record_walk(env, policy, *, seed: int = 0, max_steps: int | None = None) -> dict:
    """Roll out one walk episode and return time-series arrays."""
    raw = env.unwrapped
    obs, info = env.reset(seed=seed)
    if hasattr(policy, "set_env"):
        policy.set_env(raw)
    if hasattr(policy, "reset"):
        policy.reset()

    dim = "3d" if "Walk3D" in type(policy).__name__ else "2d"
    refs = desired_refs_from_policy(policy, dim)
    if refs["pitch_des"] is None:
        # Walk2D has no explicit pitch_ref — hold the reset/stand pitch.
        refs["pitch_des"] = float(raw._roll_pitch()[1])
    x0 = float(info["x_position"])
    y0 = float(info.get("y_position", 0.0))
    t0 = float(raw.data.time)

    times = []
    palm_pos = []
    palm_rpy = []
    des_pos = []
    des_rpy = []
    com_xy = []
    com_rel = []
    support = []  # list of (k, 2) tip xy
    contacts = []

    steps = 0
    while True:
        t = float(raw.data.time) - t0
        pos = palm_xyz(raw)
        roll, pitch = raw._roll_pitch()
        yaw = palm_yaw(raw)
        com = raw._subtree_com()
        tip_xy = support_tips_xy(raw)
        cflags = raw._contact_flags(0.08)[raw.active_tip_idx]

        # Desired: constant height/attitude; x tracks open-loop vx; y held at start.
        des_p = np.array(
            [x0 + refs["vx_des"] * t, y0 + refs["y_des"], refs["z_des"]],
            dtype=np.float64,
        )
        des_o = np.array(
            [refs["roll_des"], refs["pitch_des"], refs["yaw_des"]],
            dtype=np.float64,
        )

        times.append(t)
        palm_pos.append(pos)
        palm_rpy.append([roll, pitch, yaw])
        des_pos.append(des_p)
        des_rpy.append(des_o)
        com_xy.append(com[:2].copy())
        com_rel.append(raw._com_in_support().copy())
        support.append(tip_xy)
        contacts.append(cflags.copy())

        obs, _, term, trunc, info = env.step(policy(obs))
        steps += 1
        if term or trunc or (max_steps is not None and steps >= max_steps):
            break

    return {
        "dim": "3d" if "Walk3D" in type(policy).__name__ else "2d",
        "controller": type(policy).__name__,
        "seed": seed,
        "steps": steps,
        "dt": float(raw.dt),
        "refs": refs,
        "t": np.asarray(times, dtype=np.float64),
        "palm_pos": np.asarray(palm_pos, dtype=np.float64),
        "palm_rpy": np.asarray(palm_rpy, dtype=np.float64),
        "des_pos": np.asarray(des_pos, dtype=np.float64),
        "des_rpy": np.asarray(des_rpy, dtype=np.float64),
        "com_xy": np.asarray(com_xy, dtype=np.float64),
        "com_rel": np.asarray(com_rel, dtype=np.float64),
        "support": support,
        "contacts": contacts,
        "ended": "fell" if term else "time_limit",
        "x0": x0,
        "y0": y0,
    }


def _polygon_close(xy: np.ndarray) -> np.ndarray:
    if xy.shape[0] == 0:
        return xy
    if xy.shape[0] == 1:
        return np.vstack([xy, xy])
    return np.vstack([xy, xy[0]])


def plot_diagnostics(trace: dict, out_dir: Path) -> list[Path]:
    """Write palm + CoM diagnostic figures. Returns paths written."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    t = trace["t"]
    palm = trace["palm_pos"]
    des_p = trace["des_pos"]
    rpy = trace["palm_rpy"]
    des_o = trace["des_rpy"]
    com = trace["com_xy"]
    com_rel = trace["com_rel"]
    title = f"{trace['controller']}  seed={trace['seed']}  ended={trace['ended']}"

    # ---- Palm position: actual vs desired ----
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    labels = ["x (m)", "y (m)", "z height (m)"]
    for i, ax in enumerate(axes):
        ax.plot(t, palm[:, i], label="actual", color="#4C78A8")
        ax.plot(t, des_p[:, i], label="desired", color="#F58518", linestyle="--")
        ax.set_ylabel(labels[i])
        ax.grid(alpha=0.3)
        if i == 0:
            ax.set_title(f"Palm position — {title}")
            ax.legend(loc="best")
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    p = out_dir / "palm_position.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    written.append(p)

    # ---- Palm orientation ----
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    olabels = ["roll (rad)", "pitch (rad)", "yaw (rad)"]
    for i, ax in enumerate(axes):
        ax.plot(t, rpy[:, i], label="actual", color="#4C78A8")
        ax.plot(t, des_o[:, i], label="desired", color="#F58518", linestyle="--")
        ax.set_ylabel(olabels[i])
        ax.grid(alpha=0.3)
        if i == 0:
            ax.set_title(f"Palm orientation — {title}")
            ax.legend(loc="best")
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    p = out_dir / "palm_orientation.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    written.append(p)

    # ---- CoM relative to support centroid ----
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    axes[0].plot(t, com_rel[:, 0], label="com_x − support_x", color="#4C78A8")
    axes[0].axhline(0.0, color="#F58518", linestyle="--", label="desired (0)")
    axes[0].set_ylabel("Δx (m)")
    axes[0].legend(loc="best")
    axes[0].set_title(f"CoM in support frame — {title}")
    axes[0].grid(alpha=0.3)
    axes[1].plot(t, com_rel[:, 1], label="com_y − support_y", color="#4C78A8")
    axes[1].axhline(0.0, color="#F58518", linestyle="--", label="desired (0)")
    axes[1].set_ylabel("Δy (m)")
    axes[1].set_xlabel("time (s)")
    axes[1].legend(loc="best")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    p = out_dir / "com_in_support.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    written.append(p)

    # ---- Top-down: CoM path + support polygons over time ----
    fig, ax = plt.subplots(figsize=(8, 7))
    # Draw a subset of support polygons colored by time.
    n = len(trace["support"])
    idxs = np.linspace(0, n - 1, num=min(40, n), dtype=int)
    cmap = plt.cm.viridis
    for k, i in enumerate(idxs):
        poly = _polygon_close(np.asarray(trace["support"][i], dtype=np.float64))
        color = cmap(k / max(len(idxs) - 1, 1))
        ax.plot(poly[:, 0], poly[:, 1], color=color, alpha=0.35, linewidth=1.0)
    ax.plot(com[:, 0], com[:, 1], color="#E45756", linewidth=1.5, label="CoM path")
    ax.scatter(com[0, 0], com[0, 1], c="#E45756", s=40, zorder=5, label="CoM start")
    ax.scatter(com[-1, 0], com[-1, 1], c="#54A24B", s=40, zorder=5, label="CoM end")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("world x (m)")
    ax.set_ylabel("world y (m)")
    ax.set_title(f"CoM vs support polygon (time-colored) — {title}")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = out_dir / "com_vs_support_topdown.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    written.append(p)

    # ---- Snapshot grid: CoM inside polygon at a few times ----
    snap_idxs = np.linspace(0, n - 1, num=min(6, n), dtype=int)
    cols = min(3, len(snap_idxs))
    rows = int(np.ceil(len(snap_idxs) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.6 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.set_visible(False)
    for k, i in enumerate(snap_idxs):
        ax = axes[k // cols][k % cols]
        ax.set_visible(True)
        poly = np.asarray(trace["support"][i], dtype=np.float64)
        closed = _polygon_close(poly)
        ax.fill(closed[:, 0], closed[:, 1], color="#B5EAD7", alpha=0.5, label="support")
        ax.plot(closed[:, 0], closed[:, 1], color="#2A9D8F", linewidth=1.5)
        ax.scatter(poly[:, 0], poly[:, 1], c="#2A9D8F", s=30, zorder=4)
        ax.scatter(com[i, 0], com[i, 1], c="#E45756", s=50, zorder=5, label="CoM")
        mid = poly.mean(axis=0)
        ax.scatter(mid[0], mid[1], c="#F58518", s=36, marker="x", zorder=5, label="centroid")
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"t = {t[i]:.2f} s")
        ax.grid(alpha=0.25)
        if k == 0:
            ax.legend(loc="best", fontsize=8)
    fig.suptitle(f"Support polygon snapshots — {title}")
    fig.tight_layout()
    p = out_dir / "support_snapshots.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    written.append(p)

    # Save raw arrays for later analysis.
    np.savez_compressed(
        out_dir / "trace.npz",
        t=trace["t"],
        palm_pos=trace["palm_pos"],
        palm_rpy=trace["palm_rpy"],
        des_pos=trace["des_pos"],
        des_rpy=trace["des_rpy"],
        com_xy=trace["com_xy"],
        com_rel=trace["com_rel"],
    )
    written.append(out_dir / "trace.npz")
    return written
