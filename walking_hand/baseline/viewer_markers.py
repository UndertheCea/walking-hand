"""Lightweight overlays for CoM, fingertip contacts, and support region.

Works with a live ``mujoco.viewer`` user_scn or returns arrays for matplotlib.
"""
from __future__ import annotations

import numpy as np


def support_polygon_xy(tips: np.ndarray, com: np.ndarray):
    """Return tip segment endpoints and CoM projection for 2-finger support."""
    tips = np.asarray(tips, dtype=np.float64)
    com = np.asarray(com, dtype=np.float64)
    return tips[:, :2], com[:2]


def contact_force_proxy(touch: np.ndarray, tips: np.ndarray, scale: float = 0.02):
    """Vertical force markers from touch sensors (proxy GRF)."""
    touch = np.asarray(touch, dtype=np.float64)
    tips = np.asarray(tips, dtype=np.float64)
    starts = tips.copy()
    ends = tips.copy()
    ends[:, 2] += scale * np.maximum(touch, 0.0)
    return starts, ends


def add_viewer_markers(viewer, env, *, com_rgba=(1, 0.2, 0.2, 0.9), tip_rgba=(0.2, 1, 0.2, 0.8)):
    """Append CoM sphere, tip spheres, support line, and touch force lines to viewer.user_scn."""
    try:
        from mujoco import mjv_initGeom, mjtGeom, mjv_connector
    except ImportError:
        return

    info_tips = env._tip_positions()
    com = env._subtree_com()
    touch = env._touch()
    scn = viewer.user_scn
    scn.ngeom = 0

    def _add_sphere(pos, rgba, size=0.008):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mjv_initGeom(
            g,
            type=mjtGeom.mjGEOM_SPHERE,
            size=[size, 0, 0],
            pos=pos,
            mat=np.eye(3).flatten(),
            rgba=rgba,
        )
        scn.ngeom += 1

    def _add_line(a, b, rgba, width=0.003):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mjv_initGeom(
            g,
            type=mjtGeom.mjGEOM_CAPSULE,
            size=[width, 0, 0],
            pos=0.5 * (a + b),
            mat=np.eye(3).flatten(),
            rgba=rgba,
        )
        mjv_connector(g, mjtGeom.mjGEOM_CAPSULE, width, a, b)
        scn.ngeom += 1

    _add_sphere(com, com_rgba, size=0.01)
    active = info_tips[getattr(env, "active_tip_idx", np.arange(len(info_tips)))]
    for t in active:
        _add_sphere(t, tip_rgba, size=0.007)
    # Support polygon edges (2F segment or 3F triangle).
    n_a = len(active)
    for i in range(n_a):
        a = active[i].copy()
        b = active[(i + 1) % n_a].copy()
        a[2] = b[2] = 0.0
        _add_line(a, b, (0.9, 0.9, 0.2, 0.9), width=0.002)
    # Project CoM to floor → support centroid.
    com_floor = com.copy()
    com_floor[2] = 0.0
    mid = active.mean(axis=0).copy()
    mid[2] = 0.0
    _add_line(com_floor, mid, (1.0, 0.4, 0.1, 0.8), width=0.002)
    starts, ends = contact_force_proxy(touch, info_tips)
    for a, b in zip(starts, ends):
        _add_line(a, b, (0.3, 0.6, 1.0, 0.9), width=0.003)


def snapshot_arrays(env):
    """Dict of arrays for offline plots."""
    tips = env._tip_positions()
    com = env._subtree_com()
    touch = env._touch()
    return {
        "tips_xy": tips[:, :2].copy(),
        "com_xy": com[:2].copy(),
        "com": com.copy(),
        "tips": tips.copy(),
        "touch": touch.copy(),
        "roll_pitch": np.array(env._roll_pitch()),
        "com_in_support": env._com_in_support(),
    }
