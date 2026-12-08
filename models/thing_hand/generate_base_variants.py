#!/usr/bin/env python3
"""Derive spatial / free-base hand/scene MJCF from the planar originals.

Does not require MakeHuman data. Run from repo root or this directory::

    python models/thing_hand/generate_base_variants.py

Writes:
  thing_hand_spatial.xml / scene_spatial.xml (y + yaw unlocked; full xyz+rpy hinges)
  thing_hand_free.xml / scene_free.xml       (freejoint)

Also rewrites planar ``scene.xml`` stand keyframe (root joints live in
``thing_hand.xml`` and must be edited there / via ``build_hand.py``).
"""
from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Base rotation hinges have no `range`: a joint limit must not act as a support
# (Austin / roadmap: fingertip balance, base_limit_frac ≈ 0).
PLANAR_ROOT = """      <!-- Planar walking plane: +x forward, +z up, pitch about +y. -->
      <joint name="root_x" type="slide" axis="1 0 0" damping="0"/>
      <joint name="root_z" type="slide" axis="0 0 1" damping="0"/>
      <joint name="root_pitch" type="hinge" axis="0 1 0" damping="0.02"/>"""

# Full floating base with explicit joints: unlocks lateral y and yaw.
SPATIAL_ROOT = """      <!-- Spatial: slide x/y/z + hinge roll/pitch/yaw (y and yaw unlocked). -->
      <joint name="root_x" type="slide" axis="1 0 0" damping="0"/>
      <joint name="root_y" type="slide" axis="0 1 0" damping="0"/>
      <joint name="root_z" type="slide" axis="0 0 1" damping="0"/>
      <joint name="root_yaw" type="hinge" axis="0 0 1" damping="0.02"/>
      <joint name="root_pitch" type="hinge" axis="0 1 0" damping="0.02"/>
      <joint name="root_roll" type="hinge" axis="1 0 0" damping="0.02"/>"""

FREE_ROOT = """      <!-- Free floating base: 6 DOF (3 slide + 3 ball via freejoint). -->
      <freejoint name="root"/>"""

# Tall planar stand (Austin stand_test_v1_residual candidate): balances on tips
# without leaning on a pitch stop. Finger qpos: (abd,mcp,pip,dip=0.7*pip) × 3.
FINGER_Q = (
    "-0.0695 0.7752 0.0896 0.0630 "
    "-0.1111 1.0952 0.1451 0.1020 "
    "0.0000 1.4495 1.3999 0.9799"
)
CTRL = "-0.0696 0.7723 0.0860 -0.1107 1.0872 0.1367 0.0000 1.4500 1.4000"
# Planar root: x, z, pitch (~0.78, was 0.84 which crept onto the old ±1.2 stop).
PLANAR_ROOT_Q = "-0.0814 0.1377 0.7815"
# Spatial tall stand (y + yaw unlocked). Same pitch; keep 3-tip triangle fingers.
SPATIAL_ROOT_Q = "-0.0814 0.0000 0.1377 0.0000 0.7815 0.0000"
SPATIAL_FINGER_Q = (
    "-0.3255 0.8383 0.0533 0.0373 "
    "-0.2717 0.9833 0.0985 0.0690 "
    "-0.1443 0.8079 0.0371 0.0260"
)
SPATIAL_CTRL = (
    "-0.3255 0.8383 0.0533 -0.2717 0.9833 0.0985 -0.1443 0.8079 0.0371"
)
# Freejoint: tall FK as free pose (pos + quat for pitch=0.7815 about +y).
FREE_ROOT_Q = "-0.0814 0.0000 0.1377 0.9246 0.0000 0.3810 0.0000"

# Palm mass: 0.226 (2F×3 motors) / 0.280 (3F×3 motors).
PALM_MASS_9 = "0.280"
PALM_MASS_6 = "0.226"


def _replace_root(xml: str, new_root: str) -> str:
    pattern = re.compile(
        r"(<body name=\"base\"[^>]*>\s*)(.*?)(\s*<body name=\"palm\")",
        re.DOTALL,
    )

    def repl(m: re.Match) -> str:
        return m.group(1) + new_root + m.group(3)

    out, n = pattern.subn(repl, xml, count=1)
    if n != 1:
        raise RuntimeError("failed to locate base/palm root joints in thing_hand.xml")
    return out


def _set_comment_base(xml: str, blurb: str) -> str:
    return re.sub(
        r"DIP = 0\.7 \* PIP \(linkage coupling\)\. Base:.*?;",
        f"DIP = 0.7 * PIP (linkage coupling). Base: {blurb};",
        xml,
        count=1,
        flags=re.DOTALL,
    )


def _set_palm_mass(xml: str, mass: str) -> str:
    return re.sub(
        r'(<geom name="palm_col"[^>]*mass=")[^"]+(")',
        rf"\g<1>{mass}\2",
        xml,
        count=1,
    )


def _scene(include: str, model_name: str, qpos: str, note: str, ctrl: str = CTRL) -> str:
    return f"""<mujoco model="{model_name}">
  <include file="{include}"/>
  <statistic center="0.05 0 0.05" extent="0.3"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.35 0.35 0.35" specular="0 0 0"/>
    <global azimuth="120" elevation="-20"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>
  <worldbody>
    <light pos="0.3 -0.3 1.2" dir="-0.2 0.2 -1" directional="true"/>
    <!-- Floor friction (first number) is the knob for the friction experiments. -->
    <!-- priority=1 so floor µ wins over tip class="col" µ=1.0 (MuJoCo max-combine). -->
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane" friction="1.0 0.005 0.0001" priority="1"/>
  </worldbody>
  <keyframe>
    <!-- {note} -->
    <key name="stand" qpos="{qpos}" ctrl="{ctrl}"/>
  </keyframe>
</mujoco>
"""


def main() -> None:
    planar = (HERE / "thing_hand.xml").read_text()
    # Ensure we start from planar root block (idempotent if already planar).
    if "freejoint" in planar.split('<body name="palm"')[0]:
        raise RuntimeError("thing_hand.xml looks free-base; expected planar root joints")

    spatial = _set_comment_base(
        _replace_root(planar, SPATIAL_ROOT),
        "spatial (slide x/y/z, hinge yaw/pitch/roll; y and yaw unlocked)",
    )
    spatial = _set_palm_mass(spatial, PALM_MASS_9)
    free = _set_comment_base(
        _replace_root(planar, FREE_ROOT),
        "6-DOF free joint (unconstrained floating base)",
    )
    free = _set_palm_mass(free, PALM_MASS_9)
    free = free.replace('<mujoco model="thing_hand">', '<mujoco model="thing_hand_free">', 1)
    spatial = spatial.replace('<mujoco model="thing_hand">', '<mujoco model="thing_hand_spatial">', 1)

    (HERE / "thing_hand_spatial.xml").write_text(spatial)
    (HERE / "thing_hand_free.xml").write_text(free)

    (HERE / "scene_spatial.xml").write_text(
        _scene(
            "thing_hand_spatial.xml",
            "thing_hand scene spatial",
            f"{SPATIAL_ROOT_Q} {SPATIAL_FINGER_Q}",
            "Spatial tall stand: y and yaw unlocked; three-tip support; palm ~10 cm.",
            ctrl=SPATIAL_CTRL,
        )
    )
    (HERE / "scene_free.xml").write_text(
        _scene(
            "thing_hand_free.xml",
            "thing_hand scene free",
            f"{FREE_ROOT_Q} {SPATIAL_FINGER_Q}",
            "Free-base tall stand (same finger pose as spatial); 9-motor palm mass.",
            ctrl=SPATIAL_CTRL,
        )
    )
    (HERE / "scene.xml").write_text(
        _scene(
            "thing_hand.xml",
            "thing_hand scene",
            f"{PLANAR_ROOT_Q} {FINGER_Q}",
            "Planar tall stand (Austin fingertip-balance pose); palm ~10 cm; no pitch stop.",
            ctrl=CTRL,
        )
    )
    # Drop legacy roll-only scenes if present.
    for legacy in ("thing_hand_roll.xml", "scene_roll.xml"):
        p = HERE / legacy
        if p.exists():
            p.unlink()
    print("wrote thing_hand_{spatial,free}.xml and scene_{spatial,free,planar}.xml")
    print(f"planar stand qpos: {PLANAR_ROOT_Q} {FINGER_Q}")


if __name__ == "__main__":
    main()
