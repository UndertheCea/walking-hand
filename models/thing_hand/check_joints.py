"""Sanity-check that the hand scenes load and actuators move.

Usage (from this directory or with PYTHONPATH set)::

    python models/thing_hand/check_joints.py
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
SCENES = ["scene.xml", "scene_spatial.xml"]


def main():
    for sc in SCENES:
        path = HERE / sc
        m = mujoco.MjModel.from_xml_path(str(path))
        print(
            f"== {sc}: nq={m.nq} nv={m.nv} nu={m.nu} "
            f"gravity={m.opt.gravity} mass={1000 * m.body_mass.sum():.0f} g"
        )

    # Detailed joint/actuator check on the planar scene.
    m = mujoco.MjModel.from_xml_path(str(HERE / "scene.xml"))
    print("joints:", [m.joint(i).name for i in range(m.njnt)])
    print(
        "actuators:",
        [(m.actuator(i).name, m.actuator_ctrlrange[i].round(2).tolist()) for i in range(m.nu)],
    )
    d = mujoco.MjData(m)

    def cons():
        return sorted(
            {
                m.geom(d.contact[i].geom1).name + "|" + m.geom(d.contact[i].geom2).name
                for i in range(d.ncon)
            }
        )

    def qa(n):
        return m.jnt_qposadr[m.joint(n).id]

    def tip(f):
        return d.site_xpos[m.site(f + "_tip").id].copy()

    def setq(**kw):
        mujoco.mj_resetData(m, d)
        for k, v in kw.items():
            d.qpos[qa(k)] = v
        for f in ["index", "middle", "ring"]:
            try:
                d.qpos[qa(f + "_dip")] = 0.7 * d.qpos[qa(f + "_pip")]
            except KeyError:
                pass
        mujoco.mj_forward(m, d)

    setq()
    print("all zero: contacts", cons())
    if m.nkey > 0:
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        print("stand keyframe: contacts", cons())

    setq()
    t0 = tip("index")
    setq(index_abd=0.3)
    print("index_abd +0.3: tip moves (world) mm", (1000 * (tip("index") - t0)).round(1))

    # Drive each actuator toward mid-range and check motion.
    for i in range(m.nu):
        mujoco.mj_resetData(m, d)
        d.ctrl[:] = 0
        j = m.actuator_trnid[i, 0]
        lo, hi = m.actuator_ctrlrange[i]
        tgt = lo + 0.7 * (hi - lo)
        d.ctrl[i] = tgt
        for _ in range(500):
            mujoco.mj_step(m, d)
        print(
            f"  slider {m.actuator(i).name:15s} -> target {tgt:+.2f} "
            f"reached {d.qpos[m.jnt_qposadr[j]]:+.3f} rad"
        )


if __name__ == "__main__":
    main()
