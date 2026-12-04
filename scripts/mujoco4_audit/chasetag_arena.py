"""Arena use of the full-body chase-tag model in the cases of
test_arena_fits_every_contact_and_limit_active.

The cases are the nominal reset, the body buried in the hfield with 10 rad joint margins,
and the same with 5 m contact margins. For each case this prints the largest
maxuse_arena, ncon and nefc over 3 seeded poses. Run it once per MuJoCo version:

    python -P scripts/mujoco4_audit/chasetag_arena.py
"""

from __future__ import annotations

import mujoco
import numpy as np


def arena_use(model, rng, bury: bool) -> tuple[int, int, int]:
    if bury:
        model.geom_pos[model.geom("terrain").id] = 0.0
        model.hfield_data[:] = rng.uniform(0.6, 1.0, model.hfield_data.size)
    data = mujoco.MjData(model)
    use = ncon = nefc = 0
    for _ in range(3):
        mujoco.mj_resetData(model, data)
        if bury:
            quat = rng.normal(size=4)
            data.qpos[3:7] = quat / np.linalg.norm(quat)
            data.qpos[2] = 0.45
        mujoco.mj_forward(model, data)
        use = max(use, data.maxuse_arena)
        ncon, nefc = max(ncon, data.ncon), max(nefc, data.nefc)
    return use, ncon, nefc


def main() -> None:
    from myosuite.envs.myo.tasks.challenge.chase_tag_fb_model import (
        build_fullbody_chasetag_spec,
    )

    spec = build_fullbody_chasetag_spec()
    nominal = spec.compile()
    cases = [("nominal reset", arena_use(nominal, None, False))]
    for joint in spec.joints:
        if joint.type != mujoco.mjtJoint.mjJNT_FREE:
            joint.margin = 10.0
    rng = np.random.default_rng(0)
    cases.append(("buried, 10 rad joint margins", arena_use(spec.compile(), rng, True)))
    for geom in spec.geoms:
        if geom.contype or geom.conaffinity:
            geom.margin = 5.0
    for pair in spec.pairs:
        pair.margin = 5.0
    rng = np.random.default_rng(0)
    cases.append(("plus 5 m contact margins", arena_use(spec.compile(), rng, True)))
    for name, (use, ncon, nefc) in cases:
        print(
            f"MuJoCo {mujoco.__version__} | {name} | {use / 2**20:.2f} MiB of "
            f"{nominal.narena / 2**20:.0f} MiB | ncon {ncon} | nefc {nefc}"
        )


if __name__ == "__main__":
    main()
