"""Compare the passive forces of the torso exosuit cables between MuJoCo versions.

MuJoCo 4.1.0 (69798e647) turned tendons with springlength "0 L" (cables) into pull-only
spring-dampers. myoTorsoExoPoseFixed-v0 has two such tendons. The first run records 400
states of a seeded random-action rollout; every run replays these states with mj_forward and
stores the cable lengths and the spring, damper and passive forces.

    python -P scripts/mujoco4_audit/exo_cable_forces.py record states.npz forces-4.0.1.npz
    python -P scripts/mujoco4_audit/exo_cable_forces.py record states.npz forces-4.1.0.npz
    python -P scripts/mujoco4_audit/exo_cable_forces.py compare forces-4.0.1.npz forces-4.1.0.npz
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ENV_ID = "myoTorsoExoPoseFixed-v0"
CABLES = ("Exo_LS_RL", "Exo_RS_LL")
FIELDS = ("ten_length", "ten_velocity", "qfrc_spring", "qfrc_damper", "qfrc_passive")


def record(states_path: Path, out_path: Path) -> None:
    import mujoco

    from myosuite import make_env

    env = make_env(ENV_ID)
    env.reset(seed=0)
    m, d = env.unwrapped.model, env.unwrapped.data
    if not states_path.exists():
        rng = np.random.default_rng(0)
        qpos, qvel, act = [], [], []
        for _ in range(400):
            env.step(rng.uniform(0, 1, env.action_space.shape))
            qpos.append(d.qpos.copy())
            qvel.append(d.qvel.copy())
            act.append(d.act.copy())
        np.savez(states_path, qpos=qpos, qvel=qvel, act=act)
    states = np.load(states_path)
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TENDON, n) for n in CABLES]
    rec = {k: [] for k in FIELDS}
    for qpos, qvel, act in zip(states["qpos"], states["qvel"], states["act"]):
        d.qpos[:], d.qvel[:], d.act[:] = qpos, qvel, act
        mujoco.mj_forward(m, d)
        rec["ten_length"].append(d.ten_length[ids].copy())
        rec["ten_velocity"].append(d.ten_velocity[ids].copy())
        for k in FIELDS[2:]:
            rec[k].append(getattr(d, k).copy())
    np.savez(
        out_path,
        mujoco=mujoco.__version__,
        stiffness=m.tendon_stiffness[ids],
        damping=m.tendon_damping[ids],
        lengthspring=m.tendon_lengthspring[ids],
        **{k: np.array(v) for k, v in rec.items()},
    )


def compare(a_path: Path, b_path: Path) -> None:
    a, b = np.load(a_path), np.load(b_path)
    print(
        f"MuJoCo {a['mujoco']} vs {b['mujoco']}: stiffness {a['stiffness']}, "
        f"damping {a['damping']}, springlength {a['lengthspring'].tolist()}"
    )
    L = a["ten_length"]
    print(f"cable length range {L.min():.4f} to {L.max():.4f} m")
    for k in FIELDS:
        print(
            f"{k}: max abs diff {np.abs(a[k] - b[k]).max():.3g}, "
            f"max abs {np.abs(a[k]).max():.3g}"
        )


if __name__ == "__main__":
    cmd, x, y = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    {"record": record, "compare": compare}[cmd](x, y)
