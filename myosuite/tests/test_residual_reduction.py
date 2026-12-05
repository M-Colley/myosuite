# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""Residual reduction recovers mass properties and removes injected kinematic errors."""

from __future__ import annotations

import copy

import mujoco
import numpy as np
import pytest

from myosuite import make_env
from myosuite.biomechanics.computed_muscle_control import (
    ComputedMuscleControl,
    ComputedMuscleControlConfig,
)
from myosuite.biomechanics.inverse_dynamics import ClipKinematics
from myosuite.biomechanics.residual_reduction import (
    MAX_COM_SHIFT,
    ResidualReductionConfig,
    _root_rotation,
    adjust_mass_properties,
    foot_slip,
    residual_reduction,
    root_residual,
)
from myosuite.biomechanics.static_optimization import StaticOptimizationConfig
from myosuite.physics.joint_coupling import JointCouplings, project_joint_couplings
from myosuite.tests.test_computed_muscle_control import _FLOATING, _record

pytestmark = pytest.mark.tier1

# A torso with OpenSim's y-up body frame and a swinging limb; the torso's mass
# centre sits at the box centre.
_TORSO = """
<mujoco>
  <worldbody>
    <body name="torso" pos="0 0 1" quat=".7071068 .7071068 0 0"><freejoint/>
      <geom type="box" size=".12 .25 .08" mass="{torso}" pos="{x} 0 {z}"/>
      <body name="limb" pos="0 -.25 0"><joint name="hip" axis="0 0 1"/>
        <geom type="capsule" fromto="0 0 0 0 -.4 0" size=".04" mass="{limb}"/>
      </body>
    </body>
  </worldbody>
  <actuator><motor joint="hip" gear="3"/></actuator>
</mujoco>"""


def _torso(x: float = 0.0, z: float = 0.0, scale: float = 1.0) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(
        _TORSO.format(torso=10 * scale, limb=3 * scale, x=x, z=z)
    )


def _supported_motion(model: mujoco.MjModel) -> dict[str, np.ndarray]:
    """2 s of a swinging limb, the root held near its start by recorded root loads."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    start, weight = data.qpos.copy(), model.body_mass.sum() * 9.81
    gain = np.r_[np.full(3, 13.0), np.ones(3)]
    rec = {k: [] for k in ("qpos", "qvel", "qacc", "qfrc_applied")}
    for i in range(1001):
        error = np.empty(model.nv)
        mujoco.mj_differentiatePos(model, error, 1.0, data.qpos, start)
        data.qfrc_applied[:6] = gain * (400 * error[:6] - 20 * data.qvel[:6])
        data.qfrc_applied[2] += weight
        data.ctrl[0] = np.sin(2 * np.pi * 1.3 * data.time)
        mujoco.mj_forward(model, data)
        if i % 5 == 0:
            for k, values in rec.items():
                values.append(getattr(data, k).copy())
        mujoco.mj_step(model, data)
    return {k: np.array(v) for k, v in rec.items()}


def test_mass_centre_and_mass_are_recovered_from_known_loads() -> None:
    """The motion of a torso with its mass centre 30 mm and -20 mm off along the
    horizontal body axes, analysed with a centred mass and 8 % too light."""
    true = _torso(0.03, -0.02)
    ref = _supported_motion(true)
    assert np.degrees(np.ptp(ref["qpos"][:, 7])) > 40.0
    model = _torso(scale=0.92)
    adjusted, offset, mass_change = adjust_mass_properties(
        model,
        ref["qpos"],
        ref["qvel"],
        ref["qacc"],
        ref["qfrc_applied"],
        max_shift=0.05,
    )
    np.testing.assert_array_equal(model.body_ipos[1], 0.0)  # the input is unchanged
    np.testing.assert_allclose(offset, [0.03, 0.0, -0.02], atol=5e-4)
    total = true.body_mass.sum()
    assert abs(mass_change - (total - model.body_mass.sum())) < 0.002 * total
    np.testing.assert_allclose(adjusted.body_inertia, true.body_inertia, rtol=0.002)


def test_mass_centre_shift_is_limited_and_optional() -> None:
    """The default bound keeps the shift's direction and length; either adjustment
    can be left out without the other changing."""
    true = _torso(0.03, -0.02)
    ref = _supported_motion(true)
    args = (ref["qpos"], ref["qvel"], ref["qacc"], ref["qfrc_applied"])
    model = _torso()
    _, free, _ = adjust_mass_properties(model, *args, max_shift=0.05)
    _, bound, _ = adjust_mass_properties(model, *args)
    assert abs(np.linalg.norm(bound) - MAX_COM_SHIFT) < 1e-9
    np.testing.assert_allclose(
        bound, free * MAX_COM_SHIFT / np.linalg.norm(free), atol=2e-4
    )
    _, none, change = adjust_mass_properties(model, *args, adjust_com=False)
    assert not none.any() and abs(change) < 0.002 * true.body_mass.sum()
    kept, shift, _ = adjust_mass_properties(
        _torso(scale=0.92), *args, adjust_mass=False, max_shift=0.05
    )
    assert (
        abs(shift[0] - 0.03) < 0.01
    )  # the mass error leaks into the horizontal moments
    np.testing.assert_array_equal(kept.body_mass, _torso(scale=0.92).body_mass)


def test_root_rotation_and_foot_slip() -> None:
    """A world-z turn of the root is reported about z; a foot that drifts 4 cm
    during a stance phase of the input slides by 4 cm, a constant offset does not."""
    model = _torso()
    before = np.tile(model.qpos0, (30, 1))
    after = before.copy()
    angle = 0.2
    turn = np.array([np.cos(angle / 2), 0, 0, np.sin(angle / 2)])
    mujoco.mju_mulQuat(after[0, 3:7], turn, before[0, 3:7])
    after[:, 3:7] = after[0, 3:7]
    np.testing.assert_allclose(
        _root_rotation(model, before, after), [[0, 0, angle]] * 30, atol=1e-9
    )
    moved = before.copy()
    moved[:, 0] += 0.01
    moved[10:20, 1] += np.linspace(0, 0.04, 10)
    stance = np.zeros(30, bool)
    stance[5:25] = True
    shift, slip = foot_slip(model, before, moved, "limb", stance=stance)
    assert len(shift) == 20 and abs(shift.max() - np.hypot(0.01, 0.04)) < 1e-9
    np.testing.assert_allclose(slip, [0.04], atol=1e-9)


def _bump(frames: int, start: float, width: float) -> np.ndarray:
    """Height, velocity and acceleration of a 20 mm raised-cosine bump at 100 Hz."""
    t, w = np.arange(frames) * 0.01 - start, 2 * np.pi / width
    bump = [1 - np.cos(w * t), w * np.sin(w * t), w * w * np.cos(w * t)]
    return np.where((t > 0) & (t < width), 0.01 * np.array(bump), 0.0)


def _falling_motion_with_bump() -> tuple[mujoco.MjModel, ClipKinematics]:
    """1 s of a falling torso swinging a muscle-driven limb, with a 20 mm smooth
    bump added to the root height between 0.2 and 0.7 s."""
    model = mujoco.MjModel.from_xml_string(_FLOATING)
    data = mujoco.MjData(model)
    data.act[:] = 0.2
    freq, phase = np.array([1.0, 1.3]), np.array([0.0, 1.0])
    ref = _record(
        model, data, lambda t: 0.2 + 0.15 * np.sin(2 * np.pi * freq * t + phase), 1.0, 5
    )
    for k, bump in zip(("qpos", "qvel", "qacc"), _bump(101, 0.2, 0.5), strict=True):
        ref[k][:, 2] += bump
    return model, ClipKinematics(ref["qpos"], ref["qvel"], ref["qacc"], 0.01)


@pytest.mark.parametrize(
    ("fraction", "root_kp", "ratio"), [(0.2, 100.0, 0.5), (0.05, 25.0, 0.1)]
)
def test_residuals_fall_on_an_injected_height_error(
    fraction: float, root_kp: float, ratio: float
) -> None:
    """Without contacts the bump needs a residual force; the re-tracked root departs
    from it and the joints keep tracking. A falling body reveals no mass properties."""
    model, kin = _falling_motion_with_bump()
    config = ResidualReductionConfig(
        adjust_mass=True,
        residual_fraction=fraction,
        root_kp=root_kp,
        optimization=StaticOptimizationConfig(),
    )
    res = residual_reduction(model, kin, config=config)
    s = res.summary()
    assert s["force_before_N_max"] > 15.0
    assert 5.0 < s["root_mm_max"] < 20.0  # departs from the bump, never beyond it
    assert s["force_after_N_rms"] < ratio * s["force_before_N_rms"]
    assert s["joint_deg_max"] < 0.5
    assert not res.com_offset.any() and res.mass_change == 0.0


def test_feet_return_to_the_floor() -> None:
    """A standing MyoLeg whose reference lifts the root 20 mm, feet off the floor:
    the re-tracked feet stay on the estimated ground reactions."""
    env = make_env("myoLegWalk-v0")
    model = copy.deepcopy(env.unwrapped.model)
    env.close()
    stand = model.key_qpos[0].copy()
    stand[2] -= 0.005
    project_joint_couplings(JointCouplings.from_model(model), stand)
    qpos, qvel, qacc = np.tile(stand, (101, 1)), *np.zeros((2, 101, model.nv))
    for x, bump in zip((qpos, qvel, qacc), _bump(101, 0.2, 0.6), strict=True):
        x[:, 2] += bump
    config = ResidualReductionConfig(body="pelvis")
    res = residual_reduction(
        model, ClipKinematics(qpos, qvel, qacc, 0.01), config=config
    )
    s = res.summary()
    weight = model.body_mass.sum() * 9.81
    assert s["force_before_N_max"] > 0.8 * weight
    assert s["force_after_N_rms"] < 0.2 * s["force_before_N_rms"]
    assert res.kinematics.qpos[:, 2].max() - stand[2] < 0.015
    assert res.mass_change == 0.0  # estimated contacts: the mass is kept
    assert not res.com_offset.any()  # and the mass centre


def test_residual_fraction_scales_the_root_residual() -> None:
    """One step without contacts: the root residual shrinks by the fraction and the
    joint accelerations are unchanged."""
    model, kin = _falling_motion_with_bump()
    t = 40  # inside the bump
    steps = []
    for fraction in (1.0, 0.3):
        cmc = ComputedMuscleControl(
            model, ComputedMuscleControlConfig(residual_fraction=fraction)
        )
        data = mujoco.MjData(model)
        cmc.reset(data, kin.qpos[t], kin.qvel[t], kin.qacc[t])
        steps.append(
            cmc.step(data, kin.qpos[t], kin.qvel[t], kin.qacc[t], n_substeps=5)
        )
    full, reduced = (s.optimization.reserve[:6] for s in steps)
    assert np.linalg.norm(full[:3]) > 10.0
    np.testing.assert_allclose(steps[1].qacc_desired[6:], steps[0].qacc_desired[6:])
    np.testing.assert_allclose(
        reduced, 0.3 * full, rtol=0, atol=1e-3 * np.abs(full).max()
    )


def test_root_residual_is_a_world_frame_wrench() -> None:
    """A moment about the y-up torso's body y axis is a moment about world z."""
    model = _torso()
    qfrc = np.zeros((1, model.nv))
    qfrc[0, :6] = [1.0, 2.0, 3.0, 0.0, 1.0, 0.0]
    wrench = root_residual(model, model.qpos0[None], qfrc)[0]
    np.testing.assert_allclose(wrench, [1, 2, 3, 0, 0, 1], atol=1e-6)


def test_rejects_a_fixed_base_model() -> None:
    model = mujoco.MjModel.from_xml_string(_FLOATING.replace("<freejoint/>", ""))
    zero = np.zeros((4, model.nv))
    with pytest.raises(ValueError, match="free joint"):
        adjust_mass_properties(model, np.zeros((4, model.nq)), zero, zero, zero)
