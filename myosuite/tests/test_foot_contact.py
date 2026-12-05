# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""clean_foot_contact: injected sliding and sinking are removed, the rest is kept."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics.foot_contact import (
    FootContactConfig,
    SoleModel,
    _detect,
    clean_foot_contact,
)
from myosuite.biomechanics.inverse_kinematics import solve_ik

pytestmark = pytest.mark.tier1

RATE = 100.0
SOLE = {"heel": (-0.05, 0.0), "toe_in": (0.15, 0.04), "toe_out": (0.15, -0.04)}


def _leg(side: str, y: float) -> str:
    sign = 1 if side == "l" else -1
    sites = "".join(
        f'<site name="{n}_{side}" pos="{x} {sign * dy} -.06"/>'
        for n, (x, dy) in SOLE.items()
    )
    return f"""<body name="thigh_{side}" pos="0 {y} 0">
  <joint name="hip_flex_{side}" axis="0 1 0" range="-1.5 1.5"/>
  <joint name="hip_add_{side}" axis="1 0 0" range="-1 1"/>
  <joint name="hip_rot_{side}" axis="0 0 1" range="-1 1"/>
  <geom type="capsule" fromto="0 0 0 0 0 -.4" size=".04"/>
  <body name="shank_{side}" pos="0 0 -.4">
    <joint name="knee_{side}" axis="0 1 0" range="0 2.5"/>
    <joint name="knee_slide_{side}" type="slide" axis="1 0 0" range="-.1 .1"/>
    <geom type="capsule" fromto="0 0 0 0 0 -.4" size=".035"/>
    <body name="foot_{side}" pos="0 0 -.4">
      <joint name="ankle_{side}" axis="0 1 0" range="-1 1"/>
      <joint name="subtalar_{side}" axis="1 0 0" range="-1 1"/>
      <geom type="box" size=".1 .04 .02" pos=".05 0 -.04"/>{sites}
    </body>
  </body>
</body>"""


# Two legs on a free pelvis, an arm that no foot moves, and a nonlinear knee coupling.
BIPED = f"""<mujoco><compiler angle="radian"/><worldbody>
<geom type="plane" size="3 3 .1"/>
<body name="pelvis" pos="0 0 .8"><freejoint name="root"/><geom type="sphere" size=".1"/>
  <body name="arm" pos="0 0 .3"><joint name="shoulder" axis="0 1 0"/>
    <geom type="capsule" fromto="0 0 0 0 0 -.3" size=".03"/></body>
  {_leg("l", 0.1)}{_leg("r", -0.1)}
</body></worldbody><equality>
  <joint joint1="knee_slide_l" joint2="knee_l" polycoef="0 .01 .005 0 0"/>
  <joint joint1="knee_slide_r" joint2="knee_r" polycoef="0 .01 .005 0 0"/>
</equality></mujoco>"""

FEET = [[f"{n}_{side}" for n in SOLE] for side in "lr"]


def _smoothstep(s: np.ndarray) -> np.ndarray:
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def _sole(
    toe_x: np.ndarray, y: float, lift: np.ndarray, pitch: np.ndarray
) -> np.ndarray:
    """Sole sites ``(T, 3, 3)`` of a foot rotated by *pitch* (heel up) about its toe line."""
    pivot = np.array([0.15, 0.0, -0.06])
    sign = 1 if y > 0 else -1
    local = np.array([[x, sign * dy, -0.06] for x, dy in SOLE.values()]) - pivot
    c, s = np.cos(pitch)[:, None], np.sin(pitch)[:, None]
    x = local[None, :, 0] * c + local[None, :, 2] * s
    z = -local[None, :, 0] * s + local[None, :, 2] * c
    base = np.stack([toe_x, np.full_like(toe_x, y), lift], axis=1)[:, None]
    return base + np.stack([x, np.broadcast_to(local[:, 1], x.shape), z], axis=2)


@pytest.fixture(scope="module")
def walk() -> dict:
    """A planted left foot and a right step with a 2 cm heel-off, then corrupted."""
    model = mujoco.MjModel.from_xml_string(BIPED)
    t = np.arange(int(1.2 * RATE)) / RATE
    swing = (t - 0.5) / 0.35
    lift = 0.06 * np.sin(np.pi * np.clip(swing, 0, 1)) ** 2
    pitch = 0.1 * (_smoothstep((t - 0.35) / 0.15) - _smoothstep(swing))
    left = _sole(np.full_like(t, 0.25), 0.1, 0 * t, 0 * t)
    right = _sole(0.45 * _smoothstep(swing), -0.1, lift, pitch)
    true = np.zeros((len(t), model.nq))
    pose = model.qpos0.copy()
    pose[[model.joint(f"knee_{side}").qposadr[0] for side in "lr"]] = 0.4
    legs = [model.joint(j).name for j in range(2, model.njnt)]  # not root, shoulder
    for k, x in enumerate(0.25 * t):
        pose[:7] = [x, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0]
        targets = dict(zip(FEET[0] + FEET[1], np.vstack([left[k], right[k]])))
        pose = solve_ik(model, targets, joints=legs, qpos=pose, tol=1e-7)
        true[k] = pose
    true[:, model.joint("shoulder").qposadr[0]] = 0.5 * np.sin(2 * np.pi * t)
    clip = true.copy()
    clip[:, 0] += 0.05 * t / t[-1]  # both stance feet slide 5 cm
    clip[:, 2] -= 0.015 * _smoothstep((t - 0.75) / 0.1)  # and sink 1.5 cm
    clip[:, model.joint("knee_slide_r").qposadr[0]] = 0.0  # off its coupling
    # The right foot lands on its heel and slaps down onto toes left hovering 1.5 cm.
    hover = 0.2 + 0.25 * (1 - _smoothstep((t - 0.85) / 0.1))
    clip[:, model.joint("ankle_r").qposadr[0]] -= _smoothstep((t - 0.7) / 0.1) * hover
    result = clean_foot_contact(model, clip, 1 / RATE, FEET)
    return dict(model=model, t=t, true=true, clip=clip, result=result)


def _settled(result, frames: int = 6) -> np.ndarray:
    """Stance samples ``(T, S)`` at least *frames* from a touchdown or lift-off on their foot."""
    near = np.zeros_like(result.stance)
    for foot in FEET:
        sites = [result.sites.index(name) for name in foot]
        events = np.diff(result.stance[:, sites].astype(int), axis=0).any(axis=1)
        for t in np.flatnonzero(events):
            near[max(t - frames + 1, 0) : t + frames + 1, sites] = True
    return result.stance & ~near


def test_pins_hold_exactly_without_blending(walk: dict) -> None:
    config = FootContactConfig(blend_time=0.0)
    result = clean_foot_contact(walk["model"], walk["clip"], 1 / RATE, FEET, config)
    before, after = result.stance_errors(cleaned=False), result.stance_errors()
    assert before["slip_max"] > 0.03 and before["penetration"] > 0.02
    assert before["float"] > 0.01  # the hovering toes
    assert max(after.values()) < 1e-9 and result.target_error.max() < 1e-9
    # A site that lifts off moves on from where it was: no jump.
    correction = result.site_xpos - result.clip_site_xpos
    step = np.linalg.norm(np.diff(correction, axis=0), axis=2)
    assert step[result.stance[:-1] & ~result.stance[1:]].max() < 2e-3


def test_sliding_and_sinking_are_removed(walk: dict) -> None:
    result = walk["result"]
    after = result.stance_errors()
    assert after["slip_max"] < 3e-3 and after["slip_mean"] < 1.5e-3
    assert after["penetration"] < 2e-3
    # The blend relaxes the pins where the leg correction changes quickly.
    settled = _settled(result)
    assert np.abs(result.site_xpos[..., 2][settled]).max() < 1.5e-3
    frames = settled.any(axis=1) & ~(result.stance & ~settled).any(axis=1)
    assert result.target_error[frames].max() < 1.5e-3
    assert abs(result.root_offset) < 1e-6


def test_rest_of_body_is_kept_and_corrections_are_smooth(walk: dict) -> None:
    model, result, clip = walk["model"], walk["result"], walk["clip"]
    # The root keeps all but its height offset, and the arm is untouched.
    kept = [0, 1, 3, 4, 5, 6, model.joint("shoulder").qposadr[0]]
    assert np.array_equal(result.qpos[:, kept], clip[:, kept])
    root_height = clip[:, 2] + result.root_offset
    np.testing.assert_allclose(result.qpos[:, 2], root_height, atol=1e-12)
    # The corruption is in the sagittal plane: out-of-plane leg joints stay put.
    for joint in ("hip_add", "hip_rot", "subtalar"):
        for side in "lr":
            assert result.joint_change.get(f"{joint}_{side}", 0.0) < 1e-3
    # No jump: the drop of the hovering toes (2.8 cm a frame unblended) is spread out.
    correction = result.site_xpos - result.clip_site_xpos
    assert np.abs(np.diff(correction, axis=0)).max() < 6e-3


def test_heel_off_is_released(walk: dict) -> None:
    result, t = walk["result"], walk["t"]
    heel, toe = result.sites.index("heel_r"), result.sites.index("toe_in_r")
    push = (t > 0.42) & (t < 0.5)
    assert not result.stance[push, heel].any() and result.stance[push, toe].all()
    assert result.site_xpos[t == 0.49, heel, 2] > 0.008  # the heel rises with the clip


def test_couplings_are_restored(walk: dict) -> None:
    model, result = walk["model"], walk["result"]
    assert result.coupling_change["knee_slide_r"] > 1e-3
    for side in "lr":
        knee = result.qpos[:, model.joint(f"knee_{side}").qposadr[0]]
        slide = result.qpos[:, model.joint(f"knee_slide_{side}").qposadr[0]]
        np.testing.assert_allclose(slide, 0.01 * knee + 0.005 * knee**2, atol=1e-12)


def test_floating_and_tilted_feet_are_put_on_the_floor(walk: dict) -> None:
    model = walk["model"]
    floating = walk["clip"].copy()
    floating[:, 2] += 0.02
    result = clean_foot_contact(model, floating, 1 / RATE, FEET)
    assert abs(result.root_offset + 0.02) < 1e-3
    assert np.abs(result.site_xpos[..., 2][_settled(result)]).max() < 2e-3
    # Toes held 2 cm up: the root comes down to the stance sites, the feet lie flat.
    tilted = walk["true"].copy()
    tilted[:, [model.joint(f"ankle_{side}").qposadr[0] for side in "lr"]] -= 0.1
    result = clean_foot_contact(model, tilted, 1 / RATE, FEET)
    assert result.root_offset < -0.01
    assert result.stance_errors(cleaned=False)["penetration"] > 0.01  # the heels
    z = result.site_xpos[..., 2][result.stance]
    assert np.percentile(np.abs(z), 95) < 2e-3


def test_rising_and_bouncing_sites_stay_in_the_air() -> None:
    dt, t = 0.01, np.arange(60)
    rising = np.where(t < 20, 0.0, 0.001 * (t - 19))  # toes leave at 0.1 m/s
    bounce = np.where((t >= 20) & (t < 22), 0.015, 0.0)  # the whole foot hops
    height = np.stack([rising, bounce, bounce], axis=1)
    velocity = np.zeros((len(t), 3, 3))
    velocity[..., 2] = np.gradient(height, dt, axis=0)
    feet, config = np.array([0, 1, 1]), FootContactConfig()
    stance = _detect(height, velocity, feet, config, 3)
    assert stance[:19].all() and not stance[31:, 0].any()  # no touchdown while rising
    stance = _detect(height, velocity, feet, config, 10)
    assert not stance[19:29, 1:].any() and stance[29:, 1:].all()  # swings 10 frames


def test_invalid_inputs() -> None:
    model = mujoco.MjModel.from_xml_string(BIPED)
    clip = np.tile(model.qpos0, (3, 1))
    with pytest.raises(KeyError):
        clean_foot_contact(model, clip, 0.01, [["nope"]])
    with pytest.raises(ValueError):
        clean_foot_contact(model, clip[:1], 0.01, FEET)
    with pytest.raises(ValueError):
        FootContactConfig(speed_on=0.5, speed_off=0.4)


def test_given_contact_replaces_the_detection(walk: dict) -> None:
    model, clip = walk["model"], walk["clip"]
    contact = np.zeros((len(clip), 2), bool)
    contact[:, 0] = True  # the left foot only
    result = clean_foot_contact(model, clip, 1 / RATE, FEET, contact=contact)
    left = [result.sites.index(n) for n in FEET[0]]
    assert not result.stance[:, 3:].any() and result.stance[:, left].all()
    assert result.stance_errors()["slip_max"] < 3e-3
    with pytest.raises(ValueError, match="contact must have shape"):
        clean_foot_contact(model, clip, 1 / RATE, FEET, contact=contact[:, :1])


def test_clearance_lifts_the_pins(walk: dict) -> None:
    clearance = np.full(6, 0.01)
    result = clean_foot_contact(
        walk["model"], walk["clip"], 1 / RATE, FEET, clearance=clearance
    )
    assert np.abs(result.site_xpos[..., 2][_settled(result)] - 0.01).max() < 1.5e-3
    assert result.stance_errors()["penetration"] < 2e-3
    with pytest.raises(ValueError, match="clearance must be"):
        clean_foot_contact(walk["model"], walk["clip"], 1 / RATE, FEET, clearance=[0])


_CAPSULES = """<mujoco><worldbody>
<body name="foot_l" pos="0 .1 .1"><freejoint/>
  <geom type="capsule" fromto="-.05 0 0 .15 0 0" size=".02"/>
  <geom type="box" size=".1 .03 .02" pos=".05 0 -.01" contype="0" conaffinity="0"/>
</body>
<body name="foot_r" pos="0 -.1 .1"><freejoint/>
  <geom type="box" size=".1 .03 .02"/>
</body></worldbody></mujoco>"""


def test_sole_sites_come_from_the_collision_geoms() -> None:
    spec = mujoco.MjSpec.from_string(_CAPSULES)
    soles = SoleModel.from_spec(spec, [["foot_l"], ["foot_r"]])
    assert spec.compile().nsite == 0  # the spec is not modified
    model = soles.model
    assert model.nq == spec.compile().nq
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    # A capsule gives its end centres, at the radius; a box its four lowest corners.
    left, right = (
        [data.site_xpos[model.site(n).id] for n in foot] for foot in soles.feet
    )
    np.testing.assert_allclose(sorted(p[0] for p in left), [-0.05, 0.15], atol=1e-12)
    assert len(right) == 4 and np.allclose([p[2] for p in right], 0.08)
    np.testing.assert_allclose(soles.clearance, [0.02] * 2 + [0.0] * 4)
    with pytest.raises(ValueError, match="no sole geoms"):
        SoleModel.from_spec(spec, [["foot_l"], ["world"]])
