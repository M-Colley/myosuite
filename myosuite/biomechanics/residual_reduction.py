# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""Residual reduction (OpenSim's RRA): make a motion consistent with its ground reactions.

Retargeted or noisy kinematics need residuals on the free root, external loads that
neither contacts nor muscles supply. :func:`residual_reduction` follows OpenSim's RRA:

1. :func:`adjust_mass_properties` shifts one body's mass centre and scales every mass
   so that the mean residual moments about the horizontal axes and the mean vertical
   residual force vanish, the contact forces (static-optimization estimates or
   measured loads) held fixed as OpenSim holds measured ground reactions.
2. Computed muscle control re-tracks the motion on the adjusted model; each step
   changes the root's desired acceleration so that its residuals shrink to
   ``residual_fraction`` while the joints keep tracking. The simulated motion,
   departing from the reference where that is inconsistent, is the adjusted motion.

::

    res = residual_reduction(model, clip_kinematics(model, qpos, dt, lowpass_hz=6.0))
    res.model, res.kinematics  # adjusted model and motion for SO / CMC
    res.summary()  # residuals before and after, kinematic changes

Without measured ground reactions neither the total mass nor a mass centre is
identifiable: estimated contacts carry any weight and any moment, so step 1 would
absorb retargeting errors (an arm sweep, a foot above the floor) into the model. The
mass and the mass centre are then kept unless ``adjust_mass=True`` /
``adjust_com=True``, and a mass-centre shift is limited to ``max_com_shift``.

RRA can turn the root and, with it, the stance feet. ``res.summary()`` reports the
root rotation per world axis and, for ``config.feet``, how far the stance feet move
and slide relative to the input motion.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import mujoco
import numpy as np

from myosuite.biomechanics.computed_muscle_control import (
    ComputedMuscleControlConfig,
    ComputedMuscleControlResult,
    computed_muscle_control,
)
from myosuite.biomechanics.inverse_dynamics import ClipKinematics, required_qfrc
from myosuite.biomechanics.static_optimization import (
    StaticOptimizationConfig,
    static_optimization,
)


# Default bound of the mass-centre shift [m]: about 5 % of a 0.6 m trunk, the order of
# the disagreement between anthropometric tables for a trunk's mass centre. Larger
# shifts mostly absorb kinematic errors, not anthropometry.
MAX_COM_SHIFT = 0.03


@dataclass(frozen=True)
class ResidualReductionConfig:
    """Settings of both steps.

    Attributes:
        body: Body whose mass centre is shifted.
        adjust_mass: Scale every body's mass and inertia to remove the mean vertical
            residual force; ``None`` does so only for measured ground reactions
            (``optimization.contact_forces=False``), since estimated contacts carry
            any weight.
        adjust_com: Shift ``body``'s mass centre to remove the mean horizontal
            residual moments; ``None`` does so only for measured ground reactions,
            since estimated contacts carry any moment.
        max_com_shift: Bound of the mass-centre shift's length [m].
        feet: Bodies whose stance sliding and shift :meth:`ResidualReductionResult.summary`
            reports; empty reports none.
        residual_fraction: Fraction of the root residuals kept while re-tracking.
        root_kp: Position gain of the root dofs [1/s^2]; lower gains let the root
            depart further from an inconsistent reference.
        kp: Position gain of the other dofs [1/s^2].
        optimization: Static optimization of both steps and of the report.
    """

    body: str = "torso"
    adjust_mass: bool | None = None
    adjust_com: bool | None = None
    max_com_shift: float = MAX_COM_SHIFT
    feet: tuple[str, ...] = ()
    residual_fraction: float = 0.2
    root_kp: float = 100.0
    kp: float = 400.0
    optimization: StaticOptimizationConfig = field(
        default_factory=lambda: StaticOptimizationConfig(contact_forces=True)
    )


@dataclass(frozen=True)
class ResidualReductionResult:
    """Adjusted model and motion, with the residuals before and after.

    Attributes:
        model: Model with the shifted mass centre and scaled masses.
        kinematics: Adjusted motion, the re-tracking simulation's states.
        com_offset: ``(3,)`` mass-centre shift of ``config.body`` in its frame [m].
        mass_change: Change of the total mass [kg].
        residual_before: ``(T, 6)`` root residual of the input motion: world-frame
            force [N] and moment about the root origin [N m] (:func:`root_residual`).
        residual_after: ``(T, 6)`` root residual of the adjusted motion and model.
        kinematics_change: ``(T, nv)`` adjusted minus input positions
            (``mj_differentiatePos``; free-joint rotation in the root frame).
        root_rotation: ``(T, 3)`` rotation of the root from the input to the adjusted
            motion, a rotation vector about the world axes [rad].
        feet: Per foot of ``config.feet``, ``(shift, slip)`` [m]: the horizontal
            distance of the foot from its input position over the stance frames, and
            its largest change within one stance phase (:func:`foot_slip`).
        tracking: The re-tracking computed muscle control (``T - 1`` steps).
    """

    model: mujoco.MjModel
    kinematics: ClipKinematics
    com_offset: np.ndarray
    mass_change: float
    residual_before: np.ndarray
    residual_after: np.ndarray
    kinematics_change: np.ndarray
    root_rotation: np.ndarray
    feet: dict[str, tuple[np.ndarray, np.ndarray]]
    tracking: ComputedMuscleControlResult

    def summary(self) -> dict[str, float]:
        """RMS and maximum of the residual norms and of the kinematic changes."""
        out = {"mass_change_kg": self.mass_change}

        def stats(name: str, x: np.ndarray) -> None:
            out[f"{name}_rms"] = float(np.sqrt((x**2).mean()))
            out[f"{name}_max"] = float(np.abs(x).max())

        residuals = {"before": self.residual_before, "after": self.residual_after}
        for when, r in residuals.items():
            stats(f"force_{when}_N", np.linalg.norm(r[:, :3], axis=1))
            stats(f"moment_{when}_Nm", np.linalg.norm(r[:, 3:], axis=1))
        root, change = _root(self.model)[0], self.kinematics_change
        stats("root_mm", 1e3 * np.linalg.norm(change[:, root][:, :3], axis=1))
        stats("root_deg", np.degrees(np.linalg.norm(change[:, root][:, 3:], axis=1)))
        joints = self.model.jnt_type[self.model.dof_jntid] != mujoco.mjtJoint.mjJNT_FREE
        stats("joint_deg", np.degrees(change[:, joints]))
        for axis, column in zip("xyz", self.root_rotation.T, strict=True):
            stats(f"root_rot_{axis}_deg", np.degrees(column))
        out["com_shift_mm"] = 1e3 * float(np.linalg.norm(self.com_offset))
        for name, (shift, slip) in self.feet.items():
            out[f"{name}_shift_mm_rms"] = 1e3 * float(np.sqrt((shift**2).mean()))
            out[f"{name}_shift_mm_max"] = 1e3 * float(shift.max(initial=0.0))
            out[f"{name}_slip_mm_max"] = 1e3 * float(slip.max(initial=0.0))
        return out


def _root(model: mujoco.MjModel) -> tuple[slice, int]:
    """Dofs and body of the first free joint."""
    free = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    if not len(free):
        raise ValueError("Residual reduction needs a free joint")
    adr = model.jnt_dofadr[free[0]]
    return slice(adr, adr + 6), int(model.jnt_bodyid[free[0]])


def _world(data: mujoco.MjData, body: int, r: np.ndarray) -> np.ndarray:
    """Free-joint generalized force (moment in the body frame) as a world wrench."""
    return np.r_[r[:3], data.xmat[body].reshape(3, 3) @ r[3:]]


def root_residual(
    model: mujoco.MjModel, qpos: np.ndarray, qfrc: np.ndarray
) -> np.ndarray:
    """The first free joint's rows of *qfrc* as a world-frame wrench.

    Args:
        model: Compiled model with a free joint.
        qpos: ``(T, nq)`` positions.
        qfrc: ``(T, nv)`` generalized forces, e.g. static-optimization reserves.

    Returns:
        ``(T, 6)`` force [N] and moment about the root body's origin [N m], world frame.

    Raises:
        ValueError: If the model has no free joint.
    """
    root, body = _root(model)
    data, out = mujoco.MjData(model), np.empty((len(qpos), 6))
    for t in range(len(qpos)):
        data.qpos[:] = qpos[t]
        mujoco.mj_kinematics(model, data)
        out[t] = _world(data, body, qfrc[t, root])
    return out


def _set_mass_properties(
    model: mujoco.MjModel, base: mujoco.MjModel, body: int, x: np.ndarray
) -> None:
    """Shift *body*'s mass centre by ``x[:3]`` and scale all masses by ``1 + x[3]``."""
    model.body_ipos[body] = base.body_ipos[body] + x[:3]
    model.body_mass[:] = base.body_mass * (1.0 + x[3])
    model.body_inertia[:] = base.body_inertia * (1.0 + x[3])
    # Derived fields: inertial-frame flags (a shifted centre), subtree masses, invweights.
    mujoco.mj_setConst(model, mujoco.MjData(model))


def adjust_mass_properties(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    qvel: np.ndarray,
    qacc: np.ndarray,
    known_qfrc: np.ndarray,
    *,
    body: str = "torso",
    adjust_mass: bool = True,
    adjust_com: bool = True,
    max_shift: float = MAX_COM_SHIFT,
    iterations: int = 3,
) -> tuple[mujoco.MjModel, np.ndarray, float]:
    """OpenSim's RRA step 1: mass-centre shift and mass scale for zero mean residuals.

    A frame's root residual is its rows of ``M qacc + qfrc_bias - qfrc_passive -
    known_qfrc``. Gauss-Newton steps (finite-difference Jacobian) zero the mean
    world-frame residual moments about the horizontal axes (with *adjust_com*) and,
    with *adjust_mass*, the mean vertical residual force. Directions in which the mean
    changes by less than a tenth of its static, gravity-borne sensitivity (all that
    OpenSim's step uses) are left out: a mass centre's height, and everything for
    a body without support. The body keeps its inertia about its mass centre; all
    masses and inertias scale together, as OpenSim distributes a mass change.

    Args:
        model: Compiled model with a free joint; it is not modified.
        qpos: ``(T, nq)`` positions.
        qvel: ``(T, nv)`` velocities.
        qacc: ``(T, nv)`` accelerations.
        known_qfrc: ``(T, nv)`` contact and external generalized forces, held fixed.
        body: Body whose mass centre is shifted.
        adjust_mass: Scale the masses.
        adjust_com: Shift the mass centre; its length is limited to *max_shift*.
        max_shift: Bound of the mass-centre shift [m].
        iterations: Gauss-Newton steps.

    Returns:
        The adjusted model, the mass-centre shift in *body*'s frame [m] and the
        total mass change [kg].

    Raises:
        ValueError: If the model has no free joint.
    """
    (root, root_body), b = _root(model), model.body(body).id
    adjusted = copy.deepcopy(model)
    active = np.array([adjust_com] * 3 + [adjust_mass])
    if not active.any():
        return adjusted, np.zeros(3), 0.0
    data = mujoco.MjData(adjusted)
    up = -model.opt.gravity / np.linalg.norm(model.opt.gravity)
    horizontal = np.linalg.svd(up[None])[2][1:]  # two unit vectors normal to up

    def mean_residual(x: np.ndarray) -> np.ndarray:
        _set_mass_properties(adjusted, model, b, x)
        total = np.zeros(6)
        for t in range(len(qpos)):
            data.qpos[:], data.qvel[:] = qpos[t], qvel[t]
            mujoco.mj_fwdPosition(adjusted, data)
            mujoco.mj_fwdVelocity(adjusted, data)
            r = required_qfrc(adjusted, data, qacc[t]) - known_qfrc[t]
            total += _world(data, root_body, r[root])
        mean = total / len(qpos)
        rows = [horizontal @ mean[3:]] if adjust_com else []
        rows += [[up @ mean[:3]]] if adjust_mass else []
        return np.concatenate(rows)

    # Static (gravity) sensitivities: of a moment to the shift, of the force to the scale.
    weight = np.linalg.norm(model.opt.gravity)
    scale = weight * np.r_[np.full(3, model.body_mass[b]), model.body_mass.sum()]
    x, free = np.zeros(4), np.flatnonzero(active)
    n = len(free)
    for _ in range(iterations):
        g = mean_residual(x)
        jac = np.empty((len(g), n))
        for i, k in enumerate(free):
            step = np.zeros(4)
            step[k] = 1e-3
            jac[:, i] = (mean_residual(x + step) - g) / (1e-3 * scale[k])
        # Leave out directions under a tenth of the static sensitivity: the vertical
        # shift, and anything without support (a falling body reveals no mass centre).
        u, s, vt = np.linalg.svd(jac, full_matrices=False)
        keep = s > 0.1
        x[free] -= vt[keep].T @ (u[:, keep].T @ g / s[keep]) / scale[free]
        length = np.linalg.norm(x[:3])
        if length > max_shift:
            x[:3] *= max_shift / length
    _set_mass_properties(adjusted, model, b, x)
    return adjusted, x[:3].copy(), float(x[3] * model.body_mass.sum())


def _root_rotation(
    model: mujoco.MjModel, before: np.ndarray, after: np.ndarray
) -> np.ndarray:
    """``(T, 3)`` world-frame rotation vectors taking the root from *before* to *after*."""
    adr = model.jnt_qposadr[
        np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)[0]
    ]
    out, inverse, delta = np.empty((len(before), 3)), np.empty(4), np.empty(4)
    for t in range(len(before)):
        mujoco.mju_negQuat(inverse, before[t, adr + 3 : adr + 7])
        mujoco.mju_mulQuat(delta, after[t, adr + 3 : adr + 7], inverse)
        mujoco.mju_quat2Vel(out[t], delta, 1.0)
    return out


def foot_slip(
    model: mujoco.MjModel,
    before: np.ndarray,
    after: np.ndarray,
    body: str,
    *,
    stance: np.ndarray | None = None,
    height_tol: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """How far a stance foot moves and slides between two motions.

    A foot is on the floor where its height in *before* is within *height_tol* of
    its lowest height over the clip (or where *stance* says so). With ``d(t)`` the
    horizontal offset of *body*'s origin between the motions:

    * *shift* is ``|d(t)|`` over the stance frames, how far the foot is from where
      the input has it;
    * *slip* is, per stance phase, ``max |d(t) - d(t0)|`` from the phase's first frame,
      the movement a planted foot gains (a rolling foot's own motion is in both).

    Args:
        model: Compiled model.
        before: ``(T, nq)`` input positions.
        after: ``(T, nq)`` adjusted positions.
        body: Foot body name.
        stance: Optional ``(T,)`` boolean stance mask.
        height_tol: Stance height band above the lowest height [m].

    Returns:
        ``shift`` ``(n_stance_frames,)`` and ``slip`` ``(n_phases,)`` [m].
    """
    b, data = model.body(body).id, mujoco.MjData(model)
    up = -model.opt.gravity / np.linalg.norm(model.opt.gravity)
    pos = []
    for qpos in (before, after):
        out = np.empty((len(qpos), 3))
        for t in range(len(qpos)):
            data.qpos[:] = qpos[t]
            mujoco.mj_kinematics(model, data)
            out[t] = data.xpos[b]
        pos.append(out)
    height = pos[0] @ up
    stance = height <= height.min() + height_tol if stance is None else stance
    offset = pos[1] - pos[0]
    offset -= np.outer(offset @ up, up)
    shift = np.linalg.norm(offset[stance], axis=1)
    edges = np.diff(np.r_[0, stance.astype(int), 0])
    slip = [
        np.linalg.norm(offset[a:z] - offset[a], axis=1).max()
        for a, z in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
    ]
    return shift, np.array(slip)


def residual_reduction(
    model: mujoco.MjModel,
    kinematics: ClipKinematics,
    *,
    external_qfrc: np.ndarray | None = None,
    config: ResidualReductionConfig | None = None,
) -> ResidualReductionResult:
    """Adjust a model and a motion so that the motion needs smaller root residuals.

    Args:
        model: Compiled floating-base model; it is not modified. The clip's ``dt``
            must be a whole number of its physics steps.
        kinematics: Motion to adjust, e.g. from
            :func:`~myosuite.biomechanics.inverse_dynamics.clip_kinematics`; trim the
            filter's edge frames first.
        external_qfrc: Optional ``(T, nv)`` measured external generalized forces
            (force plates mapped with ``mujoco.mj_applyFT``); then usually
            ``optimization.contact_forces=False``.
        config: Settings (defaults if ``None``).

    Returns:
        The adjusted model and motion with residuals before and after.
    """
    cfg = config or ResidualReductionConfig()
    q, v, a = kinematics.qpos, kinematics.qvel, kinematics.qacc
    loads = np.zeros((len(q), model.nv)) if external_qfrc is None else external_qfrc
    before = static_optimization(
        model, q, v, a, external_qfrc=loads, config=cfg.optimization
    )
    measured = not cfg.optimization.contact_forces
    mass = measured if cfg.adjust_mass is None else cfg.adjust_mass
    com = measured if cfg.adjust_com is None else cfg.adjust_com
    known = loads + before.contact_qfrc
    adjusted, offset, mass_change = adjust_mass_properties(
        model,
        q,
        v,
        a,
        known,
        body=cfg.body,
        adjust_mass=mass,
        adjust_com=com,
        max_shift=cfg.max_com_shift,
    )
    kp = np.full(model.nv, cfg.kp)
    kp[_root(model)[0]] = cfg.root_kp
    track = ComputedMuscleControlConfig(
        kp=kp, residual_fraction=cfg.residual_fraction, optimization=cfg.optimization
    )
    tracking = computed_muscle_control(
        adjusted, q, v, a, kinematics.dt, external_qfrc=loads, config=track
    )
    qpos = np.vstack([q[:1], tracking.qpos])
    qvel = np.vstack([v[:1], tracking.qvel])
    step = np.diff(qvel, axis=0) / kinematics.dt  # mean acceleration of each step
    qacc = np.vstack([step[:1], 0.5 * (step[1:] + step[:-1]), step[-1:]])
    after = static_optimization(
        adjusted, qpos, qvel, qacc, external_qfrc=loads, config=cfg.optimization
    )
    change = np.empty_like(qvel)
    for t in range(len(q)):
        mujoco.mj_differentiatePos(model, change[t], 1.0, q[t], qpos[t])
    return ResidualReductionResult(
        model=adjusted,
        kinematics=ClipKinematics(qpos=qpos, qvel=qvel, qacc=qacc, dt=kinematics.dt),
        com_offset=offset,
        mass_change=mass_change,
        residual_before=root_residual(model, q, before.reserve),
        residual_after=root_residual(adjusted, qpos, after.reserve),
        kinematics_change=change,
        root_rotation=_root_rotation(model, q, qpos),
        feet={name: foot_slip(adjusted, q, qpos, name) for name in cfg.feet},
        tracking=tracking,
    )
