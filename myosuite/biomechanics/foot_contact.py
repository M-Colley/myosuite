# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""Foot-contact cleanup of retargeted motion clips.

Retargeted clips let stance feet slide, sink into the floor or float above it.
:func:`clean_foot_contact` detects stance on sole sites from the clip itself,
pins them with :func:`~myosuite.physics.inverse_kinematics.solve_ik` and blends
the leg corrections in joint space (footskate cleanup, Kovar et al., SCA 2002;
displacement maps, Witkin and Popović, SIGGRAPH 1995).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import numpy as np
from numpy.typing import ArrayLike
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import convolve1d

from myosuite.biomechanics.inverse_kinematics import solve_ik
from myosuite.physics.joint_coupling import JointCouplings, project_joint_couplings

_FREE = int(mujoco.mjtJoint.mjJNT_FREE)
_BALL = int(mujoco.mjtJoint.mjJNT_BALL)


@dataclass(frozen=True)
class FootContactConfig:
    """Stance detection and cleanup settings.

    A sole site touches down when it is lower than *height_on* above the floor,
    slower than *speed_on* and not rising (climbing slower than a quarter of
    *speed_on*). It lifts off when it moves faster than *speed_off* or rises
    *lift_height* above its lowest height in that stance, so a foot held
    tilted or floating in the clip is still caught, and toes that rise slowly
    at toe-off are let go.

    Attributes:
        floor_height: World height of the floor [m].
        height_on: Height below which a slow site touches down [m].
        speed_on: Speed below which a low site touches down [m/s].
        speed_off: Speed above which a site lifts off [m/s].
        lift_height: Rise above its lowest stance height at which a site lifts
            off [m].
        min_stance_time: Shorter stance runs are ignored, and a foot that
            lifted off cannot touch down again sooner [s].
        blend_time: Half-width of the Hann window that blends the leg
            corrections across touchdowns and lift-offs [s].
        align_floor: First shift the root vertically by one offset, which
            leaves the dynamics unchanged: to the median height of the stance
            sites, so that the legs can reach the floor with the whole sole.
            Fixed-base models are not shifted.
        tol: Reach tolerance of the IK [m].
        max_iters: IK steps per frame.
    """

    floor_height: float = 0.0
    height_on: float = 0.03
    speed_on: float = 0.2
    speed_off: float = 0.4
    lift_height: float = 0.01
    min_stance_time: float = 0.1
    blend_time: float = 0.05
    align_floor: bool = True
    tol: float = 1e-4
    max_iters: int = 50

    def __post_init__(self) -> None:
        if not (self.height_on > 0 and self.lift_height > 0 and self.tol > 0):
            raise ValueError("height_on, lift_height and tol must be positive.")
        if not 0 < self.speed_on <= self.speed_off:
            raise ValueError("Need 0 < speed_on <= speed_off.")
        if min(self.min_stance_time, self.blend_time) < 0 or self.max_iters < 1:
            raise ValueError("Times must be nonnegative and max_iters positive.")


@dataclass(frozen=True)
class FootContactResult:
    """A cleaned clip and what changed.

    Attributes:
        qpos: Cleaned positions ``(T, nq)``.
        sites: Sole site names.
        stance: Stance of each sole site ``(T, S)``.
        site_xpos: Sole site positions after cleanup ``(T, S, 3)``.
        clip_site_xpos: Sole site positions in the clip ``(T, S, 3)``, with
            its couplings satisfied and the floor alignment.
        target_error: Largest distance of a stance site from its pin ``(T,)``
            [m]; mostly within ``blend_time`` of a touchdown or lift-off.
        dof_change: Change of every dof made by the cleanup ``(T, nv)``
            (``mj_differentiatePos``; rad or m).
        joint_change: Largest absolute dof change over the clip of each joint
            the cleanup moved [rad or m].
        coupling_change: Largest change of each coupled joint that the clip
            had off its coupling (joint equality), before the cleanup [rad or m].
        root_offset: Height added to the root [m].
        floor_height: Floor height used [m].
        clearance: Height of each site above the floor at the sole [m].
    """

    qpos: np.ndarray
    sites: tuple[str, ...]
    stance: np.ndarray
    site_xpos: np.ndarray
    clip_site_xpos: np.ndarray
    target_error: np.ndarray
    dof_change: np.ndarray
    joint_change: dict[str, float]
    coupling_change: dict[str, float]
    root_offset: float
    floor_height: float
    clearance: np.ndarray

    def stance_errors(self, cleaned: bool = True) -> dict[str, float]:
        """Sliding and floor errors of the sole sites during stance.

        Args:
            cleaned: Measure the cleaned clip, or the aligned input clip.

        Returns:
            ``slip_max`` and ``slip_mean``: largest horizontal drift from the
            touchdown position, over all stance runs and averaged per run [m];
            ``penetration``: deepest point below the floor [m]; ``float``:
            highest point above it [m]. Zeros without stance.
        """
        xpos = self.site_xpos if cleaned else self.clip_site_xpos
        slips, heights = [], []
        for s in range(len(self.sites)):
            for start, stop in _runs(self.stance[:, s]):
                xy = xpos[start:stop, s, :2]
                slips.append(np.linalg.norm(xy - xy[0], axis=1).max())
                heights.append(
                    xpos[start:stop, s, 2] - self.clearance[s] - self.floor_height
                )
        if not slips:
            return dict(slip_max=0.0, slip_mean=0.0, penetration=0.0, float=0.0)
        z = np.concatenate(heights)
        return dict(
            slip_max=float(np.max(slips)),
            slip_mean=float(np.mean(slips)),
            penetration=float(max(-z.min(), 0.0)),
            float=float(max(z.max(), 0.0)),
        )


def clean_foot_contact(
    model: mujoco.MjModel,
    qpos: ArrayLike,
    dt: float,
    feet: Sequence[Sequence[str]],
    config: FootContactConfig | None = None,
    contact: ArrayLike | None = None,
    clearance: ArrayLike | None = None,
) -> FootContactResult:
    """Keep stance feet planted: no sliding, sinking or floating.

    Each foot is a list of sites on its sole surface, such as heel and toes
    (MyoLeg's ``r_heel_btm``; add them to the spec of models without them).
    Stance is detected per site, so a heel can lift while the toes push off;
    a foot with all its sites in stance is flat. With *contact* (the mask of
    :func:`~myosuite.biomechanics.retarget.refit_clip`, which the clip's source
    provides) a site is in stance while its foot is in contact and the site
    itself is below ``height_on``; without it, hysteresis detection on the clip
    decides, for clips that come without a source.

    * Coupled joints are first put on their couplings (joint equalities), as
      ``solve_ik`` and inverse dynamics hold them (see ``coupling_change``).
    * A site that touches down is pinned at floor height: from swing at its
      clip position, on a planted foot where that foot holds it.
    * Frames with pins are re-solved with ``solve_ik``, seeded with the clip
      pose plus the previous frame's correction, so a site that lifts off
      moves on without a jump. Only the joints between the root and the
      pinned sites move; the root and the rest of the body keep the clip.
    * Each leg's correction is bridged across its swings (PCHIP), back to the
      clip's own touchdown at the next step, and blended over ``blend_time``.

    Args:
        model: Compiled model with the sole sites; it is not modified.
        qpos: Clip positions ``(T, nq)`` in model order.
        dt: Frame interval [s].
        feet: Sole site names of each foot.
        config: Thresholds and IK settings (defaults if ``None``).
        contact: Contact of each foot ``(T, len(feet))``, or ``None`` to detect it.
        clearance: Height of each site (in the order of *feet*) above the floor
            when its sole touches it [m]; the radius for a site at the centre of
            a sphere or capsule end, whose height does not change as the foot
            rolls. Zero by default.

    Returns:
        The cleaned positions, the stance of each site and the changes made.

    Raises:
        KeyError: If a site is not in the model.
        ValueError: For an invalid clip, frame interval, contact mask or site
            list, or feet that share a joint.
    """
    cfg = config or FootContactConfig()
    raw = np.array(qpos, dtype=float)
    if (
        raw.ndim != 2
        or raw.shape[1] != model.nq
        or len(raw) < 2
        or not np.isfinite(raw).all()
    ):
        raise ValueError(f"qpos must be finite with shape (T >= 2, {model.nq}).")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError(f"dt must be finite and positive, got {dt}.")
    given = None if contact is None else np.asarray(contact, dtype=bool)
    if given is not None and given.shape != (len(raw), len(feet)):
        raise ValueError(f"contact must have shape ({len(raw)}, {len(feet)}).")
    names = [name for foot in feet for name in foot]
    lift = np.zeros(len(names)) if clearance is None else np.asarray(clearance, float)
    if lift.shape != (len(names),) or not np.isfinite(lift).all():
        raise ValueError(f"clearance must be finite with shape ({len(names)},).")
    if not names or len(set(names)) != len(names) or any(not f for f in feet):
        raise ValueError("feet must hold nonempty lists of distinct site names.")
    site_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, n) for n in names]
    if min(site_ids) < 0:
        raise KeyError(f"No site named {names[site_ids.index(-1)]!r} in the model.")
    foot_of = np.repeat(np.arange(len(feet)), [len(f) for f in feet])
    chains, roots = zip(
        *(_chain(model, np.asarray(site_ids)[foot_of == f]) for f in range(len(feet)))
    )
    leg_joints = [j for chain in chains for j in chain]
    if not leg_joints or len(set(leg_joints)) != len(leg_joints):
        raise ValueError("Each foot must hang off the root on a chain of its own.")

    # solve_ik and inverse dynamics hold coupled joints on their couplings.
    couplings = JointCouplings.from_model(model)
    q = raw.copy()
    project_joint_couplings(couplings, q)
    coupling_change = _largest(model, _difference(model, raw, q), range(model.njnt))
    clip_xpos = _site_positions(model, q, site_ids)
    velocity = np.gradient(clip_xpos, dt, axis=0)
    shortest = int(np.ceil(cfg.min_stance_time / dt - 1e-9))
    root_z = [model.jnt_qposadr[j] + 2 for j in sorted(set().union(*roots))]

    def detect() -> np.ndarray:
        height = clip_xpos[..., 2] - lift - cfg.floor_height
        if given is None:
            return _detect(height, velocity, foot_of, cfg, shortest)
        low = given[:, foot_of] & (height < cfg.height_on)
        return _prune(low, foot_of, shortest)

    def lower_to(level: float) -> float:
        q[:, root_z] += cfg.floor_height - level
        clip_xpos[..., 2] += cfg.floor_height - level
        return cfg.floor_height - level

    offset = 0.0
    if cfg.align_floor and root_z:
        # The lowest sole site finds the ground; the stance sites set its height.
        offset = lower_to(float(np.median((clip_xpos[..., 2] - lift).min(axis=1))))
        stance = detect()
        if stance.any():
            offset += lower_to(float(np.median((clip_xpos[..., 2] - lift)[stance])))
    stance = detect()

    # Pin each site where it touches down and solve the stance legs frame by frame.
    dofs = [_dofs(model, chain) for chain in chains]
    solved, change = q.copy(), np.zeros((len(q), model.nv))
    pins = np.full(clip_xpos.shape, np.nan)

    def solve(t: int, sites: np.ndarray, seed: np.ndarray) -> np.ndarray:
        moving = sorted(set(foot_of[sites]))
        joints = [model.joint(j).name for f in moving for j in chains[f]]
        targets = {names[s]: pins[t, s] for s in np.flatnonzero(sites)}

        def ik(qpos: np.ndarray) -> np.ndarray:
            return solve_ik(model, targets, joints=joints, qpos=qpos, strict=False,
                            retry=False, tol=cfg.tol, max_iters=cfg.max_iters)  # fmt: skip

        pose = ik(seed)
        # A site that is not pinned must not sink: hold it on the floor where it is.
        xpos = _site_positions(model, pose[None], site_ids)[0]
        sunk = (
            np.isin(foot_of, moving) & ~sites & (xpos[:, 2] < lift + cfg.floor_height)
        )
        if sunk.any():
            for s in np.flatnonzero(sunk):
                targets[names[s]] = np.r_[xpos[s, :2], lift[s] + cfg.floor_height]
            pose = ik(pose)
        return pose

    for t in range(len(q)):
        before = stance[t - 1] if t else np.zeros_like(stance[t])
        landing, keep = stance[t] & ~before, stance[t] & before
        pins[t, keep] = pins[t - 1, keep]
        if not stance[t].any():
            continue
        # The previous frame's correction carries over, so that a site that
        # lifts off moves on from where it was.
        seed = q[t].copy()
        mujoco.mj_integratePos(model, seed, change[max(t - 1, 0)], 1.0)
        # A site landing on a planted foot is pinned where that foot holds it,
        # then where it lies once lowered onto the floor.
        touch = clip_xpos[t].copy()
        planted = landing & np.isin(foot_of, foot_of[keep])
        floor = cfg.floor_height + lift
        probe = seed
        for held in (keep, keep | planted) if planted.any() else ():
            probe = solve(t, held, probe)
            at = _site_positions(model, probe[None], site_ids)[0]
            for f in set(foot_of[planted]):
                # Shifted by the planted sites' remaining error, so the pins stay rigid.
                kept, new = keep & (foot_of == f), planted & (foot_of == f)
                touch[new] = at[new] + (pins[t, kept] - at[kept]).mean(axis=0)
            pins[t, planted] = np.c_[touch[planted, :2], floor[planted]]
        pins[t, landing] = np.c_[touch[landing, :2], floor[landing]]
        solved[t] = solve(t, stance[t], seed)
        delta = _difference(model, q[t : t + 1], solved[t : t + 1])[0]
        for f in set(foot_of[stance[t]]):
            change[t, dofs[f]] = delta[dofs[f]]

    # Bridge each leg's correction across its swings, then blend it.
    half = int(round(cfg.blend_time / dt))
    for f in range(len(feet)):
        on = stance[:, foot_of == f].any(axis=1)
        change[:, dofs[f]] = _blend(_bridge(change[:, dofs[f]], on), half)
    out = q.copy()
    for t in range(len(q)):
        mujoco.mj_integratePos(model, out[t], change[t], 1.0)
    project_joint_couplings(couplings, out)
    change = _difference(model, q, out)
    site_xpos = _site_positions(model, out, site_ids)
    error = np.where(stance, np.linalg.norm(site_xpos - pins, axis=2), 0.0)
    return FootContactResult(
        qpos=out,
        sites=tuple(names),
        stance=stance,
        site_xpos=site_xpos,
        clip_site_xpos=clip_xpos,
        target_error=error.max(axis=1),
        dof_change=change,
        joint_change=_largest(model, change, range(model.njnt)),
        coupling_change=coupling_change,
        root_offset=offset,
        floor_height=cfg.floor_height,
        clearance=lift,
    )


@dataclass(frozen=True)
class SoleModel:
    """A model with sole sites placed on the collision geoms of the feet.

    Attributes:
        model: The model with the sole sites added; its ``qpos`` layout is the
            original's.
        feet: Names of the sole sites of each foot, for
            :func:`clean_foot_contact`.
        clearance: Height of every site above the floor at the sole [m]
            (``clean_foot_contact``'s *clearance*): the radius where the site
            is the centre of a sphere or capsule end.
    """

    model: mujoco.MjModel
    feet: tuple[tuple[str, ...], ...]
    clearance: tuple[float, ...]

    @classmethod
    def from_spec(
        cls,
        spec: mujoco.MjSpec,
        feet: Sequence[Sequence[str]],
        count: int = 8,
        band: float = 0.02,
    ) -> SoleModel:
        """Add *count* sole sites per foot, taken from its collision geoms.

        The candidates are the lowest points of each collision geom of the
        foot's bodies at ``qpos0``, where the feet stand flat: the centres
        of spheres and capsule ends, whose height does not change as the foot
        rolls. Without any, the lowest points of ellipsoids, box corners and
        mesh vertices. Only those within *band* of the lowest count. Of those, the *count* points farthest apart on the
        floor plane become sites, as the extremes of heel and toes.

        Args:
            spec: Spec of the model; it is not modified.
            feet: Body names of each foot (e.g. ``calcn`` and ``toes``).
            count: Sites per foot.
            band: Height range above the lowest point that counts as sole [m].

        Returns:
            The compiled model with the sites and their names.

        Raises:
            ValueError: If a foot has no collision geom of a supported type.
        """
        model = spec.compile()
        data = mujoco.MjData(model)
        data.qpos[:] = model.qpos0
        mujoco.mj_kinematics(model, data)
        spec = spec.copy()
        names: list[tuple[str, ...]] = []
        clearance: list[float] = []
        for f, bodies in enumerate(feet):
            ids = {model.body(b).id for b in bodies}
            found = [
                (int(model.geom_bodyid[g]), point, radius)
                for g in range(model.ngeom)
                if model.geom_bodyid[g] in ids
                and (model.geom_contype[g] or model.geom_conaffinity[g])
                for point, radius in _sole_points(model, data, g)
            ]
            if not found:
                raise ValueError(f"The bodies {tuple(bodies)} have no sole geoms.")
            if any(r > 0 for _, _, r in found):  # a rolling foot keeps these heights
                found = [f for f in found if f[2] > 0]
            world = np.array([p for _, p, _ in found])
            low = world[:, 2] - [r for _, _, r in found]
            keep = np.flatnonzero(low <= low.min() + band)
            foot = []
            for k, i in enumerate(keep[_spread(world[keep, :2], count)]):
                body, point, radius = found[i]
                local = data.xmat[body].reshape(3, 3).T @ (point - data.xpos[body])
                foot.append(f"sole_{f}_{k}")
                clearance.append(radius)
                spec.body(model.body(body).name).add_site(name=foot[-1], pos=local)
            names.append(tuple(foot))
        return cls(spec.compile(), tuple(names), tuple(clearance))


def _sole_points(
    model: mujoco.MjModel, data: mujoco.MjData, geom: int
) -> list[tuple[np.ndarray, float]]:
    """``(world point, its height above the sole)`` of the extremes of geom *geom*."""
    kind = int(model.geom_type[geom])
    size, center = model.geom_size[geom], data.geom_xpos[geom]
    rot = data.geom_xmat[geom].reshape(3, 3)
    if kind == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        return [(center, float(size[0]))]
    if kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        ends = center + np.outer([-1.0, 1.0], size[1] * rot[:, 2])
        return [(end, float(size[0])) for end in ends]
    if kind == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        up = rot.T[:, 2]
        return [(center - rot @ (size**2 * up / np.linalg.norm(size * up)), 0.0)]
    if kind == int(mujoco.mjtGeom.mjGEOM_MESH):
        mesh = int(model.geom_dataid[geom])
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        world = center + model.mesh_vert[start : start + count] @ rot.T
        return [(p, 0.0) for p in world[world[:, 2] <= world[:, 2].min() + 1e-3]]
    if kind in (int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
        half = size if kind == int(mujoco.mjtGeom.mjGEOM_BOX) else size[[0, 0, 1]]
        corners = np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T * half
        world = center + corners @ rot.T
        return [(p, 0.0) for p in world[world[:, 2] <= world[:, 2].min() + 1e-6]]
    return []


def _spread(points: np.ndarray, count: int) -> list[int]:
    """Indices of up to *count* points far apart (farthest-point sampling)."""
    first = int(np.argmax(np.linalg.norm(points - points.mean(axis=0), axis=1)))
    chosen = [first]
    gap = np.linalg.norm(points - points[first], axis=1)
    while len(chosen) < min(count, len(points)) and gap.max() > 1e-9:
        chosen.append(int(np.argmax(gap)))
        gap = np.minimum(gap, np.linalg.norm(points - points[chosen[-1]], axis=1))
    return chosen


def _chain(
    model: mujoco.MjModel, site_ids: Sequence[int]
) -> tuple[list[int], set[int]]:
    """Non-free joints from the sites' bodies up to the world, and the free joints met."""
    joints: set[int] = set()
    roots: set[int] = set()
    for site in site_ids:
        body = int(model.site_bodyid[site])
        while body:
            start = int(model.body_jntadr[body])
            for j in range(start, start + int(model.body_jntnum[body])):
                (roots if model.jnt_type[j] == _FREE else joints).add(j)
            body = int(model.body_parentid[body])
    if not all(model.joint(j).name for j in joints):
        raise ValueError("The joints that move the sole sites must be named.")
    return sorted(joints), roots


def _dofs(model: mujoco.MjModel, joints: Sequence[int]) -> list[int]:
    dofs: list[int] = []
    for j in joints:
        start = int(model.jnt_dofadr[j])
        width = {_FREE: 6, _BALL: 3}.get(int(model.jnt_type[j]), 1)
        dofs.extend(range(start, start + width))
    return dofs


def _difference(model: mujoco.MjModel, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-frame ``b - a`` in dof space."""
    change = np.zeros((len(a), model.nv))
    for t in range(len(a)):
        mujoco.mj_differentiatePos(model, change[t], 1.0, a[t], b[t])
    return change


def _largest(
    model: mujoco.MjModel, change: np.ndarray, joints: Sequence[int]
) -> dict[str, float]:
    """Largest absolute dof change of each joint that moved, by name."""
    out = {}
    for j in joints:
        largest = float(np.abs(change[:, _dofs(model, [j])]).max())
        if largest > 0:
            out[model.joint(j).name] = largest
    return out


def _site_positions(
    model: mujoco.MjModel, qpos: np.ndarray, site_ids: Sequence[int]
) -> np.ndarray:
    data = mujoco.MjData(model)
    xpos = np.empty((len(qpos), len(site_ids), 3))
    for t, pose in enumerate(qpos):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        xpos[t] = data.site_xpos[site_ids]
    return xpos


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """``(start, stop)`` of each run of True."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return list(zip(edges[::2], edges[1::2]))


def _detect(
    height: np.ndarray,
    velocity: np.ndarray,
    foot_of: np.ndarray,
    cfg: FootContactConfig,
    shortest: int,
) -> np.ndarray:
    """Stance ``(T, S)``: touchdown when low, slow and not rising; lift-off when fast or risen."""
    speed = np.linalg.norm(velocity, axis=2)
    stance = np.zeros(height.shape, dtype=bool)
    for s in range(height.shape[1]):
        on, lowest = False, np.inf
        for t in range(len(height)):
            if on:
                lowest = min(lowest, height[t, s])
                on = speed[t, s] <= cfg.speed_off
                on = on and height[t, s] - lowest <= cfg.lift_height
            else:
                on = height[t, s] < cfg.height_on and speed[t, s] < cfg.speed_on
                on = on and velocity[t, s, 2] < 0.25 * cfg.speed_on  # not rising
                lowest = height[t, s]
            stance[t, s] = on
    return _prune(stance, foot_of, shortest)


def _prune(stance: np.ndarray, foot_of: np.ndarray, shortest: int) -> np.ndarray:
    """Drop runs shorter than *shortest*, and touchdowns right after a lift-off."""
    stance = stance.copy()
    for f in np.unique(foot_of):
        sites = foot_of == f
        # A foot that lifted off swings for at least `shortest` frames.
        for start, _ in _runs(~stance[:, sites].any(axis=1)):
            if start:
                stance[start : start + shortest, sites] = False
    for s in range(stance.shape[1]):
        for start, stop in _runs(stance[:, s]):
            if stop - start < shortest:
                stance[start:stop, s] = False
    return stance


def _bridge(values: np.ndarray, known: np.ndarray) -> np.ndarray:
    """*values* at the unknown frames bridged by PCHIP, held past the ends; zero if none known."""
    index = np.flatnonzero(known)
    if len(index) < 2:
        return np.zeros_like(values) + (values[index[0]] if len(index) else 0.0)
    frames = np.clip(np.arange(len(values)), index[0], index[-1])
    return PchipInterpolator(index, values[index], axis=0)(frames)


def _blend(values: np.ndarray, half: int) -> np.ndarray:
    """Hann-window average over ``2 * half + 1`` frames, ends held."""
    if half < 1:
        return values
    kernel = np.hanning(2 * half + 3)[1:-1]
    return convolve1d(values, kernel / kernel.sum(), axis=0, mode="nearest")


__all__ = [
    "FootContactConfig",
    "FootContactResult",
    "SoleModel",
    "clean_foot_contact",
]
