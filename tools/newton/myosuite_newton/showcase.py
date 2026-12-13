# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Coupled multi-physics musculoskeletal showcases for Newton + MyoSuite."""

from __future__ import annotations

import argparse
import json
import time
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import mujoco_warp as mjwarp
import newton
import numpy as np
import warp as wp
from newton.sensors import SensorTactile
from newton.solvers import SolverImplicitMPM, SolverMuJoCo, SolverVBD
from newton.solvers.experimental.coupled import SolverCoupledProxy

from myosuite import make_env
from myosuite.integrations.newton import IndexMapping, NewtonAccessor, resolve_env_xml
from myosuite.terms.base_action import muscle_normalize_action
from myosuite_newton.sim import prepare_scene_xml


@dataclass
class _SimContext:
    reference_model: mujoco.MjModel
    solver: Any
    mapping: IndexMapping
    num_envs: int = 1
    ctrl_dt: float = 0.01


@dataclass(frozen=True)
class HandSoftObjectCondition:
    """Single stiffness condition from the ``MyoHand`` + ``SolverVBD`` showcase."""

    label: str
    youngs_modulus_pa: float
    num_particles: int
    num_tetrahedra: int
    mean_tet_vol_ratio: float
    p10_tet_vol_ratio: float
    mean_flex_qpos_rad: float
    mean_flexor_length_m: float
    sum_flexor_tension_n: float
    graphed_substeps_per_s: float
    time_s: list[float]
    mean_tet_vol_ratio_traj: list[float]
    p10_tet_vol_ratio_traj: list[float]
    mean_flex_qpos_traj: list[float]
    sum_flexor_tension_traj: list[float]
    particles_init: np.ndarray
    particles_final: np.ndarray
    tet_indices: np.ndarray
    tet_vol_ratios: np.ndarray
    finger_chains_final: dict[str, np.ndarray]

    def summary_dict(self) -> dict[str, Any]:
        """Return JSON-serializable scalar and time-series metrics."""
        return {
            "label": self.label,
            "youngs_modulus_pa": self.youngs_modulus_pa,
            "num_particles": self.num_particles,
            "num_tetrahedra": self.num_tetrahedra,
            "mean_tet_vol_ratio": self.mean_tet_vol_ratio,
            "p10_tet_vol_ratio": self.p10_tet_vol_ratio,
            "mean_flex_qpos_rad": self.mean_flex_qpos_rad,
            "mean_flexor_length_m": self.mean_flexor_length_m,
            "sum_flexor_tension_n": self.sum_flexor_tension_n,
            "graphed_substeps_per_s": self.graphed_substeps_per_s,
            "time_s": self.time_s,
            "mean_tet_vol_ratio_traj": self.mean_tet_vol_ratio_traj,
            "p10_tet_vol_ratio_traj": self.p10_tet_vol_ratio_traj,
            "mean_flex_qpos_traj": self.mean_flex_qpos_traj,
            "sum_flexor_tension_traj": self.sum_flexor_tension_traj,
        }


@dataclass(frozen=True)
class HandSoftObjectResult:
    """Aggregated ``MyoHand`` + ``SolverVBD`` Neo-Hookean squeeze showcase result."""

    env_id: str
    num_muscles: int
    num_dofs: int
    substep_dt: float
    num_substeps: int
    conditions: tuple[HandSoftObjectCondition, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable showcase summary."""
        return {
            "env_id": self.env_id,
            "num_muscles": self.num_muscles,
            "num_dofs": self.num_dofs,
            "substep_dt": self.substep_dt,
            "num_substeps": self.num_substeps,
            "conditions": [c.summary_dict() for c in self.conditions],
        }


@dataclass(frozen=True)
class LegGranularCondition:
    """Single substrate condition from the ``MyoLeg`` + ``SolverImplicitMPM`` showcase."""

    label: str
    friction: float
    youngs_modulus_pa: float
    num_particles: int
    min_foot_z_m: float
    sand_rim_z_m: float
    max_pelvis_z_m: float
    end_pelvis_z_m: float
    peak_plantarflexor_force_n: float
    peak_mpm_grf_n: float
    coupled_frames_per_s: float
    time_s: list[float]
    calcn_r_z_traj: list[float]
    pelvis_z_traj: list[float]
    plantarflexor_force_traj: list[float]
    mpm_grf_traj: list[float]
    sand_particles_final: np.ndarray | None
    leg_chains_final: dict[str, np.ndarray]

    def summary_dict(self) -> dict[str, Any]:
        """Return JSON-serializable scalar and time-series metrics."""
        return {
            "label": self.label,
            "friction": self.friction,
            "youngs_modulus_pa": self.youngs_modulus_pa,
            "num_particles": self.num_particles,
            "min_foot_z_m": self.min_foot_z_m,
            "sand_rim_z_m": self.sand_rim_z_m,
            "max_pelvis_z_m": self.max_pelvis_z_m,
            "end_pelvis_z_m": self.end_pelvis_z_m,
            "peak_plantarflexor_force_n": self.peak_plantarflexor_force_n,
            "peak_mpm_grf_n": self.peak_mpm_grf_n,
            "coupled_frames_per_s": self.coupled_frames_per_s,
            "time_s": self.time_s,
            "calcn_r_z_traj": self.calcn_r_z_traj,
            "pelvis_z_traj": self.pelvis_z_traj,
            "plantarflexor_force_traj": self.plantarflexor_force_traj,
            "mpm_grf_traj": self.mpm_grf_traj,
        }


@dataclass(frozen=True)
class LegGranularSandResult:
    """Aggregated ``MyoLeg`` + ``SolverImplicitMPM`` granular push-off result."""

    env_id: str
    num_muscles: int
    frame_dt: float
    substeps_per_frame: int
    num_frames: int
    conditions: tuple[LegGranularCondition, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable showcase summary."""
        return {
            "env_id": self.env_id,
            "num_muscles": self.num_muscles,
            "frame_dt": self.frame_dt,
            "substeps_per_frame": self.substeps_per_frame,
            "num_frames": self.num_frames,
            "conditions": [c.summary_dict() for c in self.conditions],
        }


@dataclass(frozen=True)
class ClosedLoopSandWalkResult:
    """Zero-shot transfer of published ``myoLegDirectionalForward-v0`` RL policy onto MPM sand."""

    env_id: str
    checkpoint_name: str
    num_steps: int
    ctrl_dt: float
    num_sand_particles: int
    rigid_forward_dist_m: float
    sand_forward_dist_m: float
    rigid_end_pelvis_z_m: float
    sand_end_pelvis_z_m: float
    min_sand_z_m: float
    max_sand_z_m: float
    time_s: list[float]
    rigid_forward_traj: list[float]
    sand_forward_traj: list[float]
    rigid_pelvis_z_traj: list[float]
    sand_pelvis_z_traj: list[float]
    sand_particles_final: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable closed-loop transfer metrics."""
        return {
            "env_id": self.env_id,
            "checkpoint_name": self.checkpoint_name,
            "num_steps": self.num_steps,
            "ctrl_dt": self.ctrl_dt,
            "num_sand_particles": self.num_sand_particles,
            "rigid_forward_dist_m": self.rigid_forward_dist_m,
            "sand_forward_dist_m": self.sand_forward_dist_m,
            "rigid_end_pelvis_z_m": self.rigid_end_pelvis_z_m,
            "sand_end_pelvis_z_m": self.sand_end_pelvis_z_m,
            "min_sand_z_m": self.min_sand_z_m,
            "max_sand_z_m": self.max_sand_z_m,
            "time_s": self.time_s,
            "rigid_forward_traj": self.rigid_forward_traj,
            "sand_forward_traj": self.sand_forward_traj,
            "rigid_pelvis_z_traj": self.rigid_pelvis_z_traj,
            "sand_pelvis_z_traj": self.sand_pelvis_z_traj,
        }


@dataclass(frozen=True)
class HandTactileCondition:
    """Single object hydroelastic stiffness sweep from ``MyoHand`` + ``SensorTactile``."""

    label: str
    pad_kh_pa_per_m: float
    object_kh_pa_per_m: float
    theoretical_pad_share: float
    activation_levels: list[float]
    flexor_tension_n: list[float]
    per_digit_peak_mm: dict[str, list[float]]
    per_digit_hit_count: dict[str, list[int]]
    per_digit_contact_area_mm2: dict[str, list[float]]
    final_maps_mm: dict[str, np.ndarray]

    def summary_dict(self) -> dict[str, Any]:
        """Return JSON-serializable scalar and trajectory tactile metrics."""
        return {
            "label": self.label,
            "pad_kh_pa_per_m": self.pad_kh_pa_per_m,
            "object_kh_pa_per_m": self.object_kh_pa_per_m,
            "theoretical_pad_share": self.theoretical_pad_share,
            "activation_levels": self.activation_levels,
            "flexor_tension_n": self.flexor_tension_n,
            "per_digit_peak_mm": self.per_digit_peak_mm,
            "per_digit_hit_count": self.per_digit_hit_count,
            "per_digit_contact_area_mm2": self.per_digit_contact_area_mm2,
        }


@dataclass(frozen=True)
class HandTactileBatchPoint:
    """Batched CUDA-graphed throughput point for ``SolverMuJoCo`` + ``SensorTactile``."""

    num_worlds: int
    total_taxels: int
    phys_only_env_substeps_per_s: float
    phys_plus_tactile_rl_50hz_env_substeps_per_s: float
    phys_plus_tactile_dense_250hz_env_substeps_per_s: float
    rl_50hz_overhead_pct: float
    dense_250hz_overhead_pct: float
    dense_250hz_million_taxels_per_s: float

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable batched scaling metrics."""
        return {
            "num_worlds": self.num_worlds,
            "total_taxels": self.total_taxels,
            "phys_only_env_substeps_per_s": self.phys_only_env_substeps_per_s,
            "phys_plus_tactile_rl_50hz_env_substeps_per_s": (
                self.phys_plus_tactile_rl_50hz_env_substeps_per_s
            ),
            "phys_plus_tactile_dense_250hz_env_substeps_per_s": (
                self.phys_plus_tactile_dense_250hz_env_substeps_per_s
            ),
            "rl_50hz_overhead_pct": self.rl_50hz_overhead_pct,
            "dense_250hz_overhead_pct": self.dense_250hz_overhead_pct,
            "dense_250hz_million_taxels_per_s": self.dense_250hz_million_taxels_per_s,
        }


@dataclass(frozen=True)
class HandTactileGraspResult:
    """Aggregated ``MyoHand`` + ``SensorTactile`` hydroelastic fingertip grasp result."""

    env_id: str
    num_muscles: int
    digits: tuple[str, ...]
    taxel_grid_shape: tuple[int, int]
    taxels_per_hand: int
    substep_dt: float
    conditions: tuple[HandTactileCondition, ...]
    batch_scaling: tuple[HandTactileBatchPoint, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable tactile showcase metrics."""
        return {
            "env_id": self.env_id,
            "num_muscles": self.num_muscles,
            "digits": list(self.digits),
            "taxel_grid_shape": list(self.taxel_grid_shape),
            "taxels_per_hand": self.taxels_per_hand,
            "substep_dt": self.substep_dt,
            "conditions": [c.summary_dict() for c in self.conditions],
            "batch_scaling": [b.to_dict() for b in self.batch_scaling],
        }


def patch_coupled_tendon_sentinels(model: newton.Model) -> None:
    """Mark empty fixed/spatial tendon slices with ``-1`` for ``SolverCoupled`` compaction."""
    if not hasattr(model, "mujoco"):
        return
    mj_ns = model.mujoco
    if mj_ns.tendon_joint_adr is not None and mj_ns.tendon_joint_num is not None:
        jnum = mj_ns.tendon_joint_num.numpy()
        jadr = mj_ns.tendon_joint_adr.numpy()
        if np.any(jnum == 0):
            jadr[jnum == 0] = -1
            mj_ns.tendon_joint_adr.assign(jadr)
    if mj_ns.tendon_wrap_adr is not None and mj_ns.tendon_wrap_num is not None:
        wnum = mj_ns.tendon_wrap_num.numpy()
        wadr = mj_ns.tendon_wrap_adr.numpy()
        if np.any(wnum == 0):
            wadr[wnum == 0] = -1
            mj_ns.tendon_wrap_adr.assign(wadr)


def _sync_initial_mjc_qpos(
    model: newton.Model,
    state_0: newton.State,
    mjc_view: Any,
    mjc_sub: SolverMuJoCo,
    mapping: IndexMapping,
    qpos_src: np.ndarray,
    coupled_solver: SolverCoupledProxy | None = None,
) -> None:
    nd = mjc_sub.mjw_data
    q_conv = qpos_src[mapping.conv_to_src_qpos].astype(np.float32).reshape(1, -1)
    nd.qpos.assign(q_conv)
    with mjc_sub._scoped_mujoco_warp_execution():
        mjwarp.fwd_position(mjc_sub.mjw_model, nd, factorize=False)
        mjwarp.fwd_velocity(mjc_sub.mjw_model, nd)
        mjwarp.fwd_actuation(mjc_sub.mjw_model, nd)
    if coupled_solver is not None:
        entry_st = coupled_solver.entry_state("mjc", "input")
        mjc_sub._update_newton_state(mjc_view, entry_st, nd, state_prev=entry_st)
        jq_entry = entry_st.joint_q.numpy()
        jq_parent = state_0.joint_q.numpy()
        jq_parent[: len(jq_entry)] = jq_entry
        model.joint_q.assign(jq_parent)
        state_0.joint_q.assign(jq_parent)
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
        coupled_solver.sync_entry_states(state_0)
    else:
        mjc_sub._update_newton_state(mjc_view, state_0, nd, state_prev=state_0)
        model.joint_q.assign(state_0.joint_q)
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)


def _tet_volumes(pts: np.ndarray, tet_idx: np.ndarray) -> np.ndarray:
    a = pts[tet_idx[:, 1]] - pts[tet_idx[:, 0]]
    b = pts[tet_idx[:, 2]] - pts[tet_idx[:, 0]]
    c = pts[tet_idx[:, 3]] - pts[tet_idx[:, 0]]
    return np.abs(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0


def _prepare_mpm_compatible_leg_xml(
    raw_xml: str, *, remove_floor: bool
) -> tuple[mujoco.MjModel, str]:
    root = ET.fromstring(raw_xml)
    wb = root.find("worldbody")
    if wb is not None:
        drop_names = {"terrain", "floor"} if remove_floor else {"terrain"}
        for g in list(wb.findall("geom")):
            if g.attrib.get("name") in drop_names:
                wb.remove(g)
    for asset in list(root.findall("asset")):
        for hf in list(asset.findall("hfield")):
            asset.remove(hf)
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    for g in spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            g.type = mujoco.mjtGeom.mjGEOM_BOX
    for s in spec.sites:
        if s.type == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            s.type = mujoco.mjtGeom.mjGEOM_SPHERE
    mj_leg = spec.compile()
    return mj_leg, prepare_scene_xml(spec.to_xml(), mj_leg)


def run_hand_soft_object_showcase(
    *,
    stiffnesses_pa: Sequence[tuple[str, float]] = (
        ("soft_45kPa", 4.5e4),
        ("putty_140kPa", 1.4e5),
        ("stiff_600kPa", 6.0e5),
    ),
    num_substeps: int = 224,
    substep_dt: float = 0.002,
    sample_every: int = 8,
    vbd_iterations: int = 14,
    device: str = "cuda:0",
) -> HandSoftObjectResult:
    """Couple 39-muscle ``MyoHand`` (``SolverMuJoCo``) with ``SolverVBD`` Neo-Hookean soft blocks."""
    env_id = "myoHandObjHoldFixed-v0"
    env = make_env(env_id)
    env.reset(seed=0)
    qpos_init = env.unwrapped.data.qpos.copy()
    env.close()

    xml_path, _ = resolve_env_xml(env_id)
    raw_xml = Path(xml_path).read_text(encoding="utf-8")
    root = ET.fromstring(raw_xml)
    wb = root.find("worldbody")
    if wb is not None:
        for b in list(wb.findall("body")):
            if b.attrib.get("name") in ("object", "goal"):
                wb.remove(b)
    for tag in ("sensor", "contact", "tendon", "equality"):
        for elem in list(root.findall(tag)):
            for child in list(elem):
                if "object" in ET.tostring(child, encoding="unicode"):
                    elem.remove(child)

    clean_xml = ET.tostring(root, encoding="unicode")
    mj_hand = mujoco.MjModel.from_xml_string(clean_xml)
    mj_data = mujoco.MjData(mj_hand)
    mj_data.qpos[:] = qpos_init[: mj_hand.nq]
    mujoco.mj_forward(mj_hand, mj_data)

    palm_bodies = ("secondmc", "thirdmc", "fourthmc", "proxph2", "proxph3", "proxph4")
    palm_center = np.mean(
        [mj_data.xpos[mj_hand.body(b).id] for b in palm_bodies], axis=0
    )
    prepped_xml = prepare_scene_xml(clean_xml, mj_hand)

    act_names = [mj_hand.actuator(i).name for i in range(mj_hand.nu)]
    ctrl_src = np.zeros(mj_hand.nu, dtype=np.float32)
    for i, nm in enumerate(act_names):
        if any(nm.startswith(p) for p in ("FDS", "FDP", "FPL", "OP", "LU_RB")):
            ctrl_src[i] = 0.95
        elif nm in ("ECRL", "ECRB", "FCR", "FCU", "PT"):
            ctrl_src[i] = 0.30

    flex_act_idx = [
        i
        for i, nm in enumerate(act_names)
        if any(nm.startswith(p) for p in ("FDS", "FDP", "FPL"))
    ]
    flex_qpos_idx = [
        int(mj_hand.jnt_qposadr[j])
        for j in range(mj_hand.njnt)
        if any(k in mj_hand.joint(j).name.lower() for k in ("mcp", "pm", "md", "ip"))
        and "abd" not in mj_hand.joint(j).name.lower()
    ]
    finger_body_groups = {
        "thumb": ("lunate", "trapezium", "firstmc", "proximal_thumb", "distal_thumb"),
        "index": ("lunate", "secondmc", "proxph2", "midph2", "distph2"),
        "middle": ("lunate", "thirdmc", "proxph3", "midph3", "distph3"),
        "ring": ("lunate", "fourthmc", "proxph4", "midph4", "distph4"),
        "little": ("lunate", "fifthmc", "proxph5", "midph5", "distph5"),
    }

    conditions: list[HandSoftObjectCondition] = []
    nu_poisson = 0.40
    gx, gy, gz = 4, 5, 4
    cx, cy, cz = 0.011, 0.012, 0.011
    origin = palm_center + np.array([-0.5 * gx * cx, -0.5 * gy * cy - 0.008, 0.012])

    for label, youngs_pa in stiffnesses_pa:
        k_mu = youngs_pa / (2.0 * (1.0 + nu_poisson))
        k_lambda = (
            youngs_pa * nu_poisson / ((1.0 + nu_poisson) * (1.0 - 2.0 * nu_poisson))
        )

        builder = newton.ModelBuilder()
        builder.default_shape_cfg.ke = 1.0e4
        builder.default_shape_cfg.mu = 1.1
        SolverMuJoCo.register_custom_attributes(builder)
        rigid_start = builder.body_count
        builder.add_mjcf(
            prepped_xml,
            ignore_names=["floor"],
            ctrl_direct=True,
            parse_sites=True,
            enable_self_collisions=True,
        )
        rigid_end = builder.body_count

        builder.add_soft_grid(
            pos=wp.vec3(float(origin[0]), float(origin[1]), float(origin[2])),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0, 0.0, 0.0),
            dim_x=gx,
            dim_y=gy,
            dim_z=gz,
            cell_x=cx,
            cell_y=cy,
            cell_z=cz,
            density=900.0,
            k_mu=float(k_mu),
            k_lambda=float(k_lambda),
            k_damp=1.5e-3 * float(k_mu),
            particle_radius=0.004,
        )
        builder.color()
        model = builder.finalize(device=device)
        patch_coupled_tendon_sentinels(model)
        model.soft_contact_ke = 1.0e4
        model.soft_contact_kd = 35.0
        model.soft_contact_mu = 1.1

        rigid_bodies = list(range(rigid_start, rigid_end))
        solver = SolverCoupledProxy(
            model=model,
            entries=[
                SolverCoupledProxy.Entry(
                    name="mjc",
                    solver=lambda v: SolverMuJoCo(
                        model=v,
                        use_mujoco_contacts=True,
                        integrator="euler",
                        solver="newton",
                        iterations=20,
                        ls_iterations=20,
                        njmax=1024,
                        nconmax=1024,
                    ),
                    bodies=rigid_bodies,
                    joints=list(range(model.joint_count)),
                    shapes=list(range(model.shape_count)),
                ),
                SolverCoupledProxy.Entry(
                    name="vbd",
                    solver=lambda v: SolverVBD(
                        model=v,
                        iterations=vbd_iterations,
                        friction_epsilon=0.01,
                        particle_enable_self_contact=False,
                    ),
                    bodies=[],
                    particles=list(range(model.particle_count)),
                ),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy(
                        source="mjc",
                        destination="vbd",
                        bodies=rigid_bodies,
                        mass_scale=1.0,
                        mode="lagged",
                        collision_pipeline=lambda v: newton.CollisionPipeline(
                            v, soft_contact_max=4096
                        ),
                        collide_interval=1,
                    )
                ],
                iterations=1,
            ),
        )
        mjc_sub = solver.solver("mjc")
        mjc_view = solver.view("mjc")
        mapping = IndexMapping.build(mj_hand, mjc_view, mjc_sub)
        state_0 = model.state()
        state_1 = model.state()
        _sync_initial_mjc_qpos(
            model, state_0, mjc_view, mjc_sub, mapping, qpos_init[: mj_hand.nq], solver
        )

        control = model.control()
        contacts = newton.Contacts(0, 0, device=device)
        control.mujoco.ctrl.assign(ctrl_src[mapping.conv_to_src_ctrl])
        acc = NewtonAccessor(_SimContext(mj_hand, mjc_sub, mapping, 1, substep_dt))

        tet_idx = model.tet_indices.numpy().reshape(-1, 4)
        p0 = state_0.particle_q.numpy().copy()
        v0 = np.maximum(_tet_volumes(p0, tet_idx), 1.0e-12)

        time_s: list[float] = []
        mean_vr_traj: list[float] = []
        p10_vr_traj: list[float] = []
        flex_q_traj: list[float] = []
        tension_traj: list[float] = []

        def _record_sample(
            step_idx: int,
            st: newton.State,
            *,
            t_idx: np.ndarray = tet_idx,
            vol0: np.ndarray = v0,
            ts: list[float] = time_s,
            mvr: list[float] = mean_vr_traj,
            pvr: list[float] = p10_vr_traj,
            fq: list[float] = flex_q_traj,
            ten: list[float] = tension_traj,
            ac: NewtonAccessor = acc,
        ) -> None:
            pq_cur = st.particle_q.numpy()
            vr_cur = _tet_volumes(pq_cur, t_idx) / vol0
            ts.append(round(step_idx * substep_dt, 5))
            mvr.append(float(np.mean(vr_cur)))
            pvr.append(float(np.percentile(vr_cur, 10)))
            fq.append(float(np.mean(ac.joint_pos()[0, flex_qpos_idx])))
            ten.append(float(np.sum(-ac.muscle_force()[0, flex_act_idx])))

        _record_sample(0, state_0)

        # Warm up 2 substeps eagerly, then capture a 2-substep CUDA graph when on CUDA.
        use_graph = str(device).startswith("cuda")
        for s_idx in range(1, min(3, num_substeps + 1)):
            state_0.clear_forces()
            solver.step(state_0, state_1, control, contacts, substep_dt)
            state_0, state_1 = state_1, state_0
            if s_idx % sample_every == 0:
                _record_sample(s_idx, state_0)

        graph = None
        if use_graph and num_substeps >= 4:
            with wp.ScopedDevice(model.device), wp.ScopedCapture() as cap:
                state_0.clear_forces()
                solver.step(state_0, state_1, control, contacts, substep_dt)
                state_1.clear_forces()
                solver.step(state_1, state_0, control, contacts, substep_dt)
            graph = cap.graph

        cur_step = min(2, num_substeps)
        wp.synchronize()
        t_wall_start = time.perf_counter()
        timed_substeps = 0
        while cur_step < num_substeps:
            if graph is not None and (num_substeps - cur_step) >= 2:
                with wp.ScopedDevice(model.device):
                    wp.capture_launch(graph)
                cur_step += 2
                timed_substeps += 2
            else:
                state_0.clear_forces()
                solver.step(state_0, state_1, control, contacts, substep_dt)
                state_0, state_1 = state_1, state_0
                cur_step += 1
                timed_substeps += 1
            if cur_step % sample_every == 0 or cur_step == num_substeps:
                wp.synchronize()
                _record_sample(cur_step, state_0)
        wp.synchronize()
        elapsed = max(time.perf_counter() - t_wall_start, 1.0e-9)

        p_end = state_0.particle_q.numpy().copy()
        vr_end = _tet_volumes(p_end, tet_idx) / v0
        q_end = acc.joint_pos()[0]
        m_force_end = acc.muscle_force()[0]
        m_len_end = acc.muscle_length()[0]
        xpos_end = mjc_sub.mjw_data.xpos.numpy()[0, mapping.src_to_conv_body]
        chains = {
            fname: np.array(
                [xpos_end[mj_hand.body(b).id] for b in bnames], dtype=np.float32
            )
            for fname, bnames in finger_body_groups.items()
        }

        conditions.append(
            HandSoftObjectCondition(
                label=label,
                youngs_modulus_pa=float(youngs_pa),
                num_particles=int(p_end.shape[0]),
                num_tetrahedra=int(tet_idx.shape[0]),
                mean_tet_vol_ratio=float(np.mean(vr_end)),
                p10_tet_vol_ratio=float(np.percentile(vr_end, 10)),
                mean_flex_qpos_rad=float(np.mean(q_end[flex_qpos_idx])),
                mean_flexor_length_m=float(np.mean(m_len_end[flex_act_idx])),
                sum_flexor_tension_n=float(np.sum(-m_force_end[flex_act_idx])),
                graphed_substeps_per_s=float(timed_substeps / elapsed),
                time_s=time_s,
                mean_tet_vol_ratio_traj=mean_vr_traj,
                p10_tet_vol_ratio_traj=p10_vr_traj,
                mean_flex_qpos_traj=flex_q_traj,
                sum_flexor_tension_traj=tension_traj,
                particles_init=p0,
                particles_final=p_end,
                tet_indices=tet_idx,
                tet_vol_ratios=vr_end,
                finger_chains_final=chains,
            )
        )

    return HandSoftObjectResult(
        env_id=env_id,
        num_muscles=int(mj_hand.nu),
        num_dofs=int(mj_hand.nv),
        substep_dt=float(substep_dt),
        num_substeps=int(num_substeps),
        conditions=tuple(conditions),
    )


def run_leg_granular_sand_showcase(
    *,
    substrates: Sequence[tuple[str, float, float]] = (
        ("rigid_ground", 0.80, 0.0),
        ("packed_sand_mpm", 0.85, 8.0e6),
        ("loose_sand_mpm", 0.48, 1.5e6),
    ),
    num_frames: int = 45,
    frame_dt: float = 0.01,
    substeps_per_frame: int = 5,
    voxel_size: float = 0.032,
    particles_per_cell: float = 2.5,
    mpm_max_iterations: int = 40,
    device: str = "cuda:0",
) -> LegGranularSandResult:
    """Couple 80-muscle ``MyoLeg`` (``SolverMuJoCo``) with ``SolverImplicitMPM`` granular beds."""
    env_id = "myoLegStandRandom-v0"
    env = make_env(env_id)
    env.reset(seed=0)
    qpos_init = env.unwrapped.data.qpos.copy()
    env.close()

    xml_path, _ = resolve_env_xml(env_id)
    raw_xml = Path(xml_path).read_text(encoding="utf-8")
    mj_leg, prepped_xml = _prepare_mpm_compatible_leg_xml(raw_xml, remove_floor=True)

    qpos_start = qpos_init[: mj_leg.nq].copy()
    qpos_start[2] += 0.025

    act_names = [mj_leg.actuator(i).name for i in range(mj_leg.nu)]
    calcn_r_id = mj_leg.body("calcn_r").id
    toes_r_id = mj_leg.body("toes_r").id
    pelvis_id = mj_leg.body("pelvis").id
    pf_idx = [
        i
        for i, nm in enumerate(act_names)
        if any(k in nm for k in ("soleus_r", "gasmed_r", "gaslat_r"))
    ]
    leg_body_groups = {
        "right_leg": ("pelvis", "femur_r", "tibia_r", "talus_r", "calcn_r", "toes_r"),
        "left_leg": ("pelvis", "femur_l", "tibia_l", "talus_l", "calcn_l", "toes_l"),
    }

    def _leg_ctrl_at(t: float) -> np.ndarray:
        ctrl = np.full(mj_leg.nu, 0.05, dtype=np.float32)
        push = float(np.clip((t - 0.08) / 0.12, 0.0, 1.0))
        for i, nm in enumerate(act_names):
            if any(k in nm for k in ("vasmed", "vaslat", "vasint", "glmax", "glmed")):
                ctrl[i] = 0.55 + 0.35 * push
            elif any(k in nm for k in ("soleus", "gasmed", "gaslat", "fdl", "fhl")):
                ctrl[i] = 0.30 + 0.70 * push
            elif "tibant" in nm:
                ctrl[i] = 0.25 * (1.0 - push)
        return ctrl

    conditions: list[LegGranularCondition] = []
    sim_dt = frame_dt / substeps_per_frame

    for label, friction, youngs_pa in substrates:
        is_mpm = youngs_pa > 0.0
        builder = newton.ModelBuilder()
        builder.default_shape_cfg.mu = 0.8
        SolverMuJoCo.register_custom_attributes(builder)
        if is_mpm:
            SolverImplicitMPM.register_custom_attributes(builder)

        rigid_start = builder.body_count
        builder.add_mjcf(
            prepped_xml,
            ctrl_direct=True,
            parse_sites=True,
            enable_self_collisions=False,
        )
        rigid_end = builder.body_count

        time_s: list[float] = []
        calcn_z_traj: list[float] = []
        pelvis_z_traj: list[float] = []
        pf_force_traj: list[float] = []
        mpm_grf_traj: list[float] = []

        if not is_mpm:
            builder.add_ground_plane()
            model = builder.finalize(device=device)
            patch_coupled_tendon_sentinels(model)
            mjc_sub = SolverMuJoCo(
                model=model,
                use_mujoco_contacts=False,
                integrator="euler",
                solver="newton",
                iterations=25,
                ls_iterations=25,
                njmax=1024,
                nconmax=1024,
            )
            mapping = IndexMapping.build(mj_leg, model, mjc_sub)
            state_0 = model.state()
            state_1 = model.state()
            _sync_initial_mjc_qpos(
                model, state_0, model, mjc_sub, mapping, qpos_start, None
            )
            cp = newton.CollisionPipeline(model, soft_contact_max=0)
            contacts = cp.contacts()
            control = model.control()
            acc = NewtonAccessor(_SimContext(mj_leg, mjc_sub, mapping, 1, frame_dt))

            min_foot_z = float("inf")
            max_pelvis_z = float("-inf")
            peak_pf = 0.0
            wp.synchronize()
            t0 = time.perf_counter()
            for frame_i in range(num_frames):
                t = frame_i * frame_dt
                control.mujoco.ctrl.assign(_leg_ctrl_at(t)[mapping.conv_to_src_ctrl])
                for _ in range(substeps_per_frame):
                    state_0.clear_forces()
                    cp.collide(state_0, contacts)
                    mjc_sub.step(state_0, state_1, control, contacts, sim_dt)
                    state_0, state_1 = state_1, state_0
                xpos = mjc_sub.mjw_data.xpos.numpy()[0, mapping.src_to_conv_body]
                foot_z = float(min(xpos[calcn_r_id, 2], xpos[toes_r_id, 2]))
                pel_z = float(xpos[pelvis_id, 2])
                pf_f = float(np.sum(-acc.muscle_force()[0, pf_idx]))
                min_foot_z = min(min_foot_z, foot_z)
                max_pelvis_z = max(max_pelvis_z, pel_z)
                peak_pf = max(peak_pf, pf_f)
                time_s.append(round((frame_i + 1) * frame_dt, 4))
                calcn_z_traj.append(foot_z)
                pelvis_z_traj.append(pel_z)
                pf_force_traj.append(pf_f)
                mpm_grf_traj.append(0.0)
            wp.synchronize()
            elapsed = max(time.perf_counter() - t0, 1.0e-9)
            xpos_end = mjc_sub.mjw_data.xpos.numpy()[0, mapping.src_to_conv_body]
            chains = {
                lname: np.array(
                    [xpos_end[mj_leg.body(b).id] for b in bnames], dtype=np.float32
                )
                for lname, bnames in leg_body_groups.items()
            }
            conditions.append(
                LegGranularCondition(
                    label=label,
                    friction=float(friction),
                    youngs_modulus_pa=0.0,
                    num_particles=0,
                    min_foot_z_m=min_foot_z,
                    sand_rim_z_m=0.0,
                    max_pelvis_z_m=max_pelvis_z,
                    end_pelvis_z_m=float(xpos_end[pelvis_id, 2]),
                    peak_plantarflexor_force_n=peak_pf,
                    peak_mpm_grf_n=0.0,
                    coupled_frames_per_s=float(num_frames / elapsed),
                    time_s=time_s,
                    calcn_r_z_traj=calcn_z_traj,
                    pelvis_z_traj=pelvis_z_traj,
                    plantarflexor_force_traj=pf_force_traj,
                    mpm_grf_traj=mpm_grf_traj,
                    sand_particles_final=None,
                    leg_chains_final=chains,
                )
            )
        else:
            builder.add_shape_plane(
                body=-1,
                xform=wp.transform(p=wp.vec3(0.0, 0.0, -0.16), q=wp.quat_identity()),
                width=0.0,
                length=0.0,
            )
            bed_lo = np.array([-0.40, -0.30, -0.16])
            bed_hi = np.array([0.40, 0.55, 0.00])
            bed_res = np.array(
                np.ceil(particles_per_cell * (bed_hi - bed_lo) / voxel_size), dtype=int
            )
            cell_size = (bed_hi - bed_lo) / bed_res
            radius = float(np.max(cell_size) * 0.5)
            mass = float(np.prod(cell_size) * 1800.0)
            builder.add_particle_grid(
                pos=wp.vec3(bed_lo),
                rot=wp.quat_identity(),
                vel=wp.vec3(0.0),
                dim_x=int(bed_res[0]) + 1,
                dim_y=int(bed_res[1]) + 1,
                dim_z=int(bed_res[2]) + 1,
                cell_x=float(cell_size[0]),
                cell_y=float(cell_size[1]),
                cell_z=float(cell_size[2]),
                mass=mass,
                jitter=1.5 * radius,
                radius_mean=radius,
                custom_attributes={
                    "mpm:friction": float(friction),
                    "mpm:young_modulus": float(youngs_pa),
                    "mpm:poisson_ratio": 0.30,
                },
            )
            model = builder.finalize(device=device)
            patch_coupled_tendon_sentinels(model)
            st_np = model.shape_type.numpy()
            if np.any(st_np == int(newton.GeoType.ELLIPSOID)):
                st_np[st_np == int(newton.GeoType.ELLIPSOID)] = int(newton.GeoType.BOX)
                model.shape_type.assign(st_np)

            mpm_cfg = SolverImplicitMPM.Config()
            mpm_cfg.voxel_size = float(voxel_size)
            mpm_cfg.grid_type = "fixed"
            mpm_cfg.grid_padding = 30
            mpm_cfg.max_active_cell_count = 1 << 15
            mpm_cfg.strain_basis = "P0"
            mpm_cfg.max_iterations = int(mpm_max_iterations)
            mpm_cfg.critical_fraction = 0.0

            rigid_bodies = list(range(rigid_start, rigid_end))
            solver = SolverCoupledProxy(
                model=model,
                entries=[
                    SolverCoupledProxy.Entry(
                        name="mjc",
                        solver=lambda v: SolverMuJoCo(
                            model=v,
                            use_mujoco_contacts=False,
                            integrator="euler",
                            solver="newton",
                            iterations=25,
                            ls_iterations=25,
                            njmax=1024,
                            nconmax=1024,
                        ),
                        bodies=rigid_bodies,
                        joints=list(range(model.joint_count)),
                        shapes=list(range(model.shape_count)),
                        substeps=substeps_per_frame,
                    ),
                    SolverCoupledProxy.Entry(
                        name="mpm",
                        solver=lambda v, cfg=mpm_cfg: SolverImplicitMPM(
                            model=v, config=cfg
                        ),
                        particles=list(range(model.particle_count)),
                        in_place=True,
                    ),
                ],
                coupling=SolverCoupledProxy.Config(
                    proxies=[
                        SolverCoupledProxy.Proxy(
                            source="mjc",
                            destination="mpm",
                            bodies=rigid_bodies,
                            mass_scale=1.0,
                            mode="lagged",
                            collision_pipeline=lambda _m: None,
                        )
                    ],
                    iterations=1,
                ),
            )
            mjc_sub = solver.solver("mjc")
            mjc_view = solver.view("mjc")
            mpm_sub = solver.solver("mpm")
            mapping = IndexMapping.build(mj_leg, mjc_view, mjc_sub)
            state_0 = model.state()
            _sync_initial_mjc_qpos(
                model, state_0, mjc_view, mjc_sub, mapping, qpos_start, solver
            )
            cp = newton.CollisionPipeline(model, soft_contact_max=0)
            contacts = cp.contacts()
            control = model.control()
            acc = NewtonAccessor(_SimContext(mj_leg, mjc_sub, mapping, 1, frame_dt))

            # Warm up 1 coupled frame so Warp JIT-compiles MPM kernels prior to steady-state timing.
            control.mujoco.ctrl.assign(_leg_ctrl_at(0.0)[mapping.conv_to_src_ctrl])
            state_0.clear_forces()
            cp.collide(state_0, contacts)
            solver.step(state_0, state_0, control, contacts, frame_dt)
            wp.synchronize()

            # Re-initialize exact state at t=0 after kernel warmup for clean trajectory & timing.
            state_0 = model.state()
            _sync_initial_mjc_qpos(
                model, state_0, mjc_view, mjc_sub, mapping, qpos_start, solver
            )
            acc = NewtonAccessor(_SimContext(mj_leg, mjc_sub, mapping, 1, frame_dt))

            min_foot_z = float("inf")
            max_pelvis_z = float("-inf")
            peak_pf = 0.0
            peak_grf = 0.0
            wp.synchronize()
            t0 = time.perf_counter()
            for frame_i in range(num_frames):
                t = frame_i * frame_dt
                control.mujoco.ctrl.assign(_leg_ctrl_at(t)[mapping.conv_to_src_ctrl])
                state_0.clear_forces()
                cp.collide(state_0, contacts)
                solver.step(state_0, state_0, control, contacts, frame_dt)
                imp, _pos, _cid = mpm_sub.collect_collider_impulses(state_0)
                grf_n = 0.0
                if imp.shape[0] > 0:
                    grf_n = float(np.linalg.norm(imp.numpy().sum(axis=0)) / frame_dt)
                xpos = mjc_sub.mjw_data.xpos.numpy()[0, mapping.src_to_conv_body]
                foot_z = float(min(xpos[calcn_r_id, 2], xpos[toes_r_id, 2]))
                pel_z = float(xpos[pelvis_id, 2])
                pf_f = float(np.sum(-acc.muscle_force()[0, pf_idx]))
                min_foot_z = min(min_foot_z, foot_z)
                max_pelvis_z = max(max_pelvis_z, pel_z)
                peak_pf = max(peak_pf, pf_f)
                peak_grf = max(peak_grf, grf_n)
                time_s.append(round((frame_i + 1) * frame_dt, 4))
                calcn_z_traj.append(foot_z)
                pelvis_z_traj.append(pel_z)
                pf_force_traj.append(pf_f)
                mpm_grf_traj.append(grf_n)
            wp.synchronize()
            elapsed = max(time.perf_counter() - t0, 1.0e-9)

            pq_end = state_0.particle_q.numpy().copy()
            xpos_end = mjc_sub.mjw_data.xpos.numpy()[0, mapping.src_to_conv_body]
            chains = {
                lname: np.array(
                    [xpos_end[mj_leg.body(b).id] for b in bnames], dtype=np.float32
                )
                for lname, bnames in leg_body_groups.items()
            }
            fx, fy = xpos_end[calcn_r_id, 0], xpos_end[calcn_r_id, 1]
            near_foot = (np.abs(pq_end[:, 0] - fx) < 0.14) & (
                np.abs(pq_end[:, 1] - fy) < 0.18
            )
            rim_z = (
                float(np.percentile(pq_end[near_foot, 2], 98))
                if np.any(near_foot)
                else 0.0
            )
            conditions.append(
                LegGranularCondition(
                    label=label,
                    friction=float(friction),
                    youngs_modulus_pa=float(youngs_pa),
                    num_particles=int(pq_end.shape[0]),
                    min_foot_z_m=min_foot_z,
                    sand_rim_z_m=rim_z,
                    max_pelvis_z_m=max_pelvis_z,
                    end_pelvis_z_m=float(xpos_end[pelvis_id, 2]),
                    peak_plantarflexor_force_n=peak_pf,
                    peak_mpm_grf_n=peak_grf,
                    coupled_frames_per_s=float(num_frames / elapsed),
                    time_s=time_s,
                    calcn_r_z_traj=calcn_z_traj,
                    pelvis_z_traj=pelvis_z_traj,
                    plantarflexor_force_traj=pf_force_traj,
                    mpm_grf_traj=mpm_grf_traj,
                    sand_particles_final=pq_end,
                    leg_chains_final=chains,
                )
            )

    return LegGranularSandResult(
        env_id=env_id,
        num_muscles=int(mj_leg.nu),
        frame_dt=float(frame_dt),
        substeps_per_frame=int(substeps_per_frame),
        num_frames=int(num_frames),
        conditions=tuple(conditions),
    )


def run_closed_loop_sand_walk_showcase(
    *,
    num_steps: int = 120,
    voxel_size: float = 0.035,
    device: str = "cuda:0",
) -> ClosedLoopSandWalkResult:
    """Transfer published ``myoLegDirectionalForward-v0`` RL policy onto MPM granular sand."""
    from myosuite.utils.checkpoint_utils import find_checkpoint, load_policy

    env_id = "myoLegDirectionalForward-v0"
    env = make_env(env_id)
    ckpt = find_checkpoint(env_id)
    if ckpt is None:
        env.close()
        raise FileNotFoundError(f"No baseline checkpoint found for {env_id!r}")
    policy = load_policy(env, ckpt, strict=True)
    obs, _ = env.reset(seed=0)
    u = env.unwrapped
    qpos0 = u.data.qpos.copy()
    ctrl_dt = float(u._ctrl_dt)

    # 1. Exact Rigid-Ground reference rollout on the registered task contract.
    time_s: list[float] = []
    rigid_fwd_traj: list[float] = []
    rigid_z_traj: list[float] = []
    pelvis_id_cpu = u.model.body("pelvis").id
    y0_rigid = float(u.data.xpos[pelvis_id_cpu, 1])
    for step_i in range(num_steps):
        act = policy(obs)
        obs, _rwd, _term, _trunc, _info = env.step(act)
        time_s.append(round((step_i + 1) * ctrl_dt, 4))
        rigid_fwd_traj.append(float(-(u.data.xpos[pelvis_id_cpu, 1] - y0_rigid)))
        rigid_z_traj.append(float(u.data.xpos[pelvis_id_cpu, 2]))

    # 2. Zero-shot Coupled MPM Granular Sand rollout under the identical neural policy.
    env.reset(seed=0)
    xml_path, _ = resolve_env_xml(env_id)
    raw_xml = Path(xml_path).read_text(encoding="utf-8")
    mj_leg, prepped_xml = _prepare_mpm_compatible_leg_xml(raw_xml, remove_floor=True)

    builder = newton.ModelBuilder()
    builder.default_shape_cfg.mu = 0.85
    SolverMuJoCo.register_custom_attributes(builder)
    SolverImplicitMPM.register_custom_attributes(builder)
    rigid_start = builder.body_count
    builder.add_mjcf(
        prepped_xml, ctrl_direct=True, parse_sites=True, enable_self_collisions=False
    )
    rigid_end = builder.body_count

    builder.add_shape_plane(
        body=-1,
        xform=wp.transform(p=wp.vec3(0.0, 0.0, -0.15), q=wp.quat_identity()),
        width=0.0,
        length=0.0,
    )
    bed_lo = np.array([-0.55, -0.95, -0.15])
    bed_hi = np.array([0.55, 0.45, -0.012])
    bed_res = np.array(np.ceil(2.3 * (bed_hi - bed_lo) / voxel_size), dtype=int)
    cs = (bed_hi - bed_lo) / bed_res
    r = float(np.max(cs) * 0.5)
    builder.add_particle_grid(
        pos=wp.vec3(bed_lo),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=int(bed_res[0]) + 1,
        dim_y=int(bed_res[1]) + 1,
        dim_z=int(bed_res[2]) + 1,
        cell_x=float(cs[0]),
        cell_y=float(cs[1]),
        cell_z=float(cs[2]),
        mass=float(np.prod(cs) * 1800.0),
        jitter=1.5 * r,
        radius_mean=r,
        custom_attributes={
            "mpm:friction": 0.78,
            "mpm:young_modulus": 6.0e6,
            "mpm:poisson_ratio": 0.30,
        },
    )
    model = builder.finalize(device=device)
    patch_coupled_tendon_sentinels(model)
    st_np = model.shape_type.numpy()
    if np.any(st_np == int(newton.GeoType.ELLIPSOID)):
        st_np[st_np == int(newton.GeoType.ELLIPSOID)] = int(newton.GeoType.BOX)
        model.shape_type.assign(st_np)

    mpm_cfg = SolverImplicitMPM.Config()
    mpm_cfg.voxel_size = float(voxel_size)
    mpm_cfg.grid_type = "fixed"
    mpm_cfg.grid_padding = 30
    mpm_cfg.max_active_cell_count = 1 << 16
    mpm_cfg.strain_basis = "P0"
    mpm_cfg.max_iterations = 35
    mpm_cfg.critical_fraction = 0.0

    rb = list(range(rigid_start, rigid_end))
    solver = SolverCoupledProxy(
        model=model,
        entries=[
            SolverCoupledProxy.Entry(
                name="mjc",
                solver=lambda v: SolverMuJoCo(
                    model=v,
                    use_mujoco_contacts=True,
                    integrator="euler",
                    solver="newton",
                    iterations=25,
                    ls_iterations=25,
                    njmax=1024,
                    nconmax=1024,
                ),
                bodies=rb,
                joints=list(range(model.joint_count)),
                shapes=list(range(model.shape_count)),
                substeps=int(u.frame_skip),
            ),
            SolverCoupledProxy.Entry(
                name="mpm",
                solver=lambda v: SolverImplicitMPM(model=v, config=mpm_cfg),
                particles=list(range(model.particle_count)),
                in_place=True,
            ),
        ],
        coupling=SolverCoupledProxy.Config(
            proxies=[
                SolverCoupledProxy.Proxy(
                    source="mjc",
                    destination="mpm",
                    bodies=rb,
                    mass_scale=1.0,
                    mode="lagged",
                    collision_pipeline=lambda _m: None,
                )
            ],
            iterations=1,
        ),
    )
    mjc_sub = solver.solver("mjc")
    mjc_view = solver.view("mjc")
    mapping = IndexMapping.build(mj_leg, mjc_view, mjc_sub)
    state_0 = model.state()
    _sync_initial_mjc_qpos(model, state_0, mjc_view, mjc_sub, mapping, qpos0, solver)
    contacts = newton.Contacts(0, 0, device=device)
    control = model.control()
    acc = NewtonAccessor(_SimContext(mj_leg, mjc_sub, mapping, 1, ctrl_dt))

    pelvis_id_mjc = mj_leg.body("pelvis").id
    xpos_init = mjc_sub.mjw_data.xpos.numpy()[0, mapping.src_to_conv_body]
    y0_sand = float(xpos_init[pelvis_id_mjc, 1])

    sand_fwd_traj: list[float] = []
    sand_z_traj: list[float] = []
    for step_i in range(num_steps):
        u.data.qpos[:] = acc.joint_pos()[0]
        u.data.qvel[:] = acc.joint_vel()[0]
        u.data.act[:] = acc.muscle_act()[0]
        u.data.time = float(step_i) * ctrl_dt
        mujoco.mj_forward(u.model, u.data)
        obs_sand = u._obs_dict_to_vec(u._get_obs_dict(u._accessor)).astype(np.float32)
        act_sand = policy(obs_sand)
        if float(env.action_space.low[0]) < 0.0:
            ctrl = muscle_normalize_action(acc, act_sand).astype(np.float32)
        else:
            ctrl = np.clip(act_sand, 0.0, 1.0).astype(np.float32)
        u.data.ctrl[:] = ctrl
        u._task_state["last_action"] = ctrl.copy()
        control.mujoco.ctrl.assign(ctrl[mapping.conv_to_src_ctrl])
        state_0.clear_forces()
        solver.step(state_0, state_0, control, contacts, ctrl_dt)
        xpos_cur = mjc_sub.mjw_data.xpos.numpy()[0, mapping.src_to_conv_body]
        sand_fwd_traj.append(float(-(xpos_cur[pelvis_id_mjc, 1] - y0_sand)))
        sand_z_traj.append(float(xpos_cur[pelvis_id_mjc, 2]))

    pq_end = state_0.particle_q.numpy().copy()
    env.close()

    return ClosedLoopSandWalkResult(
        env_id=env_id,
        checkpoint_name=ckpt.name,
        num_steps=int(num_steps),
        ctrl_dt=ctrl_dt,
        num_sand_particles=int(pq_end.shape[0]),
        rigid_forward_dist_m=float(rigid_fwd_traj[-1]),
        sand_forward_dist_m=float(sand_fwd_traj[-1]),
        rigid_end_pelvis_z_m=float(rigid_z_traj[-1]),
        sand_end_pelvis_z_m=float(sand_z_traj[-1]),
        min_sand_z_m=float(pq_end[:, 2].min()),
        max_sand_z_m=float(pq_end[:, 2].max()),
        time_s=time_s,
        rigid_forward_traj=rigid_fwd_traj,
        sand_forward_traj=sand_fwd_traj,
        rigid_pelvis_z_traj=rigid_z_traj,
        sand_pelvis_z_traj=sand_z_traj,
        sand_particles_final=pq_end,
    )


def _boundary_faces_with_values(
    tet_idx: np.ndarray, tet_values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    face_patterns = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    face_map: dict[tuple[int, int, int], list[tuple[np.ndarray, float]]] = {}
    for t_i, tet in enumerate(tet_idx):
        val = float(tet_values[t_i])
        for i0, i1, i2 in face_patterns:
            tri = np.array([tet[i0], tet[i1], tet[i2]], dtype=np.int32)
            key = tuple(sorted(int(x) for x in tri))
            face_map.setdefault(key, []).append((tri, val))
    tris: list[np.ndarray] = []
    vals: list[float] = []
    for entries in face_map.values():
        if len(entries) == 1:
            tris.append(entries[0][0])
            vals.append(entries[0][1])
    return np.array(tris, dtype=np.int32), np.array(vals, dtype=np.float32)


def render_showcase_figures(
    hand_res: HandSoftObjectResult,
    leg_res: LegGranularSandResult,
    walk_res: ClosedLoopSandWalkResult | None,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Render publication-grade multi-panel PNG figures for the coupled showcases."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.3,
            "figure.facecolor": "white",
        }
    )

    # --- Figure 1: MyoHand (39 Hill muscles) + SolverVBD Neo-Hookean Soft Object ---
    fig1 = plt.figure(figsize=(14.8, 9.2), constrained_layout=True)
    gs1 = fig1.add_gridspec(2, 2, width_ratios=[1.12, 1.0])
    fig1.suptitle(
        "Showcase A: Two-Way Coupled MyoHand (39 Hill Muscles) + SolverVBD Neo-Hookean Soft-Tissue Grasp",
        fontsize=12.5,
        fontweight="bold",
    )

    ax1a = fig1.add_subplot(gs1[0, 0], projection="3d")
    soft_c = hand_res.conditions[0]
    stiff_c = hand_res.conditions[-1]
    tris_soft, vals_soft = _boundary_faces_with_values(
        soft_c.tet_indices, soft_c.tet_vol_ratios
    )
    offset = soft_c.particles_final.mean(axis=0)
    verts_mm = (soft_c.particles_final - offset) * 1000.0
    poly_verts = verts_mm[tris_soft]
    cmap = plt.cm.plasma
    norm = plt.Normalize(vmin=0.35, vmax=1.05)
    poly = Poly3DCollection(
        poly_verts,
        facecolors=cmap(norm(vals_soft)),
        edgecolors="#222222",
        linewidths=0.35,
        alpha=0.88,
    )
    ax1a.add_collection3d(poly)

    finger_colors = {
        "thumb": "#0072B2",
        "index": "#009E73",
        "middle": "#D55E00",
        "ring": "#CC79A7",
        "little": "#56B4E9",
    }
    for fname, chain in soft_c.finger_chains_final.items():
        pts_mm = (chain - offset) * 1000.0
        ax1a.plot(
            pts_mm[:, 0],
            pts_mm[:, 1],
            pts_mm[:, 2],
            "-o",
            color=finger_colors[fname],
            lw=2.4,
            ms=4.5,
            label=f"{fname} (45 kPa)",
        )
    for fname, chain in stiff_c.finger_chains_final.items():
        pts_mm = (chain - offset) * 1000.0
        ax1a.plot(
            pts_mm[:, 0],
            pts_mm[:, 1],
            pts_mm[:, 2],
            "--",
            color=finger_colors[fname],
            lw=1.3,
            alpha=0.65,
        )
    ax1a.set_xlabel("X (mm)", labelpad=4)
    ax1a.set_ylabel("Y (mm)", labelpad=4)
    ax1a.set_zlabel("Z (mm)", labelpad=4)
    ax1a.set_xlim(-55, 55)
    ax1a.set_ylim(-50, 60)
    ax1a.set_zlim(-45, 45)
    ax1a.view_init(elev=24, azim=-48)
    ax1a.set_title(
        "A. Deformed VBD Mesh (45 kPa) & Phalanges (Solid=45, Dashed=600 kPa)"
    )
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar1 = fig1.colorbar(sm, ax=ax1a, shrink=0.65, pad=0.06)
    cbar1.set_label("Tet Volume Ratio J = V / V0")

    palette = ["#D55E00", "#009E73", "#0072B2"]
    labels_pretty = {
        "soft_45kPa": "Soft Gel (E = 45 kPa)",
        "putty_140kPa": "Therapy Putty (E = 140 kPa)",
        "stiff_600kPa": "Stiff Elastomer (E = 600 kPa)",
    }

    ax1b = fig1.add_subplot(gs1[0, 1])
    for idx, cond in enumerate(hand_res.conditions):
        lbl = labels_pretty.get(cond.label, cond.label)
        col = palette[idx % len(palette)]
        ax1b.plot(
            cond.time_s,
            cond.mean_tet_vol_ratio_traj,
            "-",
            color=col,
            lw=2.3,
            label=f"{lbl} (mean J)",
        )
        ax1b.plot(
            cond.time_s,
            cond.p10_tet_vol_ratio_traj,
            ":",
            color=col,
            lw=1.8,
            label=f"{lbl} (P10 core J)",
        )
    ax1b.axhline(1.0, color="#666666", ls="--", lw=0.9)
    ax1b.set_xlabel("Simulation Time (s)")
    ax1b.set_ylabel("Tetrahedral Volume Ratio J = V(t) / V0")
    ax1b.set_title("B. Volumetric Neo-Hookean Compression Under Matched Drive")
    ax1b.grid(True, alpha=0.3)
    ax1b.legend(loc="lower left", ncol=1)

    ax1c = fig1.add_subplot(gs1[1, 0])
    for idx, cond in enumerate(hand_res.conditions):
        lbl = labels_pretty.get(cond.label, cond.label)
        col = palette[idx % len(palette)]
        ax1c.plot(
            cond.time_s,
            np.degrees(cond.mean_flex_qpos_traj),
            "-",
            color=col,
            lw=2.4,
            label=f"{lbl} -> {np.degrees(cond.mean_flex_qpos_rad):.1f} deg",
        )
    ax1c.set_xlabel("Simulation Time (s)")
    ax1c.set_ylabel("Mean Finger Flexion Angle (deg)")
    ax1c.set_title("C. Two-Way VBD -> MuJoCo Reaction Forces Arrest Finger Flexion")
    ax1c.grid(True, alpha=0.3)
    ax1c.legend(loc="lower right")

    ax1d = fig1.add_subplot(gs1[1, 1])
    for idx, cond in enumerate(hand_res.conditions):
        lbl = labels_pretty.get(cond.label, cond.label)
        col = palette[idx % len(palette)]
        ax1d.plot(
            cond.time_s,
            cond.sum_flexor_tension_traj,
            "-",
            color=col,
            lw=2.4,
            label=f"{lbl} -> {cond.sum_flexor_tension_n:.1f} N (L={cond.mean_flexor_length_m * 100:.2f} cm)",
        )
    ax1d.set_xlabel("Simulation Time (s)")
    ax1d.set_ylabel("Active Flexor Muscle Tension Sum (N)")
    ax1d.set_title("D. Emergent Hill Force-Length Coupling (Matched u = 0.95)")
    ax1d.grid(True, alpha=0.3)
    ax1d.legend(loc="lower right")

    hand_fig_path = out_dir / "newton_showcase_hand_vbd.png"
    fig1.savefig(hand_fig_path, dpi=240)
    plt.close(fig1)

    # --- Figure 2: MyoLeg (80 Hill muscles) + SolverImplicitMPM Granular Sand ---
    fig2 = plt.figure(figsize=(14.5, 9.2), constrained_layout=True)
    gs2 = fig2.add_gridspec(2, 2, width_ratios=[1.1, 1.0])
    fig2.suptitle(
        "Showcase B: Two-Way Coupled MyoLeg (80 Hill Muscles) + SolverImplicitMPM Continuum Granular Sand",
        fontsize=13,
        fontweight="bold",
    )

    ax2a = fig2.add_subplot(gs2[0, 0])
    loose_cond = next(
        (c for c in leg_res.conditions if "loose" in c.label), leg_res.conditions[-1]
    )
    if loose_cond.sand_particles_final is not None:
        pq = loose_cond.sand_particles_final
        nx_bins, ny_bins = 48, 52
        x_edges = np.linspace(-0.38, 0.38, nx_bins + 1)
        y_edges = np.linspace(-0.28, 0.52, ny_bins + 1)
        surf_cm = np.zeros((ny_bins, nx_bins), dtype=np.float32)
        ix = np.clip(np.digitize(pq[:, 0], x_edges) - 1, 0, nx_bins - 1)
        iy = np.clip(np.digitize(pq[:, 1], y_edges) - 1, 0, ny_bins - 1)
        flat = iy * nx_bins + ix
        max_z = np.full(nx_bins * ny_bins, -0.16, dtype=np.float32)
        np.maximum.at(max_z, flat, pq[:, 2].astype(np.float32))
        surf_cm = max_z.reshape(ny_bins, nx_bins) * 100.0
        im = ax2a.imshow(
            surf_cm,
            origin="lower",
            extent=[
                x_edges[0] * 100,
                x_edges[-1] * 100,
                y_edges[0] * 100,
                y_edges[-1] * 100,
            ],
            cmap="RdBu_r",
            vmin=-10.0,
            vmax=4.0,
            aspect="auto",
        )
        cbar2 = fig2.colorbar(im, ax=ax2a, pad=0.02)
        cbar2.set_label("Sand Surface Height z (cm)")
        for lname, lcol in (("right_leg", "#111111"), ("left_leg", "#225588")):
            foot_pts = loose_cond.leg_chains_final[lname][-3:, :2] * 100.0
            ax2a.plot(
                foot_pts[:, 0],
                foot_pts[:, 1],
                "-o",
                color=lcol,
                lw=2.8,
                ms=6,
                label=f"{lname.replace('_', ' ')} (talus-calcn-toes)",
            )
        ax2a.legend(loc="upper left")
    ax2a.set_xlabel("Lateral X (cm)")
    ax2a.set_ylabel("Anterior-Posterior Y (cm)")
    ax2a.set_title("A. 3D Continuum Sand Crater & Displaced Rim (60,928 MPM Particles)")

    sub_colors = {
        "rigid_ground": "#111111",
        "packed_sand_mpm": "#0072B2",
        "loose_sand_mpm": "#D55E00",
    }
    sub_names = {
        "rigid_ground": "Rigid Ground (z = 0 cm)",
        "packed_sand_mpm": "Packed Sand MPM (mu=0.85, E=8 MPa)",
        "loose_sand_mpm": "Loose Dry Sand MPM (mu=0.48, E=1.5 MPa)",
    }

    ax2b = fig2.add_subplot(gs2[0, 1])
    for cond in leg_res.conditions:
        ax2b.plot(
            cond.time_s,
            np.array(cond.calcn_r_z_traj) * 100.0,
            "-",
            color=sub_colors.get(cond.label, "#333333"),
            lw=2.4,
            label=f"{sub_names.get(cond.label, cond.label)} (min={cond.min_foot_z_m * 100:.1f} cm)",
        )
    ax2b.axhline(
        0.0, color="#666666", ls="--", lw=1.0, label="Initial Sand / Ground Surface"
    )
    ax2b.set_xlabel("Simulation Time (s)")
    ax2b.set_ylabel("Lowest Right-Foot Body z (cm)")
    ax2b.set_title("B. Two-Way Foot Sinkage Under 80-Muscle Plantarflexor Push-Off")
    ax2b.grid(True, alpha=0.3)
    ax2b.legend(loc="lower left")

    ax2c = fig2.add_subplot(gs2[1, 0])
    for cond in leg_res.conditions:
        ax2c.plot(
            cond.time_s,
            np.array(cond.pelvis_z_traj) * 100.0,
            "-",
            color=sub_colors.get(cond.label, "#333333"),
            lw=2.4,
            label=f"{sub_names.get(cond.label, cond.label)} (apex={cond.max_pelvis_z_m * 100:.1f} cm)",
        )
    ax2c.set_xlabel("Simulation Time (s)")
    ax2c.set_ylabel("Pelvis Height z (cm)")
    ax2c.set_title(
        "C. Push-Off Propulsion Loss From Plastic Granular Energy Dissipation"
    )
    ax2c.grid(True, alpha=0.3)
    ax2c.legend(loc="upper left")

    ax2d = fig2.add_subplot(gs2[1, 1])
    if walk_res is not None:
        ax2d.plot(
            walk_res.time_s,
            walk_res.rigid_forward_traj,
            "-",
            color="#111111",
            lw=2.5,
            label=f"Rigid Ground -> {walk_res.rigid_forward_dist_m:.2f} m (pelvis z={walk_res.rigid_end_pelvis_z_m:.2f} m)",
        )
        ax2d.plot(
            walk_res.time_s,
            walk_res.sand_forward_traj,
            "-",
            color="#D55E00",
            lw=2.5,
            label=f"MPM Sand ({walk_res.num_sand_particles:,} pts) -> {walk_res.sand_forward_dist_m:.2f} m (z={walk_res.sand_end_pelvis_z_m:.2f} m)",
        )
        ax2d_twin = ax2d.twinx()
        ax2d_twin.plot(
            walk_res.time_s,
            walk_res.rigid_pelvis_z_traj,
            "--",
            color="#555555",
            lw=1.5,
            alpha=0.8,
        )
        ax2d_twin.plot(
            walk_res.time_s,
            walk_res.sand_pelvis_z_traj,
            "--",
            color="#E69F00",
            lw=1.5,
            alpha=0.85,
        )
        ax2d_twin.set_ylabel("Pelvis Vertical Height z (m, dashed)")
        ax2d.set_xlabel("Closed-Loop Control Time (s)")
        ax2d.set_ylabel("Forward Progression -y (m, solid)")
        ax2d.set_title(
            "D. Zero-Shot RL Walking Policy (myoLegDirectionalForward-v0) on Sand"
        )
        ax2d.grid(True, alpha=0.3)
        ax2d.legend(loc="upper left")
    else:
        for cond in leg_res.conditions:
            if cond.num_particles > 0:
                ax2d.plot(
                    cond.time_s,
                    np.array(cond.mpm_grf_traj) / 1000.0,
                    "-",
                    color=sub_colors.get(cond.label, "#333333"),
                    lw=2.4,
                    label=f"{sub_names.get(cond.label, cond.label)} (peak={cond.peak_mpm_grf_n / 1000:.2f} kN)",
                )
        ax2d.set_xlabel("Simulation Time (s)")
        ax2d.set_ylabel("MPM Ground-Reaction Force (kN)")
        ax2d.set_title("D. Two-Way Continuum MPM Collider Ground-Reaction Forces")
        ax2d.grid(True, alpha=0.3)
        ax2d.legend(loc="upper right")

    leg_fig_path = out_dir / "newton_showcase_leg_mpm.png"
    fig2.savefig(leg_fig_path, dpi=240)
    plt.close(fig2)

    return hand_fig_path, leg_fig_path


def _quat_from_z_axis(z_dir: np.ndarray) -> wp.quat:
    z = z_dir / np.linalg.norm(z_dir)
    ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    x = np.cross(ref, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    rot_mat = np.column_stack([x, y, z])
    q_mj = np.zeros(4)
    mujoco.mju_mat2Quat(q_mj, rot_mat.ravel())
    return wp.quat(float(q_mj[1]), float(q_mj[2]), float(q_mj[3]), float(q_mj[0]))


def run_hand_tactile_grasp_showcase(
    *,
    object_stiffnesses_pa_per_m: Sequence[tuple[str, float]] = (
        ("compliant_handle_1e8", 1.0e8),
        ("rigid_handle_4e8", 4.0e8),
    ),
    activation_levels: Sequence[float] = (0.0, 0.25, 0.50, 0.75, 1.0),
    substeps_per_level: int = 70,
    substep_dt: float = 0.002,
    taxel_grid_shape: tuple[int, int] = (15, 15),
    batch_world_counts: Sequence[int] = (1, 16, 64, 256),
    device: str = "cuda:0",
) -> HandTactileGraspResult:
    """Measure GPU hydroelastic fingertip tactile sensing (``SensorTactile``) on 39-muscle ``MyoHand``."""
    env_id = "myoHandObjHoldFixed-v0"
    env = make_env(env_id)
    env.reset(seed=0)
    qpos_init = env.unwrapped.data.qpos.copy()
    env.close()

    xml_path, _ = resolve_env_xml(env_id)
    raw_xml = Path(xml_path).read_text(encoding="utf-8")
    root = ET.fromstring(raw_xml)
    wb = root.find("worldbody")
    if wb is not None:
        for b in list(wb.findall("body")):
            if b.attrib.get("name") in ("object", "goal"):
                wb.remove(b)
    for tag in ("sensor", "contact", "tendon", "equality"):
        for elem in list(root.findall(tag)):
            for child in list(elem):
                if "object" in ET.tostring(child, encoding="unicode"):
                    elem.remove(child)

    clean_xml = ET.tostring(root, encoding="unicode")
    mj_hand = mujoco.MjModel.from_xml_string(clean_xml)
    prepped_xml = prepare_scene_xml(clean_xml, mj_hand)

    act_names = [mj_hand.actuator(i).name for i in range(mj_hand.nu)]
    ctrl_src = np.zeros(mj_hand.nu, dtype=np.float32)
    for i, nm in enumerate(act_names):
        if any(nm.startswith(p) for p in ("FDS", "FDP", "FPL", "OP")):
            ctrl_src[i] = 0.90
        elif nm in ("ECRL", "ECRB", "FCR", "FCU", "PT"):
            ctrl_src[i] = 0.30
    flex_act_idx = [
        i
        for i, nm in enumerate(act_names)
        if any(nm.startswith(p) for p in ("FDS", "FDP", "FPL"))
    ]

    # Align fingertip pads to the palmar contact normals at mid-grasp.
    d_mid = mujoco.MjData(mj_hand)
    d_mid.qpos[:] = qpos_init[: mj_hand.nq]
    d_mid.ctrl[:] = ctrl_src * 0.65
    for _ in range(105):
        mujoco.mj_step(mj_hand, d_mid)
    mc_id = mj_hand.body("thirdmc").id
    r_mc = d_mid.xmat[mc_id].reshape(3, 3)
    p_mc = d_mid.xpos[mc_id]

    bar_local = np.array([-0.004, -0.036, -0.045])
    bar_radius = 0.022
    bar_half_len = 0.040
    q_cyl = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), float(np.pi / 2.0))

    pad_kh = 1.0e8
    pad_half = (0.0075, 0.010, 0.005)
    pad_cfg = newton.ModelBuilder.ShapeConfig(
        is_hydroelastic=True,
        kh=pad_kh,
        gap=0.0,
        margin=0.0,
        density=0.0,
        mu=1.0,
        sdf_target_voxel_size=0.0008,
        sdf_narrow_band_range=(-0.006, 0.006),
    )
    digit_specs = (
        ("thumb", "distal_thumb", np.array([0.005, -0.009, -0.0035])),
        ("index", "distph2", np.array([0.001, -0.008, 0.0])),
        ("middle", "distph3", np.array([0.0013, -0.009, -0.002])),
        ("ring", "distph4", np.array([0.0, -0.01, -0.002])),
        ("little", "distph5", np.array([-0.0002, -0.009, -0.002])),
    )
    digit_names = tuple(d[0] for d in digit_specs)

    nx, ny = taxel_grid_shape
    xs = np.linspace(-pad_half[0] * 0.85, pad_half[0] * 0.85, nx)
    ys = np.linspace(-pad_half[1] * 0.85, pad_half[1] * 0.85, ny)
    dx_mm = float((xs[1] - xs[0]) * 1000.0) if nx > 1 else 1.0
    dy_mm = float((ys[1] - ys[0]) * 1000.0) if ny > 1 else 1.0
    taxel_area_mm2 = dx_mm * dy_mm
    gx_t, gy_t = np.meshgrid(xs, ys, indexing="ij")
    taxel_pts = np.column_stack(
        [gx_t.ravel(), gy_t.ravel(), np.full(gx_t.size, pad_half[2])]
    )
    taxel_nrm = np.tile([0.0, 0.0, 1.0], (len(taxel_pts), 1))

    def _build_template(obj_kh: float) -> tuple[newton.ModelBuilder, list[str]]:
        obj_cfg = newton.ModelBuilder.ShapeConfig(
            is_hydroelastic=True,
            kh=float(obj_kh),
            gap=0.0,
            margin=0.0,
            density=0.0,
            mu=1.0,
            sdf_target_voxel_size=0.0012,
            sdf_narrow_band_range=(-0.008, 0.008),
        )
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.default_shape_cfg.gap = 0.0
        builder.add_mjcf(
            prepped_xml,
            ignore_names=["floor"],
            ctrl_direct=True,
            parse_sites=True,
            enable_self_collisions=True,
        )
        nb_mc = next(
            i for i, lbl in enumerate(builder.body_label) if lbl.endswith("/thirdmc")
        )
        builder.add_shape_cylinder(
            nb_mc,
            xform=wp.transform(tuple(float(v) for v in bar_local), q_cyl),
            radius=bar_radius,
            half_height=bar_half_len,
            cfg=obj_cfg,
            label="grip_dynamometer",
        )
        pad_labels: list[str] = []
        for dname, bname, cap_pos in digit_specs:
            bid_mj = mj_hand.body(bname).id
            pos_w = d_mid.xpos[bid_mj]
            r_w = d_mid.xmat[bid_mj].reshape(3, 3)
            rel_mc = r_mc.T @ (pos_w - p_mc)
            axis_pt_mc = np.array(
                [
                    np.clip(
                        rel_mc[0],
                        bar_local[0] - bar_half_len,
                        bar_local[0] + bar_half_len,
                    ),
                    bar_local[1],
                    bar_local[2],
                ]
            )
            axis_pt_w = p_mc + r_mc @ axis_pt_mc
            dir_local = r_w.T @ (axis_pt_w - pos_w)
            dir_local /= np.linalg.norm(dir_local)
            q_pad = _quat_from_z_axis(dir_local)
            p_pad = cap_pos + 0.006 * dir_local
            nb = next(
                i
                for i, lbl in enumerate(builder.body_label)
                if lbl.endswith(f"/{bname}")
            )
            builder.add_shape_box(
                nb,
                xform=wp.transform(tuple(float(v) for v in p_pad), q_pad),
                hx=pad_half[0],
                hy=pad_half[1],
                hz=pad_half[2],
                cfg=pad_cfg,
                label=f"{dname}_pad",
            )
            pad_labels.append(f"{dname}_pad")
        return builder, pad_labels

    conditions: list[HandTactileCondition] = []
    for label, obj_kh in object_stiffnesses_pa_per_m:
        tmpl, pad_labels = _build_template(obj_kh)
        model = tmpl.finalize(device=device)
        pipeline = newton.CollisionPipeline(model)
        sensor = SensorTactile(
            model,
            pipeline,
            pad_labels,
            taxel_pts,
            taxel_nrm,
            counterpart_shapes="grip_dynamometer",
        )
        solver = SolverMuJoCo(
            model,
            integrator="euler",
            solver="newton",
            iterations=20,
            ls_iterations=20,
            njmax=1024,
            nconmax=1024,
        )
        solref_np = solver.mjw_model.geom_solref.numpy().copy()
        solref_np[:, :, 0] = 0.011
        solver.mjw_model.geom_solref.assign(solref_np)

        mapping = IndexMapping.build(mj_hand, model, solver)
        state_0, state_1 = model.state(), model.state()
        q_init = solver.mjw_data.qpos.numpy().copy()
        q_init[:, mapping.src_to_conv_qpos] = qpos_init[: mj_hand.nq]
        solver.mjw_data.qpos.assign(q_init)
        with solver._scoped_mujoco_warp_execution():
            mjwarp.fwd_position(solver.mjw_model, solver.mjw_data, factorize=False)
            mjwarp.fwd_velocity(solver.mjw_model, solver.mjw_data)
            mjwarp.fwd_actuation(solver.mjw_model, solver.mjw_data)
        solver._update_newton_state(model, state_0, solver.mjw_data, state_prev=state_0)
        model.joint_q.assign(state_0.joint_q)
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

        control = model.control()
        contacts = newton.Contacts(0, 0, device=device)
        acc = NewtonAccessor(_SimContext(mj_hand, solver, mapping, 1, substep_dt))

        tensions: list[float] = []
        peaks: dict[str, list[float]] = {d: [] for d in digit_names}
        hits: dict[str, list[int]] = {d: [] for d in digit_names}
        areas: dict[str, list[float]] = {d: [] for d in digit_names}
        final_maps: dict[str, np.ndarray] = {}

        for level in activation_levels:
            control.mujoco.ctrl.assign(
                (ctrl_src * float(level))[mapping.conv_to_src_ctrl]
            )
            for _ in range(substeps_per_level):
                state_0.clear_forces()
                solver.step(state_0, state_1, control, contacts, substep_dt)
                state_0, state_1 = state_1, state_0
            sensor.update(state_0)
            def_mm = sensor.deformation.numpy() * 1000.0
            stat = sensor.status.numpy()
            tensions.append(float(np.sum(-acc.muscle_force()[0, flex_act_idx])))
            for d_idx, dname in enumerate(digit_names):
                hit_mask = stat[d_idx] == SensorTactile.Status.HIT
                peaks[dname].append(float(def_mm[d_idx].max()))
                h_cnt = int(np.sum(hit_mask))
                hits[dname].append(h_cnt)
                areas[dname].append(round(h_cnt * taxel_area_mm2, 2))
                final_maps[dname] = def_mm[d_idx].reshape(nx, ny).copy()

        conditions.append(
            HandTactileCondition(
                label=label,
                pad_kh_pa_per_m=pad_kh,
                object_kh_pa_per_m=float(obj_kh),
                theoretical_pad_share=float(obj_kh / (pad_kh + obj_kh)),
                activation_levels=[float(x) for x in activation_levels],
                flexor_tension_n=tensions,
                per_digit_peak_mm=peaks,
                per_digit_hit_count=hits,
                per_digit_contact_area_mm2=areas,
                final_maps_mm=final_maps,
            )
        )

    batch_points: list[HandTactileBatchPoint] = []
    ref_kh = float(object_stiffnesses_pa_per_m[-1][1])
    taxels_per_hand = len(digit_names) * nx * ny
    for n_worlds in batch_world_counts:
        tmpl, _ = _build_template(ref_kh)
        b_rep = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(b_rep)
        b_rep.default_shape_cfg.gap = 0.0
        b_rep.replicate(tmpl, int(n_worlds), spacing=(0.6, 0.6, 0.0))
        m_rep = b_rep.finalize(device=device)
        pipe_rep = newton.CollisionPipeline(m_rep)
        sens_rep = SensorTactile(
            m_rep,
            pipe_rep,
            "*_pad",
            taxel_pts,
            taxel_nrm,
            counterpart_shapes="*grip_dynamometer",
        )
        sol_rep = SolverMuJoCo(
            m_rep,
            integrator="euler",
            solver="newton",
            iterations=20,
            ls_iterations=20,
            njmax=1024,
            nconmax=1024,
        )
        solref_np = sol_rep.mjw_model.geom_solref.numpy().copy()
        solref_np[:, :, 0] = 0.011
        sol_rep.mjw_model.geom_solref.assign(solref_np)

        map_rep = IndexMapping.build(mj_hand, m_rep, sol_rep)
        s0, s1 = m_rep.state(), m_rep.state()
        q_init = sol_rep.mjw_data.qpos.numpy().copy()
        q_init[:, map_rep.src_to_conv_qpos] = qpos_init[: mj_hand.nq]
        sol_rep.mjw_data.qpos.assign(q_init)
        with sol_rep._scoped_mujoco_warp_execution():
            mjwarp.fwd_position(sol_rep.mjw_model, sol_rep.mjw_data, factorize=False)
        sol_rep._update_newton_state(m_rep, s0, sol_rep.mjw_data, state_prev=s0)
        ctrl_rep = m_rep.control()
        ctrl_rep.mujoco.ctrl.assign(
            np.tile((ctrl_src * 0.85)[map_rep.conv_to_src_ctrl], int(n_worlds))
        )
        ct_rep = newton.Contacts(0, 0, device=device)

        for _ in range(80):
            s0.clear_forces()
            sol_rep.step(s0, s1, ctrl_rep, ct_rep, substep_dt)
            s0, s1 = s1, s0
        sens_rep.update(s0)

        # Capture three 10-substep (1 RL control step at 50 Hz) CUDA graphs:
        # bare physics, physics + 50 Hz RL tactile, and physics + 250 Hz dense tactile.
        with wp.ScopedDevice(m_rep.device), wp.ScopedCapture() as cap_phys:
            for _ in range(5):
                s0.clear_forces()
                sol_rep.step(s0, s1, ctrl_rep, ct_rep, substep_dt)
                s1.clear_forces()
                sol_rep.step(s1, s0, ctrl_rep, ct_rep, substep_dt)

        with wp.ScopedDevice(m_rep.device), wp.ScopedCapture() as cap_rl:
            for _ in range(5):
                s0.clear_forces()
                sol_rep.step(s0, s1, ctrl_rep, ct_rep, substep_dt)
                s1.clear_forces()
                sol_rep.step(s1, s0, ctrl_rep, ct_rep, substep_dt)
            sens_rep.update(s0)

        with wp.ScopedDevice(m_rep.device), wp.ScopedCapture() as cap_dense:
            for _ in range(5):
                s0.clear_forces()
                sol_rep.step(s0, s1, ctrl_rep, ct_rep, substep_dt)
                s1.clear_forces()
                sol_rep.step(s1, s0, ctrl_rep, ct_rep, substep_dt)
                sens_rep.update(s0)

        n_warmup = 10
        n_launches = max(40, 240 // max(1, int(n_worlds)))

        def _bench_graph(
            graph: Any,
            *,
            dev: Any = m_rep.device,
            warmup: int = n_warmup,
            launches: int = n_launches,
        ) -> float:
            for _ in range(warmup):
                with wp.ScopedDevice(dev):
                    wp.capture_launch(graph)
            wp.synchronize()
            t0 = time.perf_counter()
            for _ in range(launches):
                with wp.ScopedDevice(dev):
                    wp.capture_launch(graph)
            wp.synchronize()
            return time.perf_counter() - t0

        el_phys = _bench_graph(cap_phys.graph)
        el_rl = _bench_graph(cap_rl.graph)
        el_dense = _bench_graph(cap_dense.graph)

        total_env_substeps = n_launches * 10 * int(n_worlds)
        sps_phys = total_env_substeps / el_phys
        sps_rl = total_env_substeps / el_rl
        sps_dense = total_env_substeps / el_dense
        dense_m_taxels = (n_launches * 5 * int(n_worlds) * taxels_per_hand) / (
            el_dense * 1.0e6
        )
        batch_points.append(
            HandTactileBatchPoint(
                num_worlds=int(n_worlds),
                total_taxels=int(n_worlds) * taxels_per_hand,
                phys_only_env_substeps_per_s=round(sps_phys, 1),
                phys_plus_tactile_rl_50hz_env_substeps_per_s=round(sps_rl, 1),
                phys_plus_tactile_dense_250hz_env_substeps_per_s=round(sps_dense, 1),
                rl_50hz_overhead_pct=round((el_rl / el_phys - 1.0) * 100.0, 2),
                dense_250hz_overhead_pct=round((el_dense / el_phys - 1.0) * 100.0, 2),
                dense_250hz_million_taxels_per_s=round(dense_m_taxels, 2),
            )
        )

    return HandTactileGraspResult(
        env_id=env_id,
        num_muscles=mj_hand.nu,
        digits=digit_names,
        taxel_grid_shape=taxel_grid_shape,
        taxels_per_hand=taxels_per_hand,
        substep_dt=substep_dt,
        conditions=tuple(conditions),
        batch_scaling=tuple(batch_points),
    )


def render_hand_tactile_figure(
    tactile_res: HandTactileGraspResult,
    out_dir: Path,
) -> Path:
    """Render publication-quality figure for the ``MyoHand`` + ``SensorTactile`` showcase."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.titlesize": 13,
        }
    )

    fig = plt.figure(figsize=(14.5, 8.6), constrained_layout=True)
    outer = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.15])
    top_gs = outer[0].subgridspec(1, 5, wspace=0.18)
    bot_gs = outer[1].subgridspec(1, 2, wspace=0.22)
    fig.suptitle(
        "MyoSuite + Newton 1.9.0 Hydroelastic Fingertip Tactile Sensing: 39-Muscle MyoHand + SensorTactile (1,125 Taxels/Hand)",
        fontweight="bold",
    )

    rigid_cond = tactile_res.conditions[-1]
    vmax = max(
        0.5,
        max(float(m.max()) for m in rigid_cond.final_maps_mm.values()),
    )
    digit_order = ("index", "middle", "ring", "little", "thumb")
    im_ref = None
    for idx, dname in enumerate(digit_order):
        ax = fig.add_subplot(top_gs[0, idx])
        tmap = rigid_cond.final_maps_mm[dname]
        im_ref = ax.imshow(
            tmap.T,
            origin="lower",
            cmap="inferno",
            vmin=0.0,
            vmax=vmax,
            extent=[-6.4, 6.4, -8.5, 8.5],
            aspect="equal",
        )
        pk = rigid_cond.per_digit_peak_mm[dname][-1]
        area = rigid_cond.per_digit_contact_area_mm2[dname][-1]
        ax.set_title(f"{dname.title()}\npeak={pk:.2f} mm | {area:.0f} mm²")
        ax.set_xlabel("u (mm)")
        if idx == 0:
            ax.set_ylabel("v (mm)")
    if im_ref is not None:
        cbar = fig.colorbar(
            im_ref, ax=fig.axes[:5], location="right", shrink=0.88, pad=0.02
        )
        cbar.set_label("Normal Skin Deformation (mm)")

    ax_b = fig.add_subplot(bot_gs[0, 0])
    styles = {
        "compliant_handle_1e8": ("--", "s"),
        "rigid_handle_4e8": ("-", "o"),
    }
    digit_colors = {"index": "#0072B2", "middle": "#D55E00", "ring": "#009E73"}
    for cond in tactile_res.conditions:
        ls, mk = styles.get(cond.label, ("-", "o"))
        share_pct = round(cond.theoretical_pad_share * 100.0)
        for dname in ("index", "middle"):
            ax_b.plot(
                cond.flexor_tension_n,
                cond.per_digit_peak_mm[dname],
                linestyle=ls,
                marker=mk,
                lw=2.2,
                color=digit_colors[dname],
                label=f"{dname.title()} | kh_obj={cond.object_kh_pa_per_m:.0e} ({share_pct}% share)",
            )
    ax_b.set_xlabel("Sum of Hill Flexor Active Forces (N)")
    ax_b.set_ylabel("Peak Hydroelastic Skin Deformation (mm)")
    ax_b.set_title("B. Grip-Force Tactile Indentation & Hydroelastic Pressure Law")
    ax_b.grid(True, alpha=0.3)
    ax_b.legend(loc="upper left")

    ax_c = fig.add_subplot(bot_gs[0, 1])
    if tactile_res.batch_scaling:
        xs_w = np.arange(len(tactile_res.batch_scaling))
        w_bar = 0.26
        phys_k = [
            b.phys_only_env_substeps_per_s / 1000.0 for b in tactile_res.batch_scaling
        ]
        rl_k = [
            b.phys_plus_tactile_rl_50hz_env_substeps_per_s / 1000.0
            for b in tactile_res.batch_scaling
        ]
        dense_k = [
            b.phys_plus_tactile_dense_250hz_env_substeps_per_s / 1000.0
            for b in tactile_res.batch_scaling
        ]
        ax_c.bar(
            xs_w - w_bar,
            phys_k,
            width=w_bar,
            color="#4C72B0",
            label="SolverMuJoCo Only",
        )
        ax_c.bar(
            xs_w,
            rl_k,
            width=w_bar,
            color="#009E73",
            label="+ SensorTactile (50 Hz RL rate)",
        )
        ax_c.bar(
            xs_w + w_bar,
            dense_k,
            width=w_bar,
            color="#D55E00",
            label="+ SensorTactile (250 Hz dense)",
        )
        for i, b in enumerate(tactile_res.batch_scaling):
            ax_c.text(
                i,
                rl_k[i] + max(phys_k) * 0.045,
                f"{b.rl_50hz_overhead_pct:+.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#00664B",
                fontweight="bold",
            )
            ax_c.text(
                i + w_bar + 0.05,
                dense_k[i] + max(phys_k) * 0.015,
                f"{b.dense_250hz_million_taxels_per_s:.0f}M/s",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#993D00",
            )
        ax_c.set_ylim(0.0, max(phys_k) * 1.15)
        ax_c.set_xticks(xs_w)
        ax_c.set_xticklabels(
            [
                f"{b.num_worlds} envs\n({b.total_taxels // 1000}k taxels)"
                if b.total_taxels >= 10000
                else f"{b.num_worlds} envs\n({b.total_taxels} taxels)"
                for b in tactile_res.batch_scaling
            ]
        )
    ax_c.set_ylabel("CUDA-Graphed Throughput (k env-substeps/s)")
    ax_c.set_title("C. Batched GPU Scaling (1,125 Taxels/Hand; RTX 4070 Ti SUPER)")
    ax_c.grid(True, axis="y", alpha=0.3)
    ax_c.legend(loc="upper left")

    tactile_fig_path = out_dir / "newton_showcase_hand_tactile.png"
    fig.savefig(tactile_fig_path, dpi=240)
    plt.close(fig)
    return tactile_fig_path


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for coupled Newton + MyoSuite multi-physics showcases."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("newton_showcase_out"),
        help="Directory for rendered PNG figures and JSON metrics.",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--skip-walk-policy", action="store_true")
    parser.add_argument("--skip-tactile", action="store_true")
    parser.add_argument("--tactile-only", action="store_true")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "showcase_results.json"
    if args.tactile_only:
        tactile_res = run_hand_tactile_grasp_showcase(device=args.device)
        tactile_fig = render_hand_tactile_figure(tactile_res, args.out_dir)
        existing: dict[str, Any] = (
            json.loads(json_path.read_text(encoding="utf-8"))
            if json_path.exists()
            else {}
        )
        existing["hand_tactile_grasp"] = tactile_res.to_dict()
        existing.setdefault("figures", {})["hand_tactile_png"] = str(tactile_fig)
        json_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        print(f"Saved tactile showcase metrics to {json_path}")
        print(f"Saved tactile figure to {tactile_fig}")
        return

    hand_res = run_hand_soft_object_showcase(device=args.device)
    leg_res = run_leg_granular_sand_showcase(device=args.device)
    walk_res = (
        None
        if args.skip_walk_policy
        else run_closed_loop_sand_walk_showcase(device=args.device)
    )
    tactile_res = (
        None
        if args.skip_tactile
        else run_hand_tactile_grasp_showcase(device=args.device)
    )
    hand_fig, leg_fig = render_showcase_figures(
        hand_res, leg_res, walk_res, args.out_dir
    )

    payload: dict[str, Any] = {
        "hand_vbd_soft_object": hand_res.to_dict(),
        "leg_mpm_granular_sand": leg_res.to_dict(),
        "figures": {
            "hand_vbd_png": str(hand_fig),
            "leg_mpm_png": str(leg_fig),
        },
    }
    if walk_res is not None:
        payload["closed_loop_sand_walk"] = walk_res.to_dict()
    if tactile_res is not None:
        tactile_fig = render_hand_tactile_figure(tactile_res, args.out_dir)
        payload["hand_tactile_grasp"] = tactile_res.to_dict()
        payload["figures"]["hand_tactile_png"] = str(tactile_fig)

    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved showcase metrics to {json_path}")
    print(f"Saved figures to {hand_fig} and {leg_fig}")


if __name__ == "__main__":
    main()
