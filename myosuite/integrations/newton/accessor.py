# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Optional Newton ``SolverMuJoCo`` index mapping and ``EnvAccessor`` adapter.

.. warning::
   **Experimental adapter only.** CPU ``MyoGymnasiumEnv`` and GPU ``mjlab``
   are the only two supported MyoSuite backends. This module exposes only the
   ``EnvAccessor`` protocol adapter and index permutations without task logic.
"""

from __future__ import annotations

import importlib
import inspect
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import gymnasium as gym
import mujoco
import numpy as np

from myosuite.core.model_recipes import materialize_recipe_xml
from myosuite.core.protocols import EnvAccessor, PhysicsPath
from myosuite.utils.asset_path_resolver import resolve_model_xml_path


class _NewtonSimContext(Protocol):
    reference_model: mujoco.MjModel
    solver: Any
    mapping: IndexMapping
    num_envs: int
    ctrl_dt: float


def _match_ref_name(label: str, ref_map: dict[str, int]) -> int | None:
    """Match a Newton hierarchical or raw label against MuJoCo element names."""
    if not label:
        return None
    if label in ref_map:
        return ref_map[label]
    parts = label.split("/")
    for start in range(1, len(parts)):
        candidate = "/".join(parts[start:])
        if candidate in ref_map:
            return ref_map[candidate]
    return None


def _entry_point_defaults(entry_point: Any) -> dict[str, Any]:
    target = entry_point
    if isinstance(entry_point, str) and ":" in entry_point:
        mod_name, attr_name = entry_point.split(":", 1)
        target = getattr(importlib.import_module(mod_name), attr_name)
    if not callable(target):
        return {}
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return {}
    return {
        name: param.default
        for name, param in sig.parameters.items()
        if param.default is not inspect.Parameter.empty
    }


def resolve_env_xml(
    env_id_or_xml: str | Path, workdir: Path | None = None
) -> tuple[Path, dict[str, Any]]:
    """Resolve an MJCF path and timing metadata from an XML path or env ID."""
    candidate = Path(env_id_or_xml)
    if candidate.suffix.lower() == ".xml" or candidate.exists():
        return Path(resolve_model_xml_path(str(candidate))), {}

    import myosuite  # noqa: F401

    spec = gym.spec(str(env_id_or_xml))
    kwargs = dict(spec.kwargs)
    defaults = _entry_point_defaults(spec.entry_point)
    meta = {
        "frame_skip": int(kwargs.get("frame_skip", defaults.get("frame_skip", 10))),
        "normalize_act": bool(
            kwargs.get("normalize_act", defaults.get("normalize_act", True))
        ),
        "max_episode_steps": spec.max_episode_steps,
    }
    task_cfg = kwargs.get("task_config", defaults.get("task_config"))
    if task_cfg is not None:
        from myosuite.envs.modular_env import _build_model_from_task_model

        base_dir = workdir or (Path(tempfile.gettempdir()) / "myosuite_newton_xml")
        base_dir.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^\w.-]", "_", str(env_id_or_xml))
        _mj_model, mj_spec = _build_model_from_task_model(task_cfg.model)
        if callable(task_cfg.scene):
            mj_spec = task_cfg.scene(mj_spec)
        out_path = base_dir / f"{slug}.xml"
        out_path.write_text(mj_spec.to_xml(), encoding="utf-8")
        meta["frame_skip"] = int(task_cfg.backend.n_substeps)
        meta["normalize_act"] = False
        return out_path, meta
    recipe = kwargs.get("model_recipe", defaults.get("model_recipe"))
    if recipe is not None:
        base_dir = workdir or (Path(tempfile.gettempdir()) / "myosuite_newton_xml")
        base_dir.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^\w.-]", "_", str(env_id_or_xml))
        return (
            materialize_recipe_xml(
                recipe, base_dir / f"{slug}.xml", edit_fn=kwargs.get("edit_fn")
            ),
            meta,
        )
    if kwargs.get("edit_fn") is not None:
        raise ValueError(
            f"{env_id_or_xml!r} applies edit_fn to model_path and cannot be exported statically."
        )
    model_path = kwargs.get("model_path", defaults.get("model_path"))
    return Path(resolve_model_xml_path(model_path)), meta


@dataclass(frozen=True)
class IndexMapping:
    """Bidirectional index permutations between MuJoCo ``reference`` and ``solver.mj_model``."""

    conv_to_src_qpos: np.ndarray
    src_to_conv_qpos: np.ndarray
    conv_to_src_qvel: np.ndarray
    src_to_conv_qvel: np.ndarray
    conv_to_src_ctrl: np.ndarray
    src_to_conv_ctrl: np.ndarray
    conv_to_src_act: np.ndarray
    src_to_conv_act: np.ndarray
    src_to_conv_site: np.ndarray
    src_to_conv_body: np.ndarray
    src_to_conv_geom: np.ndarray
    src_to_conv_mocap: np.ndarray

    @classmethod
    def build(
        cls, reference: mujoco.MjModel, newton_model: Any, solver: Any
    ) -> IndexMapping:
        """Build exact index permutations between ``reference`` and ``solver.mj_model``."""
        converted = solver.mj_model
        named_bodies = {
            reference.body(r).name: r
            for r in range(1, reference.nbody)
            if reference.body(r).name
        }
        src_to_conv_body = np.zeros(reference.nbody, dtype=np.intp)
        conv_to_src_body = np.full(converted.nbody, -1, dtype=np.intp)
        conv_to_src_body[0] = 0
        body_map = solver.mjc_body_to_newton.numpy()[0]
        raw_body_labels = getattr(
            newton_model.mujoco,
            "raw_body_label",
            getattr(newton_model.mujoco, "body_label", None),
        )
        for conv_b in range(1, converted.nbody):
            nb = int(body_map[conv_b])
            if nb < 0:
                continue
            orig_b = None
            if raw_body_labels is not None and nb < len(raw_body_labels):
                orig_b = _match_ref_name(raw_body_labels[nb], named_bodies)
            if orig_b is None:
                orig_b = _match_ref_name(newton_model.body_label[nb], named_bodies)
            if orig_b is not None:
                src_to_conv_body[orig_b] = conv_b
                conv_to_src_body[conv_b] = orig_b

        src_to_conv_mocap = np.full(reference.nmocap, -1, dtype=np.intp)
        for src_b in range(1, reference.nbody):
            src_m = int(reference.body_mocapid[src_b])
            if src_m >= 0:
                conv_b = int(src_to_conv_body[src_b])
                if conv_b > 0:
                    src_to_conv_mocap[src_m] = int(converted.body_mocapid[conv_b])

        labels = newton_model.mujoco.joint_dof_label
        dofs = solver.mjc_jnt_to_newton_dof.numpy()[0]
        joints = solver.mjc_jnt_to_newton_jnt.numpy()[0]
        source_jnt = {
            reference.joint(r).name: r
            for r in range(reference.njnt)
            if reference.joint(r).name
        }
        slide = int(mujoco.mjtJoint.mjJNT_SLIDE)
        body_jnt_queues: dict[int, list[int]] = {}
        for b_id in range(reference.nbody):
            start = int(reference.body_jntadr[b_id])
            cnt = int(reference.body_jntnum[b_id])
            if cnt > 0:
                body_jnt_queues[b_id] = sorted(
                    range(start, start + cnt),
                    key=lambda r: (int(reference.jnt_type[r]) != slide, r),
                )

        conv_to_src_qpos = np.full(converted.nq, -1, dtype=np.intp)
        conv_to_src_qvel = np.full(converted.nv, -1, dtype=np.intp)
        src_to_conv_qpos = np.full(reference.nq, -1, dtype=np.intp)
        src_to_conv_qvel = np.full(reference.nv, -1, dtype=np.intp)
        used_src_jnts: set[int] = set()
        resolved_orig: list[int | None] = [None] * converted.njnt
        for row in range(converted.njnt):
            dof = int(dofs[row]) if row < len(dofs) else -1
            orig = (
                _match_ref_name(labels[dof], source_jnt)
                if (dof >= 0 and dof < len(labels) and labels[dof])
                else None
            )
            nj = int(joints[row]) if row < len(joints) else -1
            if orig is None and 0 <= nj < len(newton_model.joint_label):
                orig = _match_ref_name(newton_model.joint_label[nj], source_jnt)
            if orig is not None and int(
                conv_to_src_body[int(converted.jnt_bodyid[row])]
            ) == int(reference.jnt_bodyid[orig]):
                resolved_orig[row] = orig
                used_src_jnts.add(orig)

        for row in range(converted.njnt):
            orig = resolved_orig[row]
            if orig is None:
                src_b = int(conv_to_src_body[int(converted.jnt_bodyid[row])])
                if src_b < 0:
                    continue
                queue = [
                    r for r in body_jnt_queues.get(src_b, []) if r not in used_src_jnts
                ]
                if not queue:
                    continue
                orig = queue[0]
                used_src_jnts.add(orig)
            jtype = int(converted.jnt_type[row])
            q_w = {
                int(mujoco.mjtJoint.mjJNT_FREE): 7,
                int(mujoco.mjtJoint.mjJNT_BALL): 4,
            }.get(jtype, 1)
            v_w = {
                int(mujoco.mjtJoint.mjJNT_FREE): 6,
                int(mujoco.mjtJoint.mjJNT_BALL): 3,
            }.get(jtype, 1)
            cq, sq = int(converted.jnt_qposadr[row]), int(reference.jnt_qposadr[orig])
            cv, sv = int(converted.jnt_dofadr[row]), int(reference.jnt_dofadr[orig])
            conv_to_src_qpos[cq : cq + q_w] = np.arange(sq, sq + q_w)
            conv_to_src_qvel[cv : cv + v_w] = np.arange(sv, sv + v_w)
            src_to_conv_qpos[sq : sq + q_w] = np.arange(cq, cq + q_w)
            src_to_conv_qvel[sv : sv + v_w] = np.arange(cv, cv + v_w)

        if converted.nu == 0:
            conv_to_src_ctrl = np.empty(0, dtype=np.intp)
            src_to_conv_ctrl = np.empty(0, dtype=np.intp)
        else:
            named_act = {
                reference.actuator(r).name: r
                for r in range(reference.nu)
                if reference.actuator(r).name
            }
            act_labels = newton_model.mujoco.actuator_label
            act_map = getattr(
                solver,
                "mjc_actuator_to_newton_actuator",
                solver.mjc_actuator_to_newton_actuator_idx,
            )
            act_indices = act_map.numpy()
            if act_indices.ndim > 1:
                act_indices = act_indices[0]
            conv_to_src_ctrl = np.array(
                [
                    _match_ref_name(act_labels[int(idx)], named_act)
                    for idx in act_indices[: converted.nu]
                ],
                dtype=np.intp,
            )
            src_to_conv_ctrl = np.argsort(conv_to_src_ctrl)

        src_to_conv_act = np.full(reference.na, -1, dtype=np.intp)
        conv_to_src_act = np.full(converted.na, -1, dtype=np.intp)
        for conv_u, src_u in enumerate(conv_to_src_ctrl):
            src_adr = int(reference.actuator_actadr[src_u])
            conv_adr = int(converted.actuator_actadr[conv_u])
            if src_adr >= 0 and conv_adr >= 0:
                num = int(reference.actuator_actnum[src_u])
                src_to_conv_act[src_adr : src_adr + num] = np.arange(
                    conv_adr, conv_adr + num
                )
                conv_to_src_act[conv_adr : conv_adr + num] = np.arange(
                    src_adr, src_adr + num
                )

        raw_shape_labels = getattr(
            newton_model.mujoco,
            "raw_shape_label",
            getattr(newton_model.mujoco, "shape_label", None),
        )
        if converted.nsite == 0:
            src_to_conv_site = np.empty(0, dtype=np.intp)
        else:
            # Public since Newton 1.10 (newton#5481), private up to 1.9.
            site_map = getattr(solver, "mjc_site_to_newton_shape", None)
            if site_map is None:
                site_map = solver._mjc_site_to_newton_shape
            site_shapes = site_map.numpy()[0]
            named_sites = {
                reference.site(r).name: r
                for r in range(reference.nsite)
                if reference.site(r).name
            }
            unnamed_sites: dict[int, list[int]] = {}
            for r in range(reference.nsite):
                if not reference.site(r).name:
                    unnamed_sites.setdefault(int(reference.site_bodyid[r]), []).append(
                        r
                    )
            conv_to_src_site = np.empty(converted.nsite, dtype=np.intp)
            for conv_s in range(converted.nsite):
                s = int(site_shapes[conv_s])
                orig_s = None
                if raw_shape_labels is not None and s < len(raw_shape_labels):
                    orig_s = _match_ref_name(raw_shape_labels[s], named_sites)
                if orig_s is None:
                    orig_s = _match_ref_name(newton_model.shape_label[s], named_sites)
                if orig_s is None:
                    src_b = int(conv_to_src_body[int(converted.site_bodyid[conv_s])])
                    orig_s = unnamed_sites[src_b].pop(0)
                conv_to_src_site[conv_s] = orig_s
            src_to_conv_site = np.argsort(conv_to_src_site)

        src_to_conv_geom = np.full(reference.ngeom, -1, dtype=np.intp)
        geom_map_arr = getattr(solver, "mjc_geom_to_newton_shape", None)
        if geom_map_arr is not None and converted.ngeom > 0:
            geom_shapes = geom_map_arr.numpy()[0]
            named_geoms = {
                reference.geom(r).name: r
                for r in range(reference.ngeom)
                if reference.geom(r).name
            }
            unnamed_geoms: dict[int, list[int]] = {}
            for r in range(reference.ngeom):
                if not reference.geom(r).name and (
                    int(reference.geom_contype[r]) != 0
                    or int(reference.geom_conaffinity[r]) != 0
                ):
                    unnamed_geoms.setdefault(int(reference.geom_bodyid[r]), []).append(
                        r
                    )
            for conv_g in range(converted.ngeom):
                s = int(geom_shapes[conv_g])
                if s < 0:
                    continue
                orig_g = None
                if raw_shape_labels is not None and s < len(raw_shape_labels):
                    orig_g = _match_ref_name(raw_shape_labels[s], named_geoms)
                if orig_g is None:
                    orig_g = _match_ref_name(newton_model.shape_label[s], named_geoms)
                if orig_g is None:
                    src_b = int(conv_to_src_body[int(converted.geom_bodyid[conv_g])])
                    cands = unnamed_geoms.get(src_b)
                    if cands:
                        orig_g = cands.pop(0)
                if orig_g is not None:
                    src_to_conv_geom[orig_g] = conv_g

        return cls(
            conv_to_src_qpos=conv_to_src_qpos,
            src_to_conv_qpos=src_to_conv_qpos,
            conv_to_src_qvel=conv_to_src_qvel,
            src_to_conv_qvel=src_to_conv_qvel,
            conv_to_src_ctrl=conv_to_src_ctrl,
            src_to_conv_ctrl=src_to_conv_ctrl,
            conv_to_src_act=conv_to_src_act,
            src_to_conv_act=src_to_conv_act,
            src_to_conv_site=src_to_conv_site,
            src_to_conv_body=src_to_conv_body,
            src_to_conv_geom=src_to_conv_geom,
            src_to_conv_mocap=src_to_conv_mocap,
        )


class NewtonAccessor(EnvAccessor):
    """NumPy ``EnvAccessor`` adapter backed by a Newton ``SolverMuJoCo`` context."""

    physics_path: PhysicsPath = PhysicsPath.CPU

    def __init__(self, sim: _NewtonSimContext) -> None:
        self._sim = sim

    def joint_pos(self) -> np.ndarray:
        qpos = self._sim.solver.mjw_data.qpos.numpy()
        return qpos[:, self._sim.mapping.src_to_conv_qpos].astype(
            np.float32, copy=False
        )

    def joint_vel(self) -> np.ndarray:
        qvel = self._sim.solver.mjw_data.qvel.numpy()
        return qvel[:, self._sim.mapping.src_to_conv_qvel].astype(
            np.float32, copy=False
        )

    def muscle_act(self) -> np.ndarray:
        if self._sim.reference_model.na == 0:
            return np.zeros((self._sim.num_envs, 0), dtype=np.float32)
        act = self._sim.solver.mjw_data.act.numpy()
        return act[:, self._sim.mapping.src_to_conv_act].astype(np.float32, copy=False)

    def muscle_length(self) -> np.ndarray:
        if self._sim.reference_model.nu == 0:
            return np.zeros((self._sim.num_envs, 0), dtype=np.float32)
        arr = self._sim.solver.mjw_data.actuator_length.numpy()
        return arr[:, self._sim.mapping.src_to_conv_ctrl].astype(np.float32, copy=False)

    def muscle_velocity(self) -> np.ndarray:
        if self._sim.reference_model.nu == 0:
            return np.zeros((self._sim.num_envs, 0), dtype=np.float32)
        arr = self._sim.solver.mjw_data.actuator_velocity.numpy()
        return arr[:, self._sim.mapping.src_to_conv_ctrl].astype(np.float32, copy=False)

    def muscle_force(self) -> np.ndarray:
        if self._sim.reference_model.nu == 0:
            return np.zeros((self._sim.num_envs, 0), dtype=np.float32)
        arr = self._sim.solver.mjw_data.actuator_force.numpy()
        return arr[:, self._sim.mapping.src_to_conv_ctrl].astype(np.float32, copy=False)

    def site_xpos(self, site_ids: Any) -> np.ndarray:
        xpos = self._sim.solver.mjw_data.site_xpos.numpy()
        mapped = self._sim.mapping.src_to_conv_site[site_ids]
        return xpos[:, mapped].astype(np.float32, copy=False)

    def site_id(self, name: str) -> int:
        return int(self._sim.reference_model.site(name).id)

    def body_id(self, name: str) -> int:
        return int(self._sim.reference_model.body(name).id)

    def geom_id(self, name: str) -> int:
        return int(self._sim.reference_model.geom(name).id)

    def time(self) -> np.ndarray:
        return self._sim.solver.mjw_data.time.numpy().astype(np.float32, copy=False)

    def ctrl_range(self) -> np.ndarray:
        return self._sim.reference_model.actuator_ctrlrange.astype(
            np.float32, copy=False
        )

    def joint_limits(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ref = self._sim.reference_model
        lo = np.zeros(ref.nq, dtype=np.float32)
        hi = np.zeros(ref.nq, dtype=np.float32)
        limited = np.zeros(ref.nq, dtype=bool)
        scalar_types = (
            int(mujoco.mjtJoint.mjJNT_HINGE),
            int(mujoco.mjtJoint.mjJNT_SLIDE),
        )
        for j in range(ref.njnt):
            if int(ref.jnt_type[j]) in scalar_types and bool(ref.jnt_limited[j]):
                adr = int(ref.jnt_qposadr[j])
                lo[adr] = float(ref.jnt_range[j, 0])
                hi[adr] = float(ref.jnt_range[j, 1])
                limited[adr] = True
        return lo, hi, limited

    def dt(self) -> float:
        return float(self._sim.ctrl_dt)

    def array_module(self) -> Any:
        return np
