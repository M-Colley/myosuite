# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Zero-per-task-code Newton ``SolverMuJoCo`` simulation adapter for ``ManagerBasedRlEnv``."""

from __future__ import annotations

import copy
import functools
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import mujoco
import mujoco_warp as mjwarp
import myo_sim
import newton
import numpy as np
import torch
import warp as wp
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.sim.sim import Simulation, SimulationCfg

from myosuite.integrations.newton import IndexMapping


@functools.lru_cache(maxsize=1)
def _install_mjwarp41_mjlab_compat() -> None:
    """Bridge ``mjlab`` 1.6 ``EntityData`` site/geom pose properties onto ``mujoco-warp`` >= 4.1."""
    from mjlab.entity.data import EntityData, quat_from_matrix

    if getattr(EntityData, "_mjwarp41_patched", False):
        return

    def _geom_pose_w(self: Any) -> torch.Tensor:
        pos_w = self.data.geom_xpos[:, self.indexing.geom_ids]
        if hasattr(self.data._struct, "geom_xquat"):
            quat_w = self.data.geom_xquat[:, self.indexing.geom_ids]
        else:
            quat_w = quat_from_matrix(self.data.geom_xmat[:, self.indexing.geom_ids])
        return torch.cat([pos_w, quat_w], dim=-1)

    def _site_pose_w(self: Any) -> torch.Tensor:
        pos_w = self.data.site_xpos[:, self.indexing.site_ids]
        if hasattr(self.data._struct, "site_xquat"):
            quat_w = self.data.site_xquat[:, self.indexing.site_ids]
        else:
            quat_w = quat_from_matrix(self.data.site_xmat[:, self.indexing.site_ids])
        return torch.cat([pos_w, quat_w], dim=-1)

    EntityData.geom_pose_w = property(_geom_pose_w)  # type: ignore[assignment]
    EntityData.site_pose_w = property(_site_pose_w)  # type: ignore[assignment]
    EntityData._mjwarp41_patched = True  # type: ignore[attr-defined]


_install_mjwarp41_mjlab_compat()


@functools.lru_cache(maxsize=1)
def _asset_search_dirs() -> tuple[Path, ...]:
    import myosuite

    roots = [
        Path(myo_sim.MODELS_DIR),
        Path(myosuite.__file__).resolve().parent / "envs" / "myo" / "assets",
    ]
    dirs: list[Path] = []
    for root in roots:
        if root.is_dir():
            dirs.append(root)
            dirs.extend(p for p in root.rglob("*") if p.is_dir())
    return tuple(dirs)


def prepare_scene_xml(xml_str: str, model: mujoco.MjModel | None = None) -> str:
    """Anchor relative asset filenames and sync compiled MuJoCo solver options."""
    root = ET.fromstring(xml_str)
    if model is not None:
        opt = root.find("option")
        if opt is None:
            opt = ET.SubElement(root, "option")
        opt.set("timestep", repr(float(model.opt.timestep)))
        opt.set("impratio", repr(float(model.opt.impratio)))
        opt.set("tolerance", repr(float(model.opt.tolerance)))
        opt.set("ls_tolerance", repr(float(model.opt.ls_tolerance)))
        opt.set("ccd_iterations", str(int(model.opt.ccd_iterations)))
    search_dirs = _asset_search_dirs()
    for elem in root.iter():
        if elem.tag in ("mesh", "texture", "hfield") and "file" in elem.attrib:
            raw_path = Path(elem.attrib["file"])
            if not raw_path.exists():
                for folder in search_dirs:
                    cand = folder / raw_path.name
                    if cand.exists():
                        elem.attrib["file"] = str(cand)
                        break
    wb = root.find("worldbody")
    if wb is not None:
        for body in list(wb.findall("body")):
            if body.attrib.get("mocap") == "true":
                for parent in body.iter():
                    for geom in list(parent.findall("geom")):
                        if geom.attrib.get("type") == "plane":
                            parent.remove(geom)
                            wb.insert(0, geom)
    return ET.tostring(root, encoding="unicode")


def _integrator_name(model: mujoco.MjModel) -> str:
    return {
        int(mujoco.mjtIntegrator.mjINT_EULER): "euler",
        int(mujoco.mjtIntegrator.mjINT_RK4): "rk4",
        int(mujoco.mjtIntegrator.mjINT_IMPLICIT): "implicit",
        int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST): "implicitfast",
    }[int(model.opt.integrator)]


@wp.kernel
def _push_ctrl_kernel(
    wp_ctrl: wp.array2d[wp.float32],
    conv_to_src_ctrl: wp.array[wp.int32],
    nu: int,
    newton_ctrl: wp.array[wp.float32],
):
    w, cu = wp.tid()
    newton_ctrl[w * nu + cu] = wp_ctrl[w, conv_to_src_ctrl[cu]]


@wp.kernel
def _pull_state_kernel(
    n_qpos: wp.array2d[wp.float32],
    n_qvel: wp.array2d[wp.float32],
    n_act: wp.array2d[wp.float32],
    n_time: wp.array[wp.float32],
    n_act_len: wp.array2d[wp.float32],
    n_act_vel: wp.array2d[wp.float32],
    n_act_frc: wp.array2d[wp.float32],
    n_xpos: wp.array2d[wp.vec3],
    n_xquat: wp.array2d[wp.quat],
    n_xipos: wp.array2d[wp.vec3],
    n_cvel: wp.array2d[wp.spatial_vector],
    n_sub_com: wp.array2d[wp.vec3],
    n_site_xpos: wp.array2d[wp.vec3],
    src_to_conv_qpos: wp.array[wp.int32],
    src_to_conv_qvel: wp.array[wp.int32],
    src_to_conv_act: wp.array[wp.int32],
    src_to_conv_ctrl: wp.array[wp.int32],
    src_to_conv_body: wp.array[wp.int32],
    src_to_conv_site: wp.array[wp.int32],
    nq: int,
    nv: int,
    na: int,
    nu: int,
    nbody: int,
    nsite: int,
    out_qpos: wp.array2d[wp.float32],
    out_qvel: wp.array2d[wp.float32],
    out_act: wp.array2d[wp.float32],
    out_time: wp.array[wp.float32],
    out_act_len: wp.array2d[wp.float32],
    out_act_vel: wp.array2d[wp.float32],
    out_act_frc: wp.array2d[wp.float32],
    out_xpos: wp.array2d[wp.vec3],
    out_xquat: wp.array2d[wp.quat],
    out_xipos: wp.array2d[wp.vec3],
    out_cvel: wp.array2d[wp.spatial_vector],
    out_sub_com: wp.array2d[wp.vec3],
    out_site_xpos: wp.array2d[wp.vec3],
):
    w, idx = wp.tid()
    if idx == 0:
        out_time[w] = n_time[w]
    if idx < nq:
        out_qpos[w, idx] = n_qpos[w, src_to_conv_qpos[idx]]
    if idx < nv:
        out_qvel[w, idx] = n_qvel[w, src_to_conv_qvel[idx]]
    if idx < na:
        out_act[w, idx] = n_act[w, src_to_conv_act[idx]]
    if idx < nu:
        cu = src_to_conv_ctrl[idx]
        out_act_len[w, idx] = n_act_len[w, cu]
        out_act_vel[w, idx] = n_act_vel[w, cu]
        out_act_frc[w, idx] = n_act_frc[w, cu]
    if idx < nbody:
        cb = src_to_conv_body[idx]
        out_xpos[w, idx] = n_xpos[w, cb]
        out_xquat[w, idx] = n_xquat[w, cb]
        out_xipos[w, idx] = n_xipos[w, cb]
        out_cvel[w, idx] = n_cvel[w, cb]
        out_sub_com[w, idx] = n_sub_com[w, cb]
    if idx < nsite:
        out_site_xpos[w, idx] = n_site_xpos[w, src_to_conv_site[idx]]


@wp.kernel
def _pull_site_xquat_kernel(
    n_site_xquat: wp.array2d[wp.quat],
    src_to_conv_site: wp.array[wp.int32],
    nsite: int,
    out_site_xquat: wp.array2d[wp.quat],
):
    w, idx = wp.tid()
    if idx < nsite:
        out_site_xquat[w, idx] = n_site_xquat[w, src_to_conv_site[idx]]


@wp.kernel
def _push_reset_state_kernel(
    mask: wp.array[wp.bool],
    in_qpos: wp.array2d[wp.float32],
    in_qvel: wp.array2d[wp.float32],
    in_act: wp.array2d[wp.float32],
    in_time: wp.array[wp.float32],
    in_mocap_pos: wp.array2d[wp.vec3],
    in_mocap_quat: wp.array2d[wp.quat],
    conv_to_src_qpos: wp.array[wp.int32],
    conv_to_src_qvel: wp.array[wp.int32],
    conv_to_src_act: wp.array[wp.int32],
    src_to_conv_mocap: wp.array[wp.int32],
    nq: int,
    nv: int,
    na: int,
    nmocap: int,
    n_qpos: wp.array2d[wp.float32],
    n_qvel: wp.array2d[wp.float32],
    n_act: wp.array2d[wp.float32],
    n_time: wp.array[wp.float32],
    n_mocap_pos: wp.array2d[wp.vec3],
    n_mocap_quat: wp.array2d[wp.quat],
):
    w, idx = wp.tid()
    if not mask[w]:
        return
    if idx == 0:
        n_time[w] = in_time[w]
    if idx < nq:
        n_qpos[w, idx] = in_qpos[w, conv_to_src_qpos[idx]]
    if idx < nv:
        n_qvel[w, idx] = in_qvel[w, conv_to_src_qvel[idx]]
    if idx < na:
        n_act[w, idx] = in_act[w, conv_to_src_act[idx]]
    if idx < nmocap:
        cm = src_to_conv_mocap[idx]
        if cm >= 0:
            n_mocap_pos[w, cm] = in_mocap_pos[w, idx]
            n_mocap_quat[w, cm] = in_mocap_quat[w, idx]


@wp.kernel
def _sync_mocap_free_joints_kernel(
    mask: wp.array[wp.bool],
    in_mocap_pos: wp.array2d[wp.vec3],
    in_mocap_quat: wp.array2d[wp.quat],
    mocap_src_ids: wp.array[wp.int32],
    mocap_q_starts: wp.array[wp.int32],
    mocap_xp: wp.array[wp.transform],
    mocap_xc: wp.array[wp.transform],
    q_per_world: int,
    joint_q: wp.array[wp.float32],
):
    w, k = wp.tid()
    if not mask[w]:
        return
    sm = mocap_src_ids[k]
    p = in_mocap_pos[w, sm]
    mq = in_mocap_quat[w, sm]
    pose = wp.transform(p, wp.quat(mq[1], mq[2], mq[3], mq[0]))
    rel = wp.transform_inverse(mocap_xp[k]) * pose * mocap_xc[k]
    base = w * q_per_world + mocap_q_starts[k]
    joint_q[base + 0] = rel.p[0]
    joint_q[base + 1] = rel.p[1]
    joint_q[base + 2] = rel.p[2]
    joint_q[base + 3] = rel.q[0]
    joint_q[base + 4] = rel.q[1]
    joint_q[base + 5] = rel.q[2]
    joint_q[base + 6] = rel.q[3]


class NewtonSimulation(Simulation):
    """``mjlab`` ``Simulation`` subclass stepping ``newton.solvers.SolverMuJoCo``."""

    def __init__(
        self,
        num_envs: int,
        cfg: SimulationCfg,
        model: mujoco.MjModel | None = None,
        device: str = "cuda:0",
        *,
        spec: mujoco.MjSpec | None = None,
        variant_info: Any = None,
        use_newton_cuda_graph: bool = True,
    ) -> None:
        self._scene_xml_raw = spec.to_xml() if spec is not None else None
        self._use_newton_cuda_graph = bool(use_newton_cuda_graph)
        self.newton_step_graph: Any = None
        self.solver: Any = None
        super().__init__(
            num_envs=num_envs,
            cfg=cfg,
            model=model,
            device=device,
            spec=spec,
            variant_info=variant_info,
        )

    def _init_with_model(self, model: mujoco.MjModel) -> None:
        self._mj_model = model
        self._mj_data = mujoco.MjData(model)
        mujoco.mj_forward(self._mj_model, self._mj_data)

        if self._scene_xml_raw is None:
            raise ValueError("NewtonSimulation requires an MjSpec scene.")
        xml_str = prepare_scene_xml(self._scene_xml_raw, model=model)
        tpl = newton.ModelBuilder(up_axis=newton.Axis.Z)
        newton.solvers.SolverMuJoCo.register_custom_attributes(tpl)
        tpl.add_mjcf(xml_str, ctrl_direct=True)
        if self.num_envs == 1:
            builder = tpl
        else:
            builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
            newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
            builder.replicate(tpl, copy_count=self.num_envs)
        self.newton_model = builder.finalize(device=self.device)

        enable_multiccd = not bool(
            model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
        )
        self.solver = newton.solvers.SolverMuJoCo(
            self.newton_model,
            use_mujoco_cpu=False,
            use_mujoco_contacts=True,
            nconmax=self.cfg.nconmax or 512,
            njmax=self.cfg.njmax or 1024,
            integrator=_integrator_name(model),
            iterations=int(model.opt.iterations),
            ls_iterations=int(model.opt.ls_iterations),
            enable_multiccd=enable_multiccd,
            kinematic_switchable_roots=False,
        )
        self.cfg.apply_wp_opt(self.solver.mjw_model.opt)

        self.mapping = IndexMapping.build(model, self.newton_model, self.solver)
        self.state_in = self.newton_model.state()
        self.state_out = self.newton_model.state()
        self.control = self.newton_model.control()
        self._sim_dt = float(model.opt.timestep)

        dev = self.wp_device
        self._conv_to_src_ctrl_wp = wp.array(
            self.mapping.conv_to_src_ctrl.astype(np.int32), dtype=wp.int32, device=dev
        )
        self._src_to_conv_ctrl_wp = wp.array(
            self.mapping.src_to_conv_ctrl.astype(np.int32), dtype=wp.int32, device=dev
        )
        self._conv_to_src_qpos_wp = wp.array(
            self.mapping.conv_to_src_qpos.astype(np.int32), dtype=wp.int32, device=dev
        )
        self._src_to_conv_qpos_wp = wp.array(
            self.mapping.src_to_conv_qpos.astype(np.int32), dtype=wp.int32, device=dev
        )
        self._conv_to_src_qvel_wp = wp.array(
            self.mapping.conv_to_src_qvel.astype(np.int32), dtype=wp.int32, device=dev
        )
        self._src_to_conv_qvel_wp = wp.array(
            self.mapping.src_to_conv_qvel.astype(np.int32), dtype=wp.int32, device=dev
        )
        self._conv_to_src_act_wp = wp.array(
            self.mapping.conv_to_src_act.astype(np.int32), dtype=wp.int32, device=dev
        )
        self._src_to_conv_act_wp = wp.array(
            self.mapping.src_to_conv_act.astype(np.int32), dtype=wp.int32, device=dev
        )
        self._src_to_conv_body_wp = wp.array(
            self.mapping.src_to_conv_body.astype(np.int32), dtype=wp.int32, device=dev
        )
        self._src_to_conv_site_wp = wp.array(
            self.mapping.src_to_conv_site.astype(np.int32), dtype=wp.int32, device=dev
        )
        self._src_to_conv_mocap_wp = wp.array(
            self.mapping.src_to_conv_mocap.astype(np.int32), dtype=wp.int32, device=dev
        )

        self._pull_dim = max(
            1,
            int(model.nq),
            int(model.nv),
            int(model.na),
            int(model.nu),
            int(model.nbody),
            int(model.nsite),
        )
        self._push_reset_dim = max(
            1, int(model.nq), int(model.nv), int(model.na), int(model.nmocap)
        )

        # Identify kinematic mocap FREE joints so env_origins / mocap targets stay synced.
        self._q_per_world = int(self.newton_model.joint_coord_count) // max(
            1, self.num_envs
        )
        mocap_src_ids: list[int] = []
        mocap_q_starts: list[int] = []
        mocap_xp: list[Any] = []
        mocap_xc: list[Any] = []
        if self.solver._jnt_mocap is not None and model.nmocap > 0:
            jnt_mocap_np = self.solver._jnt_mocap.numpy()
            jtypes = self.newton_model.joint_type.numpy()
            q_starts = self.newton_model.joint_q_start.numpy()
            xp_np = self.newton_model.joint_X_p.numpy()
            xc_np = self.newton_model.joint_X_c.numpy()
            conv_to_src_m = {
                int(cm): int(sm)
                for sm, cm in enumerate(self.mapping.src_to_conv_mocap)
                if int(cm) >= 0
            }
            for tpl_j, cm in enumerate(jnt_mocap_np):
                if int(cm) in conv_to_src_m and int(jtypes[tpl_j]) == int(
                    newton.JointType.FREE
                ):
                    mocap_src_ids.append(conv_to_src_m[int(cm)])
                    mocap_q_starts.append(int(q_starts[tpl_j]))
                    mocap_xp.append(
                        wp.transform(xp_np[tpl_j, :3], wp.quat(*xp_np[tpl_j, 3:7]))
                    )
                    mocap_xc.append(
                        wp.transform(xc_np[tpl_j, :3], wp.quat(*xc_np[tpl_j, 3:7]))
                    )
        self._num_mocap_free = len(mocap_src_ids)
        if self._num_mocap_free > 0:
            self._mocap_src_ids_wp = wp.array(mocap_src_ids, dtype=wp.int32, device=dev)
            self._mocap_q_starts_wp = wp.array(
                mocap_q_starts, dtype=wp.int32, device=dev
            )
            self._mocap_xp_wp = wp.array(mocap_xp, dtype=wp.transform, device=dev)
            self._mocap_xc_wp = wp.array(mocap_xc, dtype=wp.transform, device=dev)

        self._dirty_mask_torch = torch.ones(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._dirty_mask_wp = wp.from_torch(self._dirty_mask_torch, dtype=wp.bool)
        self._has_dirty_resets = True

        with wp.ScopedDevice(self.wp_device):
            self._wp_model = mjwarp.put_model(self._mj_model)
            self.cfg.apply_wp_opt(self._wp_model.opt)
            self._finish_init()

    def _run_newton_substep(self) -> None:
        m = self._mj_model
        if m.nu > 0:
            wp.launch(
                _push_ctrl_kernel,
                dim=(self.num_envs, int(m.nu)),
                inputs=[
                    self.wp_data.ctrl,
                    self._conv_to_src_ctrl_wp,
                    int(m.nu),
                ],
                outputs=[self.control.mujoco.ctrl],
                device=self.wp_device,
            )
        self.solver.step(
            self.state_in, self.state_out, self.control, None, self._sim_dt
        )
        if self.state_in.joint_q is not None and self.state_out.joint_q is not None:
            wp.copy(self.state_in.joint_q, self.state_out.joint_q)
        if self.state_in.joint_qd is not None and self.state_out.joint_qd is not None:
            wp.copy(self.state_in.joint_qd, self.state_out.joint_qd)
        if self.state_in.body_q is not None and self.state_out.body_q is not None:
            wp.copy(self.state_in.body_q, self.state_out.body_q)
        if self.state_in.body_qd is not None and self.state_out.body_qd is not None:
            wp.copy(self.state_in.body_qd, self.state_out.body_qd)

        nd = self.solver.mjw_data
        wp.launch(
            _pull_state_kernel,
            dim=(self.num_envs, self._pull_dim),
            inputs=[
                nd.qpos,
                nd.qvel,
                nd.act,
                nd.time,
                nd.actuator_length,
                nd.actuator_velocity,
                nd.actuator_force,
                nd.xpos,
                nd.xquat,
                nd.xipos,
                nd.cvel,
                nd.subtree_com,
                nd.site_xpos,
                self._src_to_conv_qpos_wp,
                self._src_to_conv_qvel_wp,
                self._src_to_conv_act_wp,
                self._src_to_conv_ctrl_wp,
                self._src_to_conv_body_wp,
                self._src_to_conv_site_wp,
                int(m.nq),
                int(m.nv),
                int(m.na),
                int(m.nu),
                int(m.nbody),
                int(m.nsite),
            ],
            outputs=[
                self.wp_data.qpos,
                self.wp_data.qvel,
                self.wp_data.act,
                self.wp_data.time,
                self.wp_data.actuator_length,
                self.wp_data.actuator_velocity,
                self.wp_data.actuator_force,
                self.wp_data.xpos,
                self.wp_data.xquat,
                self.wp_data.xipos,
                self.wp_data.cvel,
                self.wp_data.subtree_com,
                self.wp_data.site_xpos,
            ],
            device=self.wp_device,
        )
        if (
            int(m.nsite) > 0
            and hasattr(nd, "site_xquat")
            and hasattr(self.wp_data, "site_xquat")
        ):
            wp.launch(
                _pull_site_xquat_kernel,
                dim=(self.num_envs, int(m.nsite)),
                inputs=[nd.site_xquat, self._src_to_conv_site_wp, int(m.nsite)],
                outputs=[self.wp_data.site_xquat],
                device=self.wp_device,
            )

    def create_graph(self) -> None:
        super().create_graph()
        self.newton_step_graph = None
        if (
            self.use_cuda_graph
            and self._use_newton_cuda_graph
            and self.solver is not None
        ):
            with wp.ScopedDevice(self.wp_device):
                # Warm up one eager substep so SolverMuJoCo compiles & caches internal kernels.
                self._run_newton_substep()
                with wp.ScopedCapture() as capture:
                    self._run_newton_substep()
                self.newton_step_graph = capture.graph

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            self._dirty_mask_torch.fill_(True)
        elif len(env_ids) > 0:
            self._dirty_mask_torch[env_ids] = True
        self._has_dirty_resets = True

    def _sync_dirty_resets_to_newton(self) -> None:
        m = self._mj_model
        nd = self.solver.mjw_data
        with wp.ScopedDevice(self.wp_device):
            wp.launch(
                _push_reset_state_kernel,
                dim=(self.num_envs, self._push_reset_dim),
                inputs=[
                    self._dirty_mask_wp,
                    self.wp_data.qpos,
                    self.wp_data.qvel,
                    self.wp_data.act,
                    self.wp_data.time,
                    self.wp_data.mocap_pos,
                    self.wp_data.mocap_quat,
                    self._conv_to_src_qpos_wp,
                    self._conv_to_src_qvel_wp,
                    self._conv_to_src_act_wp,
                    self._src_to_conv_mocap_wp,
                    int(m.nq),
                    int(m.nv),
                    int(m.na),
                    int(m.nmocap),
                ],
                outputs=[
                    nd.qpos,
                    nd.qvel,
                    nd.act,
                    nd.time,
                    nd.mocap_pos,
                    nd.mocap_quat,
                ],
                device=self.wp_device,
            )
            with self.solver._scoped_mujoco_warp_execution():
                mjwarp.fwd_position(self.solver.mjw_model, nd, factorize=False)
                mjwarp.fwd_velocity(self.solver.mjw_model, nd)
                mjwarp.fwd_actuation(self.solver.mjw_model, nd)
            self.solver._update_newton_state(
                self.newton_model, self.state_in, nd, state_prev=self.state_in
            )
            if self._num_mocap_free > 0 and self.state_in.joint_q is not None:
                wp.launch(
                    _sync_mocap_free_joints_kernel,
                    dim=(self.num_envs, self._num_mocap_free),
                    inputs=[
                        self._dirty_mask_wp,
                        self.wp_data.mocap_pos,
                        self.wp_data.mocap_quat,
                        self._mocap_src_ids_wp,
                        self._mocap_q_starts_wp,
                        self._mocap_xp_wp,
                        self._mocap_xc_wp,
                        self._q_per_world,
                    ],
                    outputs=[self.state_in.joint_q],
                    device=self.wp_device,
                )
        self._dirty_mask_torch.fill_(False)
        self._has_dirty_resets = False

    def forward(self) -> None:
        if self._has_dirty_resets:
            self._sync_dirty_resets_to_newton()
        super().forward()

    def step(self) -> None:
        if self._has_dirty_resets:
            self._sync_dirty_resets_to_newton()
        with wp.ScopedDevice(self.wp_device), self.nan_guard.watch(self.data):
            if (
                self.use_cuda_graph
                and self._use_newton_cuda_graph
                and self.newton_step_graph is not None
            ):
                wp.capture_launch(self.newton_step_graph)
            else:
                self._run_newton_substep()
        if hasattr(self, "_notify_data_changed"):
            self._notify_data_changed()


class NewtonManagerBasedRlEnv(ManagerBasedRlEnv):
    """``ManagerBasedRlEnv`` executing physics through :class:`NewtonSimulation`."""

    def __init__(
        self,
        cfg: ManagerBasedRlEnvCfg,
        device: str,
        render_mode: str | None = None,
        *,
        use_newton_cuda_graph: bool = True,
        **kwargs: Any,
    ) -> None:
        import mjlab.envs.manager_based_rl_env as _rl_mod

        orig_sim = _rl_mod.Simulation
        _rl_mod.Simulation = functools.partial(  # type: ignore[assignment]
            NewtonSimulation, use_newton_cuda_graph=use_newton_cuda_graph
        )
        try:
            super().__init__(cfg=cfg, device=device, render_mode=render_mode, **kwargs)
        finally:
            _rl_mod.Simulation = orig_sim


def make_newton_env(
    env_id: str,
    *,
    num_envs: int = 64,
    device: str = "cuda:0",
    seed: int | None = 0,
    play: bool = False,
    auto_reset: bool = True,
    use_cuda_graph: bool = True,
    features: Iterable[Any] = (),
) -> NewtonManagerBasedRlEnv:
    """Instantiate any registered MyoSuite ``mjlab`` task on ``NewtonSimulation``."""
    from mjlab.tasks.registry import load_env_cfg

    import myosuite
    import myosuite.envs.myo.backends.mjlab  # noqa: F401

    features_tuple = tuple(features)
    if features_tuple:
        from myosuite.envs.myo.backends.mjlab.tasks.registration import (
            rebuild_twin_cfg,
        )

        cfg = rebuild_twin_cfg(env_id, features_tuple, play=play)
    else:
        cfg = copy.deepcopy(load_env_cfg(env_id, play=play))
    cfg.scene.num_envs = int(num_envs)
    cfg.auto_reset = bool(auto_reset)
    if seed is not None:
        cfg.seed = int(seed)
    return NewtonManagerBasedRlEnv(
        cfg=cfg, device=device, use_newton_cuda_graph=use_cuda_graph
    )


def make_newton_vec_env(
    env_id: str,
    *,
    num_envs: int = 64,
    device: str = "cuda:0",
    seed: int | None = 0,
    play: bool = False,
    use_cuda_graph: bool = True,
    features: Iterable[Any] = (),
    clip_actions: float | None = None,
) -> RslRlVecEnvWrapper:
    """Wrap :func:`make_newton_env` in ``RslRlVecEnvWrapper`` for ``MjlabOnPolicyRunner``."""
    from mjlab.tasks.registry import load_rl_cfg

    import myosuite
    import myosuite.envs.myo.backends.mjlab  # noqa: F401

    env = make_newton_env(
        env_id,
        num_envs=num_envs,
        device=device,
        seed=seed,
        play=play,
        auto_reset=True,
        use_cuda_graph=use_cuda_graph,
        features=features,
    )
    if clip_actions is None:
        rl_cfg = load_rl_cfg(env_id)
        clip_actions = getattr(rl_cfg, "clip_actions", None)
    return RslRlVecEnvWrapper(env, clip_actions=clip_actions)
