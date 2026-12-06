# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Tests for the standalone optional ``myosuite.integrations.newton`` accessor."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys

import mujoco
import numpy as np
import pytest

from myosuite.terms.base_obs import joint_pos_obs, joint_vel_obs, muscle_act_obs

pytestmark = pytest.mark.tier2


def _require_newton():
    if os.environ.get("MYOSUITE_REQUIRE_NEWTON") == "1":
        newton = importlib.import_module("newton")
        wp = importlib.import_module("warp")
    else:
        newton = pytest.importorskip("newton")
        wp = pytest.importorskip("warp")
    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    return newton, wp, device


def test_newton_package_import_skips_heavy_dependencies() -> None:
    code = (
        "import sys; import myosuite.integrations.newton as n; "
        "assert 'newton' not in sys.modules; "
        "assert 'warp' not in sys.modules; "
        "assert 'torch' not in sys.modules; "
        "assert 'mjlab' not in sys.modules; "
        "assert hasattr(n, 'NewtonAccessor')"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize(
    "env_id",
    [
        "myoElbowPose1D6MRandom-v0",
        "myoHandPoseRandom-v0",
        "myoLegDirectionalForward-v0",
    ],
)
def test_newton_index_mapping_and_accessor_pure_terms(env_id: str) -> None:
    newton, _wp, device = _require_newton()
    from myosuite.integrations.newton import (
        IndexMapping,
        NewtonAccessor,
        resolve_env_xml,
    )

    xml_path, meta = resolve_env_xml(env_id)
    ref_model = mujoco.MjModel.from_xml_path(str(xml_path))
    ref_data = mujoco.MjData(ref_model)
    mujoco.mj_forward(ref_model, ref_data)

    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    builder.add_mjcf(str(xml_path), ctrl_direct=True)
    nmodel = builder.finalize(device=device)
    solver = newton.solvers.SolverMuJoCo(
        nmodel,
        use_mujoco_cpu=False,
        use_mujoco_contacts=True,
        integrator="euler",
        iterations=int(ref_model.opt.iterations),
        ls_iterations=int(ref_model.opt.ls_iterations),
        kinematic_switchable_roots=False,
    )
    mapping = IndexMapping.build(ref_model, nmodel, solver)
    assert set(mapping.conv_to_src_qpos) == set(range(ref_model.nq))
    assert set(mapping.conv_to_src_ctrl) == set(range(ref_model.nu))

    class _Ctx:
        reference_model = ref_model
        num_envs = 1
        ctrl_dt = float(ref_model.opt.timestep) * int(meta.get("frame_skip", 10))

    ctx = _Ctx()
    ctx.solver = solver  # type: ignore[attr-defined]
    ctx.mapping = mapping  # type: ignore[attr-defined]
    acc = NewtonAccessor(ctx)  # type: ignore[arg-type]

    np.testing.assert_allclose(joint_pos_obs(acc)[0], ref_data.qpos, atol=1e-5)
    np.testing.assert_allclose(
        joint_vel_obs(acc)[0], ref_data.qvel * ctx.ctrl_dt, atol=1e-6
    )
    assert muscle_act_obs(acc).shape == (1, ref_model.na)
