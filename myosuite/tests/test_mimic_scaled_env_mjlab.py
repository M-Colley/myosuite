# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""mjlab twin parity and CLI config tests for subject-scaled ``myoMimic-v0``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("myo_sim.scaling")
pytest.importorskip("mjlab")
torch = pytest.importorskip("torch")

from myosuite import make_env  # noqa: E402
from myosuite.core.config import EnvConfig  # noqa: E402
from myosuite.envs.myo.backends.mjlab.tasks.registration import (  # noqa: E402
    rebuild_twin_cfg,
)
from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: E402
    subject_models,
)
from myosuite.envs.myo.tasks.mimic.tracking.motion import (  # noqa: E402
    write_synthetic_clip,
)

pytestmark = pytest.mark.tier2


def test_scaled_mimic_mjlab_twin_matches_cpu(tmp_path: Path) -> None:
    subject = {"scales": 0.92, "total_mass": 62.0, "strength": "mass-proportional"}
    _, body_m, scaled_fp = subject_models("myofullbody", True, **subject)
    clip = tmp_path / "scaled_twin.npz"
    write_synthetic_clip(
        clip, body_m, seconds=1.5, speed=0.6, amp=0.08, seed=3, fingerprint=scaled_fp
    )
    overrides = {
        "motion.clips": str(clip),
        "reset.mode": "start",
        "reset.auto_reset": True,
    }
    cfg = EnvConfig(
        "myoMimic-v0",
        task_kwargs={**subject, "overrides": overrides},
    )
    cpu = make_env(cfg)
    mj = make_env(cfg, backend="mjlab", device="cpu", num_envs=1)
    try:
        cmd = mj.command_manager.get_term("motion")
        mj_body = cmd.robot.cfg.spec_fn().compile()
        for field in (
            "body_pos",
            "body_mass",
            "actuator_lengthrange",
            "actuator_gainprm",
            "actuator_biasprm",
        ):
            np.testing.assert_array_equal(
                getattr(mj_body, field), getattr(body_m, field), err_msg=field
            )
        # MotionLib reference frames computed on the scaled skeleton agree across backends.
        np.testing.assert_allclose(
            cmd.motion.frames["body_pos"].cpu().numpy(),
            cpu.unwrapped.motion.frames["body_pos"],
            atol=1e-6,
        )
        cpu_obs, _ = cpu.reset(seed=0, options={"clip": 0})
        mj_obs_dict, _ = mj.reset(seed=0)
        mj_obs = np.concatenate(
            [
                mj_obs_dict["policy"][0].cpu().numpy(),
                mj_obs_dict["goal"][0].cpu().numpy(),
            ]
        )
        np.testing.assert_allclose(mj_obs, cpu_obs, atol=5e-4)
        action = np.full(cpu.action_space.shape, 0.1, dtype=np.float32)
        cpu_next, cpu_rew, _, _, _ = cpu.step(action)
        mj_next_dict, mj_rew, _, _, _ = mj.step(
            torch.as_tensor(action[None], dtype=torch.float32)
        )
        mj_next = np.concatenate(
            [
                mj_next_dict["policy"][0].cpu().numpy(),
                mj_next_dict["goal"][0].cpu().numpy(),
            ]
        )
        np.testing.assert_allclose(mj_next, cpu_next, atol=5e-2)
        assert float(mj_rew[0].item()) == pytest.approx(cpu_rew, abs=5e-2)
    finally:
        cpu.close()
        mj.close()


def test_rebuild_twin_cfg_forwards_subject_to_mimic(tmp_path: Path) -> None:
    subject = {"scales": 0.92, "total_mass": 62.0, "strength": "mass-proportional"}
    _, body_m, scaled_fp = subject_models("myofullbody", True, **subject)
    clip = tmp_path / "scaled_cli.npz"
    write_synthetic_clip(
        clip, body_m, seconds=1.2, speed=0.6, amp=0.08, seed=1, fingerprint=scaled_fp
    )
    env_cfg = rebuild_twin_cfg(
        "myoMimic-v0",
        (),
        task_kwargs={**subject, "overrides": {"motion.clips": str(clip)}},
    )
    cmd_cfg = env_cfg.commands["motion"]
    assert cmd_cfg.scales == 0.92
    assert cmd_cfg.total_mass == 62.0
    assert cmd_cfg.strength == "mass-proportional"
    mj_body = env_cfg.scene.entities["robot"].spec_fn().compile()
    np.testing.assert_array_equal(mj_body.body_pos, body_m.body_pos)
    np.testing.assert_array_equal(mj_body.body_mass, body_m.body_mass)
