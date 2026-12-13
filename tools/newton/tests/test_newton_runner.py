# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Tests for the zero-per-task-code ``tools/newton`` shared-cfg runner."""

from __future__ import annotations

import copy

import pytest
import torch

pytest.importorskip("newton")
pytest.importorskip("mjlab")
wp = pytest.importorskip("warp")

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.skipif(
        not wp.is_cuda_available(), reason="CUDA GPU required for mjlab + Newton parity"
    ),
]


@pytest.mark.parametrize(
    "env_id",
    [
        "myoElbowPose1D6MRandom-v0",
        "myoHandPoseRandom-v0",
        "myoArmReachRandom-v0",
        "myoLegWalk-v0",
        "myoSarcLegWalk-v0",
        "myoFatiElbowPose1D6MRandom-v0",
    ],
)
def test_shared_cfg_newton_matches_mjlab_rollout(env_id: str) -> None:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg
    from myosuite_newton import make_newton_env

    import myosuite
    import myosuite.envs.myo.backends.mjlab  # noqa: F401

    cfg_m = copy.deepcopy(load_env_cfg(env_id))
    cfg_m.scene.num_envs = 4
    cfg_m.auto_reset = False
    cfg_m.seed = 42
    m_env = ManagerBasedRlEnv(cfg=cfg_m, device="cuda:0")
    n_env = make_newton_env(
        env_id,
        num_envs=4,
        device="cuda:0",
        seed=42,
        auto_reset=False,
        use_cuda_graph=True,
    )
    try:
        torch.manual_seed(123)
        obs_m, _ = m_env.reset(seed=42)
        torch.manual_seed(123)
        obs_n, _ = n_env.reset(seed=42)

        om0 = next(iter(obs_m.values()))
        on0 = next(iter(obs_n.values()))
        assert float((om0 - on0).abs().max().item()) < 1e-4

        gen = torch.Generator(device="cuda:0").manual_seed(99)
        nu = m_env.action_manager.total_action_dim
        for _ in range(15):
            act = torch.rand((4, nu), generator=gen, device="cuda:0") * 2.0 - 1.0
            obs_m, rm, tm, trm, _ = m_env.step(act)
            obs_n, rn, tn, trn, _ = n_env.step(act)
            om = next(iter(obs_m.values()))
            on = next(iter(obs_n.values()))
            assert float((om - on).abs().mean().item()) < 5e-4
            assert float((om - on).abs().max().item()) < 2e-2
            assert float((rm - rn).abs().max().item()) < 5e-2
            assert torch.equal(tm, tn)
            assert torch.equal(trm, trn)
    finally:
        m_env.close()
        n_env.close()


def test_cuda_graph_matches_eager_and_vecenv_steps() -> None:
    from myosuite_newton import make_newton_env, make_newton_vec_env

    eager = make_newton_env(
        "myoHandPoseRandom-v0",
        num_envs=4,
        device="cuda:0",
        seed=7,
        auto_reset=False,
        use_cuda_graph=False,
    )
    graphed = make_newton_env(
        "myoHandPoseRandom-v0",
        num_envs=4,
        device="cuda:0",
        seed=7,
        auto_reset=False,
        use_cuda_graph=True,
    )
    try:
        torch.manual_seed(55)
        oe, _ = eager.reset(seed=7)
        torch.manual_seed(55)
        og, _ = graphed.reset(seed=7)
        assert (
            float((next(iter(oe.values())) - next(iter(og.values()))).abs().max())
            < 1e-6
        )

        gen = torch.Generator(device="cuda:0").manual_seed(11)
        nu = eager.action_manager.total_action_dim
        for _ in range(10):
            act = torch.rand((4, nu), generator=gen, device="cuda:0") * 2.0 - 1.0
            oe, re, _, _, _ = eager.step(act)
            og, rg, _, _, _ = graphed.step(act)
            assert (
                float((next(iter(oe.values())) - next(iter(og.values()))).abs().max())
                < 1e-5
            )
            assert float((re - rg).abs().max()) < 1e-5
    finally:
        eager.close()
        graphed.close()

    vec = make_newton_vec_env("myoElbowPose1D6MRandom-v0", num_envs=8, device="cuda:0")
    try:
        td = vec.get_observations()
        act = torch.zeros((8, vec.num_actions), dtype=torch.float32, device="cuda:0")
        td1, rwd, dones, _ = vec.step(act)
        assert rwd.shape == (8,)
        assert dones.shape == (8,)
        assert td1 is not None and td is not None
    finally:
        vec.close()
