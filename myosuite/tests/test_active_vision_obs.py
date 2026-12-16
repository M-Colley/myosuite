# Copyright (c) MyoSuite Authors. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""Unit and CPU/PyTorch parity tests for ``myosuite.terms.active_vision_obs``."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from myosuite.core.protocols import PhysicsPath
from myosuite.terms.active_vision_obs import (
    binocular_vergence_obs,
    eccentricity_acuity_weights,
    foveated_acuity_transform,
)
from myosuite.terms.catalog import catalog

pytestmark = pytest.mark.tier1


class _FakeEyeAccessor:
    def __init__(self, eye_pos: Any, eye_mat: Any, xp: Any) -> None:
        self._eye_pos = eye_pos
        self._eye_mat = eye_mat
        self._xp = xp

    @property
    def physics_path(self) -> PhysicsPath:
        return (
            PhysicsPath.MJLAB
            if getattr(self._xp, "__name__", "") == "torch"
            else PhysicsPath.CPU
        )

    def array_module(self) -> Any:
        return self._xp

    def site_xpos(self, site_ids: Any) -> Any:
        return self._eye_pos

    def site_xmat(self, site_ids: Any) -> Any:
        return self._eye_mat


def test_catalog_discovers_active_vision_terms() -> None:
    obs_names = {entry.name for entry in catalog(kind="obs")}
    assert "binocular_vergence_obs" in obs_names


def test_eccentricity_acuity_peaks_at_fixation_and_decays_to_periphery() -> None:
    w = eccentricity_acuity_weights(65, 65, fovy_deg=80.0, gaze_uv=(0.0, 0.0))
    assert w.shape == (65, 65)
    assert w.dtype == np.float32
    assert w[32, 32] == pytest.approx(1.0, abs=1e-5)
    assert w[32, 32] > w[32, 48] > w[0, 0] > 0.0


def test_foveated_acuity_preserves_fovea_and_blurs_periphery_batched() -> None:
    yy, xx = np.meshgrid(np.arange(128), np.arange(128), indexing="ij")
    checker = ((((xx // 2) + (yy // 2)) % 2) * 255.0).astype(np.float32)
    rgb = np.stack([checker, checker, checker], axis=-1)
    batch = np.stack([rgb, rgb * 0.5], axis=0)

    out = foveated_acuity_transform(
        batch, fovy_deg=80.0, gaze_uv=(0.0, 0.0), n_levels=4
    )
    assert out.shape == (2, 128, 128, 3)
    assert out.dtype == np.float32

    fovea_contrast = float(out[0, 60:68, 60:68, 0].std())
    periph_contrast = float(out[0, 0:12, 0:12, 0].std())
    assert fovea_contrast > 50.0
    assert fovea_contrast > 3.0 * periph_contrast


def test_binocular_vergence_obs_cpu_and_torch_parity() -> None:
    eye_pos_single = np.array([[-0.032, 0.0, 1.5], [0.032, 0.0, 1.5]], dtype=np.float32)
    eye_mat_single = np.stack(
        [np.eye(3, dtype=np.float32), np.eye(3, dtype=np.float32)], axis=0
    )
    target = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    cpu_acc = _FakeEyeAccessor(eye_pos_single, eye_mat_single, np)
    obs_cpu = binocular_vergence_obs(cpu_acc, [0, 1], target)
    assert obs_cpu.shape == (5,)
    assert obs_cpu.dtype == np.float32
    assert obs_cpu[0] == pytest.approx(0.5, rel=1e-5)
    assert obs_cpu[1] == pytest.approx(0.0, abs=1e-5)
    assert obs_cpu[2] == pytest.approx(0.0, abs=1e-5)
    expected_verg = 2.0 * np.arctan2(0.032, 0.5)
    assert obs_cpu[3] == pytest.approx(expected_verg, rel=1e-4)
    assert obs_cpu[4] == pytest.approx(0.064, rel=1e-5)

    torch = pytest.importorskip("torch")
    eye_pos_batch = torch.as_tensor(np.stack([eye_pos_single, eye_pos_single], axis=0))
    eye_mat_batch = torch.as_tensor(np.stack([eye_mat_single, eye_mat_single], axis=0))
    target_batch = torch.as_tensor(np.stack([target, target], axis=0))
    gpu_acc = _FakeEyeAccessor(eye_pos_batch, eye_mat_batch, torch)
    obs_gpu = binocular_vergence_obs(gpu_acc, [0, 1], target_batch)
    assert tuple(obs_gpu.shape) == (2, 5)
    assert obs_gpu.dtype == torch.float32
    np.testing.assert_allclose(obs_gpu[0].cpu().numpy(), obs_cpu, atol=1e-5)

    yy, xx = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
    img = torch.as_tensor(
        np.stack([(((xx + yy) % 2) * 1.0)] * 3, axis=-1), dtype=torch.float32
    ).unsqueeze(0)
    fov_t = foveated_acuity_transform(img, fovy_deg=80.0, n_levels=4)
    assert tuple(fov_t.shape) == (1, 32, 32, 3)
    assert fov_t.dtype == torch.float32
