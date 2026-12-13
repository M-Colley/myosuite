# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""End-to-end GPU tests for coupled Newton multi-physics musculoskeletal showcases."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp
from myosuite_newton.showcase import (
    run_hand_soft_object_showcase,
    run_hand_tactile_grasp_showcase,
    run_leg_granular_sand_showcase,
)

pytestmark = pytest.mark.tier2


def _cuda_device() -> str:
    if not wp.is_cuda_available():
        pytest.skip("Coupled VBD and ImplicitMPM showcases require a CUDA GPU.")
    return "cuda:0"


def test_hand_vbd_soft_object_compliance_and_hill_muscle_coupling() -> None:
    device = _cuda_device()
    result = run_hand_soft_object_showcase(
        stiffnesses_pa=(("soft_35kPa", 3.5e4), ("stiff_600kPa", 6.0e5)),
        num_substeps=240,
        sample_every=40,
        vbd_iterations=10,
        device=device,
    )
    assert result.num_muscles == 39
    soft, stiff = result.conditions

    for cond in (soft, stiff):
        assert np.all(np.isfinite(cond.particles_final))
        assert cond.num_tetrahedra > 0
        assert 0.1 < cond.mean_tet_vol_ratio < 1.0
        assert cond.graphed_substeps_per_s > 0.0

    # Softer Neo-Hookean object compresses further and permits deeper finger flexion.
    assert soft.mean_tet_vol_ratio < stiff.mean_tet_vol_ratio
    assert soft.p10_tet_vol_ratio < stiff.p10_tet_vol_ratio
    assert stiff.mean_flex_qpos_rad < soft.mean_flex_qpos_rad

    # Isometric arrest at longer wrapped MTU length elevates active Hill muscle tension.
    assert stiff.mean_flexor_length_m > soft.mean_flexor_length_m
    assert stiff.sum_flexor_tension_n > soft.sum_flexor_tension_n


def test_leg_mpm_granular_sand_sinkage_and_propulsion_loss() -> None:
    device = _cuda_device()
    result = run_leg_granular_sand_showcase(
        substrates=(
            ("rigid_ground", 0.80, 0.0),
            ("packed_sand_mpm", 0.85, 8.0e6),
            ("loose_sand_mpm", 0.48, 1.5e6),
        ),
        num_frames=35,
        voxel_size=0.04,
        particles_per_cell=2.2,
        mpm_max_iterations=30,
        device=device,
    )
    assert result.num_muscles == 80
    rigid, packed, loose = result.conditions

    for cond in (packed, loose):
        assert cond.sand_particles_final is not None
        assert np.all(np.isfinite(cond.sand_particles_final))
        assert float(cond.sand_particles_final[:, 2].min()) > -0.22
        assert cond.peak_mpm_grf_n > 500.0

    # Yielding continuum sand produces monotonic foot sinkage and absorbs push-off height.
    assert loose.min_foot_z_m < packed.min_foot_z_m < rigid.min_foot_z_m
    assert rigid.max_pelvis_z_m > packed.max_pelvis_z_m
    assert rigid.max_pelvis_z_m > loose.max_pelvis_z_m


def test_hand_tactile_hydroelastic_sensing_and_compliance_law() -> None:
    device = _cuda_device()
    result = run_hand_tactile_grasp_showcase(
        object_stiffnesses_pa_per_m=(
            ("compliant_handle_1e8", 1.0e8),
            ("rigid_handle_4e8", 4.0e8),
        ),
        activation_levels=(0.0, 0.25, 0.50, 1.0),
        substeps_per_level=70,
        batch_world_counts=(1, 16),
        device=device,
    )
    assert result.num_muscles == 39
    assert result.taxels_per_hand == 1125
    compliant, rigid = result.conditions

    for cond in (compliant, rigid):
        assert cond.per_digit_peak_mm["middle"][0] == 0.0
        assert cond.per_digit_peak_mm["index"][-1] > 1.0
        assert cond.per_digit_peak_mm["middle"][-1] > 1.0
        assert (
            cond.per_digit_peak_mm["middle"][-1] > cond.per_digit_peak_mm["middle"][2]
        )
        assert cond.per_digit_hit_count["middle"][-1] > 50

    # Hydroelastic pressure balance: stiffer object shifts more indentation into the compliant pad.
    mid_ratio_50 = (
        rigid.per_digit_peak_mm["middle"][2] / compliant.per_digit_peak_mm["middle"][2]
    )
    assert 1.50 <= mid_ratio_50 <= 1.75
    assert (
        rigid.per_digit_peak_mm["middle"][-1]
        > compliant.per_digit_peak_mm["middle"][-1]
    )

    assert len(result.batch_scaling) == 2
    assert (
        result.batch_scaling[1].phys_plus_tactile_rl_50hz_env_substeps_per_s
        > result.batch_scaling[0].phys_plus_tactile_rl_50hz_env_substeps_per_s
    )
