# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Subject scaling, muscle strength, and scaled clip fingerprinting on ``myoMimic-v0``."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import mujoco
import numpy as np
import pytest

pytest.importorskip("myo_sim.scaling")

from myosuite import make_env  # noqa: E402
from myosuite.core.muscle_conditions import _peak_force  # noqa: E402
from myosuite.core.muscle_strength import strength_factor_from_body_mass  # noqa: E402
from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: E402
    compiled_body,
    kinematic_fingerprint,
    subject_models,
)
from myosuite.envs.myo.tasks.mimic.tracking.motion import (  # noqa: E402
    write_synthetic_clip,
)
from myosuite.utils.checkpoint_manifest import (  # noqa: E402
    check_contract,
    manifest_subject_kwargs,
    write_manifest,
)

pytestmark = pytest.mark.tier1


def _load_retarget_instanthmr_script() -> ModuleType:
    script = (
        Path(__file__).resolve().parents[2]
        / "scripts"
        / "mimic"
        / "retarget_instanthmr.py"
    )
    spec = importlib.util.spec_from_file_location("retarget_instanthmr_cli", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_scaled_mimic_matches_scaled_clip_and_rejects_mismatched_fingerprints(
    tmp_path: Path,
) -> None:
    subject = {"scales": 0.92, "total_mass": 62.0, "strength": "mass-proportional"}
    scene_m, body_m, scaled_fp = subject_models("myofullbody", True, **subject)
    nominal_m = compiled_body("myofullbody")
    assert scaled_fp != kinematic_fingerprint("myofullbody")

    scaled_clip = tmp_path / "scaled_walk.npz"
    nominal_clip = tmp_path / "nominal_walk.npz"
    write_synthetic_clip(
        scaled_clip,
        body_m,
        seconds=1.2,
        speed=0.8,
        amp=0.1,
        seed=0,
        fingerprint=scaled_fp,
    )
    write_synthetic_clip(
        nominal_clip, nominal_m, seconds=1.2, speed=0.8, amp=0.1, seed=0
    )

    # Matching scaled env loads the scaled clip, scales mass/strength, and steps cleanly.
    env = make_env(
        "myoMimic-v0",
        overrides={"motion.clips": str(scaled_clip)},
        **subject,
    )
    try:
        assert env.unwrapped.model.body_mass.sum() == pytest.approx(62.0)
        expected_ratio = strength_factor_from_body_mass(
            62.0, float(nominal_m.body_mass.sum())
        )
        muscles = nominal_m.actuator_gaintype == mujoco.mjtGain.mjGAIN_MUSCLE
        np.testing.assert_allclose(
            _peak_force(env.unwrapped.model)[muscles] / _peak_force(nominal_m)[muscles],
            expected_ratio,
            rtol=1e-6,
        )
        obs1, _ = env.reset(seed=7, options={"clip": 0})
        obs2, _ = env.reset(seed=7, options={"clip": 0})
        np.testing.assert_array_equal(obs1, obs2)
        assert obs1.dtype == np.float32 and np.all(np.isfinite(obs1))
        step_out = env.step(np.full(env.action_space.shape, 0.1, dtype=np.float32))
        assert len(step_out) == 5 and np.all(np.isfinite(step_out[0]))
        np.testing.assert_array_equal(env.unwrapped.model.body_pos, scene_m.body_pos)
    finally:
        env.close()

    # Nominal env rejects the scaled clip; scaled env rejects the nominal clip.
    nom_env = make_env("myoMimic-v0", overrides={"motion.clips": str(scaled_clip)})
    try:
        with pytest.raises(ValueError, match="kinematic fingerprint"):
            _ = nom_env.unwrapped.motion
    finally:
        nom_env.close()

    bad_scaled = make_env(
        "myoMimic-v0", overrides={"motion.clips": str(nominal_clip)}, **subject
    )
    try:
        with pytest.raises(ValueError, match="kinematic fingerprint"):
            _ = bad_scaled.unwrapped.motion
    finally:
        bad_scaled.close()

    # Checkpoint manifest records and verifies scaled myoMimic-v0 provenance.
    write_manifest(tmp_path, "myoMimic-v0", **subject)
    assert manifest_subject_kwargs(tmp_path) == subject
    assert check_contract("myoMimic-v0", tmp_path, **subject, strict=True)
    with pytest.raises(ValueError, match="nominal body"):
        check_contract("myoMimic-v0", tmp_path, strict=True)


def test_instanthmr_scaled_clip_loads_directly_into_myo_mimic(tmp_path: Path) -> None:
    sample = Path(__file__).resolve().parent / "data" / "instanthmr_mhr70_sample.npz"
    if not sample.is_file():
        pytest.skip("instanthmr_mhr70_sample.npz fixture unavailable")
    cli = _load_retarget_instanthmr_script()
    out_root = tmp_path / "retargeted"
    rc = cli.main(
        [
            str(sample),
            "--model",
            "myofullbody",
            "--out-root",
            str(out_root),
            "--dataset",
            "subj_full",
            "--scale",
            "--body-mass",
            "72.0",
            "--workers",
            "1",
        ]
    )
    assert rc == 0
    ds_dir = out_root / "subj_full"
    scales_json = ds_dir / "subject_scales.json"
    clip_npz = ds_dir / "instanthmr_mhr70_sample.npz"
    assert scales_json.is_file() and clip_npz.is_file()

    env = make_env(
        "myoMimic-v0",
        scales=scales_json,
        total_mass=72.0,
        strength="mass-proportional",
        overrides={"motion.clips": str(clip_npz)},
    )
    try:
        assert env.unwrapped.model.body_mass.sum() == pytest.approx(72.0)
        obs, _ = env.reset(seed=0, options={"clip": 0})
        assert obs.dtype == np.float32 and np.all(np.isfinite(obs))
        next_obs, rew, _, _, _ = env.step(
            np.full(env.action_space.shape, 0.05, dtype=np.float32)
        )
        assert np.all(np.isfinite(next_obs)) and np.isfinite(rew)
    finally:
        env.close()
