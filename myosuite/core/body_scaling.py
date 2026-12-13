# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Compatibility facade and task helpers for myo_sim subject scaling and strength."""

from __future__ import annotations

import importlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any, TypeGuard

import mujoco
import numpy as np
from numpy.typing import ArrayLike

from myosuite.core.muscle_strength import (
    scale_muscle_strength_spec,
    strength_factor_from_body_mass,
)
from myosuite.core.retargeting import retarget

Scales = Mapping[str, Any] | str | os.PathLike[str] | float
Strength = (
    str | os.PathLike[str] | float | Sequence[float] | np.ndarray | Mapping[str, float]
)

_STRENGTH_MODES = {
    "nominal": "nominal",
    "mass": "mass-proportional",
    "mass-proportional": "mass-proportional",
}


def _library(module: str = "scaling") -> ModuleType:
    try:
        return importlib.import_module(f"myo_sim.{module}")
    except ModuleNotFoundError as exc:
        if exc.name != f"myo_sim.{module}":
            raise
        raise ImportError(
            "Subject scaling requires myo_sim's scaling API (myo_sim PR #149). "
            "Install a myo_sim build containing that API; published 0.2.5 lacks it."
        ) from exc


def _is_scalar(
    value: Any,
) -> TypeGuard[int | float | np.integer[Any] | np.floating[Any]]:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    )


def _resolve_scales(
    spec: mujoco.MjSpec, scales: Scales | None
) -> Mapping[str, Any] | str | os.PathLike[str]:
    if scales is None:
        return {}
    if _is_scalar(scales):
        factor = float(scales)
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError(
                f"Uniform scale factor must be positive and finite, got {scales}."
            )
        roots = [
            b
            for b in spec.worldbody.bodies
            if any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in b.joints)
        ] or list(spec.worldbody.bodies)
        root_scales = {b.name: factor for b in roots if b.name}
        return inherited_scales(spec, root_scales)
    if isinstance(scales, (str, os.PathLike)):
        path = Path(scales)
        if path.suffix.lower() == ".json":
            if not path.is_file():
                raise FileNotFoundError(f"Scale JSON file not found: {path}")
            parsed = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict) and "scales" in parsed and len(parsed) <= 3:
                parsed = parsed["scales"]
            return _resolve_scales(spec, parsed)
        return scales
    if isinstance(scales, Mapping):
        return scales
    raise ValueError(f"Unsupported scales specification: {type(scales).__name__}.")


def scale_spec(
    spec: mujoco.MjSpec,
    scales: Scales | None = None,
    *,
    total_mass: float | None = None,
) -> mujoco.MjSpec:
    """Return a scaled copy, preserving the source spec and element order.

    Args:
        spec: Nominal source model.
        scales: Uniform positive factor, body-name mapping, point correspondences,
            or an OpenSim scale file.
        total_mass: Optional target mass of the selected subject trees, in kg.

    Returns:
        The independent specification returned by ``myo_sim.scale_spec``.
    """
    return _library().scale_spec(
        spec, _resolve_scales(spec, scales), total_mass=total_mass
    )


def scale_model(
    spec: mujoco.MjSpec,
    scales: Scales | None = None,
    *,
    total_mass: float | None = None,
) -> mujoco.MjModel:
    """Compile a scaled copy using myo_sim's scaling rules.

    Args:
        spec: Nominal source model, which remains unchanged.
        scales: Uniform positive factor, body-name mapping, point correspondences,
            or an OpenSim scale file.
        total_mass: Optional target subject mass in kg.

    Returns:
        The compiled scaled model.
    """
    return scale_spec(spec, scales, total_mass=total_mass).compile()


def inherited_scales(spec: mujoco.MjSpec, scales: Mapping[str, Any]) -> dict[str, Any]:
    """Propagate listed ancestor factors down the subject body trees via ``myo_sim``."""
    return _library().inherited_scales(spec, scales)


def _subject_mass(model: mujoco.MjModel) -> float:
    """Total mass [kg] of articulated trees in *model* (excludes static world scenery)."""
    if model.njnt > 0:
        articulated_roots = {
            int(model.body_rootid[int(model.jnt_bodyid[j])]) for j in range(model.njnt)
        }
        mask = np.isin(model.body_rootid, list(articulated_roots))
        mass = float(model.body_mass[mask].sum())
        if mass > 0:
            return mass
    return float(model.body_mass[1:].sum())


def _load_strength_file(path: Path) -> Any:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "factors" in data and len(data) <= 3:
        return data["factors"]
    return data


def _resolve_strength_factors(
    spec: mujoco.MjSpec,
    strength: Strength,
    *,
    nominal_mass: float | None = None,
) -> float | np.ndarray | None:
    if isinstance(strength, (str, os.PathLike)):
        text = os.fspath(strength)
        mode = _STRENGTH_MODES.get(text.strip().lower())
        if mode == "nominal":
            return None
        if mode == "mass-proportional":
            if nominal_mass is None:
                raise ValueError(
                    "nominal_mass is required for mass-proportional muscle strength."
                )
            scaled_mass = _subject_mass(spec.copy().compile())
            factor = strength_factor_from_body_mass(scaled_mass, nominal_mass)
            return None if np.isclose(factor, 1.0, rtol=0.0, atol=1e-12) else factor
        path = Path(text)
        if path.is_file():
            return _resolve_strength_factors(
                spec, _load_strength_file(path), nominal_mass=nominal_mass
            )
        raise ValueError(
            f"Unknown strength specification {text!r}; expected 'nominal', "
            "'mass-proportional', a positive number, a mapping/sequence, or a JSON file."
        )
    if _is_scalar(strength):
        factor = float(strength)
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError(
                f"Strength factor must be positive and finite, got {strength}."
            )
        return factor
    if isinstance(strength, Mapping):
        model = spec.copy().compile()
        names = [model.actuator(i).name for i in range(model.nu)]
        index = {name: i for i, name in enumerate(names)}
        factors = np.ones(model.nu, dtype=np.float64)
        for name, val in strength.items():
            if name not in index:
                raise KeyError(f"Unknown actuator {name!r} in strength mapping.")
            if not _is_scalar(val):
                raise ValueError(
                    f"Strength factor for {name!r} must be numeric, got {val!r}."
                )
            factors[index[name]] = float(val)
        return factors
    if isinstance(strength, (Sequence, np.ndarray)):
        return np.asarray(strength, dtype=np.float64)
    raise ValueError(f"Unsupported strength specification: {type(strength).__name__}.")


def apply_subject_to_spec(
    spec: mujoco.MjSpec,
    *,
    scales: Scales | None = None,
    total_mass: float | None = None,
    strength: Strength | None = None,
) -> mujoco.MjSpec:
    """Return a subject-scaled and/or strength-calibrated copy of *spec*.

    Delegates geometric/mass scaling to :func:`scale_spec` (``myo_sim.scaling``) and
    muscle force scaling to :func:`~myosuite.core.muscle_strength.scale_muscle_strength_spec`
    (``myo_sim.physics.muscle_strength``), leaving *spec* unchanged.

    Args:
        spec: Nominal source model.
        scales: Optional geometric scaling (uniform factor, per-body mapping,
            point correspondences, or OpenSim ScaleSet/``.osim`` path).
        total_mass: Optional target subject mass in kg.
        strength: Optional muscle strength rule (``"nominal"``, ``"mass-proportional"``,
            positive scalar, per-actuator mapping/sequence, or JSON file path).

    Returns:
        An independent ``MjSpec`` with the requested subject transforms applied.
    """
    strength_mode = (
        _STRENGTH_MODES.get(os.fspath(strength).strip().lower())
        if isinstance(strength, (str, os.PathLike))
        else None
    )
    nominal_mass: float | None = None
    if strength_mode == "mass-proportional":
        nominal_mass = _subject_mass(spec.copy().compile())

    if scales is not None or total_mass is not None:
        out = scale_spec(spec, scales, total_mass=total_mass)
    else:
        out = spec.copy()

    if strength is not None and strength_mode != "nominal":
        factors = _resolve_strength_factors(out, strength, nominal_mass=nominal_mass)
        if factors is not None:
            scale_muscle_strength_spec(out, factors)
    return out


def standing_com_height(model: mujoco.MjModel, key_index: int = 2) -> float:
    """World-Z centre of mass of *model* in keyframe *key_index* (fallback ``qpos0``)."""
    data = mujoco.MjData(model)
    if 0 <= key_index < model.nkey:
        data.qpos[:] = model.key_qpos[key_index]
    else:
        data.qpos[:] = model.qpos0
    mujoco.mj_kinematics(model, data)
    total = float(model.body_mass.sum())
    if total <= 0.0:
        return 0.0
    return float(np.dot(model.body_mass, data.xipos[:, 2]) / total)


def scaled_min_height(
    nominal_com_z: float, subject_com_z: float, min_height: float
) -> float:
    """Scale a nominal fall-height threshold proportionally to standing COM height."""
    if nominal_com_z <= 0.0 or subject_com_z <= 0.0:
        return float(min_height)
    return float(min_height) * (float(subject_com_z) / float(nominal_com_z))


def _plain_scales(scales: Scales) -> dict[str, Any] | str | float:
    if _is_scalar(scales):
        return float(scales)
    if isinstance(scales, (str, os.PathLike)):
        return os.fspath(scales)
    if not isinstance(scales, Mapping):
        raise ValueError(f"Unsupported scales specification: {type(scales).__name__}.")
    return {
        body: [np.asarray(v, dtype=float).tolist() for v in value]
        if isinstance(value, (tuple, list))
        and len(value) == 2
        and np.ndim(value[0]) == 2
        else np.asarray(value, dtype=float).tolist()
        for body, value in scales.items()
    }


def _plain_strength(strength: Strength) -> dict[str, float] | list[float] | str | float:
    if isinstance(strength, (str, os.PathLike)):
        text = os.fspath(strength)
        mode = _STRENGTH_MODES.get(text.strip().lower())
        return mode if mode is not None else text
    if _is_scalar(strength):
        return float(strength)
    if isinstance(strength, Mapping):
        return {str(k): float(v) for k, v in strength.items()}
    return [float(x) for x in np.asarray(strength, dtype=float).tolist()]


def _model_digest(model: mujoco.MjModel) -> str:
    return _library().model_digest(model)


def _factors(scale: float | ArrayLike) -> np.ndarray:
    return _library()._factors(scale)


def __getattr__(name: str) -> Any:
    if name == "_scale_spec":
        return scale_spec
    raise AttributeError(name)


__all__ = [
    "Scales",
    "Strength",
    "apply_subject_to_spec",
    "inherited_scales",
    "retarget",
    "scale_model",
    "scale_spec",
    "scaled_min_height",
    "standing_com_height",
]
