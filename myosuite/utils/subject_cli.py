# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Command-line parsing of subject scaling and muscle strength arguments.

Shared by ``scripts/train_mjlab.py``, ``scripts/train_sb3.py`` and
``scripts/eval_mjlab_policy.py`` (mirroring :mod:`myosuite.utils.feature_cli`):

============================  =========================================================
``--scales SPEC``             Uniform positive float (``0.85``), JSON object
                              (``'{"femur_r": 1.08}'``), JSON file, or OpenSim
                              ScaleSet / ``.osim`` file path.
``--total-mass KG``           Target subject mass in kg (positive float).
``--strength SPEC``           ``nominal``, ``mass-proportional``, positive float,
                              JSON mapping/list of per-actuator factors, or JSON file.
``--no-scale-min-height``     Keep nominal ``min_height`` instead of scaling it with
                              standing COM height.
============================  =========================================================
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

_STRENGTH_KEYWORDS = {
    "nominal": "nominal",
    "mass": "mass-proportional",
    "mass-proportional": "mass-proportional",
}


def parse_scales_arg(text: str) -> dict[str, Any] | str | float:
    """Parse one ``--scales`` CLI value into a ``scales`` kwarg for ``make_env``."""
    raw = text.strip()
    if not raw:
        raise ValueError("--scales cannot be empty.")
    try:
        val = float(raw)
    except ValueError:
        pass
    else:
        if not math.isfinite(val) or val <= 0:
            raise ValueError(f"--scales must be positive and finite, got {text!r}.")
        return val
    if raw.startswith("{"):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as err:
            raise ValueError(f"--scales: invalid JSON {raw!r}") from err
        if not isinstance(parsed, dict):
            raise ValueError(f"--scales: expected JSON object, got {raw!r}.")
        return parsed
    path = Path(raw)
    if path.suffix.lower() == ".json":
        if not path.is_file():
            raise FileNotFoundError(f"--scales JSON file not found: {path}")
        parsed = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(parsed, dict) and "scales" in parsed and len(parsed) <= 3:
            parsed = parsed["scales"]
        if isinstance(parsed, (int, float)) and not isinstance(parsed, bool):
            return parse_scales_arg(str(parsed))
        if isinstance(parsed, dict):
            return parsed
        raise ValueError(f"--scales JSON file {path} must hold a mapping or number.")
    return raw


def parse_total_mass_arg(text: str) -> float:
    """Parse one ``--total-mass`` CLI value [kg]."""
    try:
        val = float(text.strip())
    except ValueError as err:
        raise ValueError(
            f"--total-mass must be a positive number, got {text!r}."
        ) from err
    if not math.isfinite(val) or val <= 0:
        raise ValueError(f"--total-mass must be positive and finite, got {text!r}.")
    return val


def parse_strength_arg(text: str) -> dict[str, float] | list[float] | str | float:
    """Parse one ``--strength`` CLI value into a ``strength`` kwarg for ``make_env``."""
    raw = text.strip()
    if not raw:
        raise ValueError("--strength cannot be empty.")
    mode = _STRENGTH_KEYWORDS.get(raw.lower())
    if mode is not None:
        return mode
    try:
        val = float(raw)
    except ValueError:
        pass
    else:
        if not math.isfinite(val) or val <= 0:
            raise ValueError(f"--strength must be positive and finite, got {text!r}.")
        return val
    if raw.startswith(("{", "[")):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as err:
            raise ValueError(f"--strength: invalid JSON {raw!r}") from err
        if isinstance(parsed, (dict, list)):
            return parsed
        raise ValueError(f"--strength: expected JSON object or list, got {raw!r}.")
    path = Path(raw)
    if path.is_file():
        return str(path)
    raise ValueError(
        f"--strength {text!r}: expected 'nominal', 'mass-proportional', a positive "
        "number, a JSON mapping/list, or an existing JSON file."
    )


def parse_subject_args(argv: list[str]) -> tuple[dict[str, Any], list[str]]:
    """Strip subject flags (``--scales``, ``--total-mass``, ``--strength``) from *argv*.

    Args:
        argv: Command-line arguments (without the program name).

    Returns:
        ``(subject_kwargs, rest)``: task kwargs ready for ``make_env`` /
        ``rebuild_twin_cfg``, and the remaining arguments.
    """
    subject: dict[str, Any] = {}
    rest: list[str] = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("--scales", "--total-mass", "--strength"):
            if i + 1 >= len(argv):
                raise ValueError(f"{arg} requires a value.")
            val = argv[i + 1]
            i += 2
            if arg == "--scales":
                subject["scales"] = parse_scales_arg(val)
            elif arg == "--total-mass":
                subject["total_mass"] = parse_total_mass_arg(val)
            else:
                subject["strength"] = parse_strength_arg(val)
        elif arg.startswith("--scales="):
            subject["scales"] = parse_scales_arg(arg.partition("=")[2])
            i += 1
        elif arg.startswith("--total-mass="):
            subject["total_mass"] = parse_total_mass_arg(arg.partition("=")[2])
            i += 1
        elif arg.startswith("--strength="):
            subject["strength"] = parse_strength_arg(arg.partition("=")[2])
            i += 1
        elif arg == "--no-scale-min-height":
            subject["scale_min_height"] = False
            i += 1
        else:
            rest.append(arg)
            i += 1
    return subject, rest


def format_subject_summary(subject: dict[str, Any]) -> str:
    """Compact human-readable description of active subject kwargs for CLI logs."""
    parts: list[str] = []
    if subject.get("scales") is not None:
        parts.append(f"scales={subject['scales']!r}")
    if subject.get("total_mass") is not None:
        parts.append(f"total_mass={subject['total_mass']} kg")
    if subject.get("strength") is not None:
        parts.append(f"strength={subject['strength']!r}")
    if subject.get("scale_min_height") is False:
        parts.append("scale_min_height=False")
    return ", ".join(parts)
