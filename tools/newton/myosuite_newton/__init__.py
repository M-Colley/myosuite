# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Shared-cfg Newton ``SolverMuJoCo`` runner and benchmark suite for MyoSuite."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from myosuite.integrations.newton import IndexMapping, NewtonAccessor, resolve_env_xml

if TYPE_CHECKING:
    from myosuite_newton.showcase import (
        ClosedLoopSandWalkResult,
        HandSoftObjectResult,
        HandTactileGraspResult,
        LegGranularSandResult,
        render_hand_tactile_figure,
        render_showcase_figures,
        run_closed_loop_sand_walk_showcase,
        run_hand_soft_object_showcase,
        run_hand_tactile_grasp_showcase,
        run_leg_granular_sand_showcase,
    )
    from myosuite_newton.sim import (
        NewtonManagerBasedRlEnv,
        NewtonSimulation,
        make_newton_env,
        make_newton_vec_env,
    )

__all__ = [
    "ClosedLoopSandWalkResult",
    "HandSoftObjectResult",
    "HandTactileGraspResult",
    "IndexMapping",
    "LegGranularSandResult",
    "NewtonAccessor",
    "NewtonManagerBasedRlEnv",
    "NewtonSimulation",
    "make_newton_env",
    "make_newton_vec_env",
    "render_hand_tactile_figure",
    "render_showcase_figures",
    "resolve_env_xml",
    "run_closed_loop_sand_walk_showcase",
    "run_hand_soft_object_showcase",
    "run_hand_tactile_grasp_showcase",
    "run_leg_granular_sand_showcase",
]


def __getattr__(name: str) -> Any:
    if name in {
        "NewtonManagerBasedRlEnv",
        "NewtonSimulation",
        "make_newton_env",
        "make_newton_vec_env",
    }:
        import importlib

        sim_mod = importlib.import_module("myosuite_newton.sim")
        return getattr(sim_mod, name)
    if name in {
        "ClosedLoopSandWalkResult",
        "HandSoftObjectResult",
        "HandTactileGraspResult",
        "LegGranularSandResult",
        "render_hand_tactile_figure",
        "render_showcase_figures",
        "run_closed_loop_sand_walk_showcase",
        "run_hand_soft_object_showcase",
        "run_hand_tactile_grasp_showcase",
        "run_leg_granular_sand_showcase",
    }:
        import importlib

        showcase_mod = importlib.import_module("myosuite_newton.showcase")
        return getattr(showcase_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
