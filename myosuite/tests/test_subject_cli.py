# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Unit tests for ``myosuite.utils.subject_cli``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from myosuite.utils.subject_cli import (
    format_subject_summary,
    parse_scales_arg,
    parse_strength_arg,
    parse_subject_args,
)

pytestmark = pytest.mark.tier1


def test_parse_subject_args_extracts_all_flags(tmp_path: Path) -> None:
    strength_file = tmp_path / "mvc.json"
    strength_file.write_text(json.dumps({"soleus_r": 1.15}), encoding="utf-8")

    subject, rest = parse_subject_args(
        [
            "--env.scene.num-envs",
            "1024",
            "--scales",
            "0.82",
            "--total-mass=50.5",
            "--strength",
            str(strength_file),
            "--no-scale-min-height",
            "--agent.max-iterations",
            "10",
        ]
    )
    assert rest == ["--env.scene.num-envs", "1024", "--agent.max-iterations", "10"]
    assert subject == {
        "scales": 0.82,
        "total_mass": 50.5,
        "strength": str(strength_file),
        "scale_min_height": False,
    }
    summary = format_subject_summary(subject)
    assert (
        "0.82" in summary
        and "50.5 kg" in summary
        and "scale_min_height=False" in summary
    )


def test_parse_scales_supports_json_dict_json_file_and_xml_path(tmp_path: Path) -> None:
    assert parse_scales_arg("1.15") == pytest.approx(1.15)
    assert parse_scales_arg('{"femur_r": 1.08}') == {"femur_r": 1.08}
    assert parse_scales_arg("subject_scale.xml") == "subject_scale.xml"

    json_file = tmp_path / "subject.json"
    json_file.write_text(
        json.dumps({"scales": {"femur_l": [1.0, 1.05, 1.0]}}), encoding="utf-8"
    )
    assert parse_scales_arg(str(json_file)) == {"femur_l": [1.0, 1.05, 1.0]}


def test_parse_strength_supports_modes_scalars_and_json() -> None:
    assert parse_strength_arg("nominal") == "nominal"
    assert parse_strength_arg("mass") == "mass-proportional"
    assert parse_strength_arg("mass-proportional") == "mass-proportional"
    assert parse_strength_arg("1.25") == pytest.approx(1.25)
    assert parse_strength_arg('{"soleus_r": 0.9}') == {"soleus_r": 0.9}
    assert parse_strength_arg("[1.0, 1.1]") == [1.0, 1.1]


@pytest.mark.parametrize(
    "argv, match",
    [
        (["--scales", "-0.5"], "positive and finite"),
        (["--scales", "{bad"], "invalid JSON"),
        (["--total-mass", "0"], "positive and finite"),
        (["--strength", "invalid_mode"], "expected 'nominal'"),
        (["--strength", "-1"], "positive and finite"),
        (["--scales"], "requires a value"),
    ],
)
def test_bad_subject_args_raise(argv: list[str], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        parse_subject_args(argv)
