"""Run the MuJoCo version audit of MyoSuite end to end and write one markdown report.

For each MuJoCo version this creates a uv venv with MyoSuite installed in editable mode and the
``mujoco`` pin overridden (``uv run --with`` cannot override the ``mujoco<4`` requirement of
MyoSuite and myo-sim). It then runs, in parallel across versions, the wrapped-tendon sweep
(``tendon_sweep.py``), the compiled-model dump (``model_diff.py``), the rollouts
(``rollout_diff.py``) and the CPU test suite. It compares the first version with each other
version, and each later version with the one before it.
Finished steps are skipped on a rerun; pass ``--force`` to redo them.

    python scripts/mujoco4_audit/run.py --work ../mujoco4-audit
    python scripts/mujoco4_audit/run.py --work ../mujoco4-audit --versions 3.17.0 4.0.1 --skip-pytest
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PYTEST_ARGS = [
    "-o",
    "addopts=",
    "myosuite/tests",
    "-m",
    "not slow and not mjlab",
    "-p",
    "no:cacheprovider",
    "-q",
]


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def venv_works(py: Path) -> bool:
    # A cleanup of the temp folder can delete package files and leave a venv that no longer
    # imports, so check the imports instead of the interpreter alone.
    probe = [str(py), "-P", "-c", "import numpy, mujoco, torch, myosuite"]
    return py.exists() and subprocess.run(probe, capture_output=True).returncode == 0


def setup_venv(work: Path, version: str, python: str) -> Path:
    venv = work / f"venv-{version}"
    py = venv_python(venv)
    if not venv_works(py):
        override = work / f"override-{version}.txt"
        override.write_text(f"mujoco=={version}\n")
        if not py.exists():
            subprocess.run(["uv", "venv", "--python", python, str(venv)], check=True)
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(py),
                "--reinstall",
                "--override",
                str(override),
                "-e",
                f"{REPO}[dev]",
                "onnx",
                "usd-core",
            ],
            check=True,
        )
    # Record the resolved packages, so that a difference between versions can be traced
    # to MuJoCo alone. The editable MyoSuite line holds a local path; the report header
    # gives its commit instead.
    freeze = subprocess.run(
        ["uv", "pip", "freeze", "--exclude-editable", "--python", str(py)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    (work / "runs" / f"freeze-{version}.txt").write_text(freeze, newline="\n")
    return py


def steps(
    py: Path, work: Path, version: str, pytest: bool
) -> list[tuple[Path, list[str]]]:
    """(marker file, command) per step; a step is done when its marker exists."""
    runs = work / "runs"
    out = [
        (
            runs / "tendon" / version / "index.json",
            [
                str(py),
                "-P",
                str(HERE / "tendon_sweep.py"),
                "sweep",
                "--out",
                str(runs / "tendon" / version),
            ],
        ),
        (
            runs / "model" / version / "index.json",
            [
                str(py),
                "-P",
                str(HERE / "model_diff.py"),
                "dump",
                "--out",
                str(runs / "model" / version),
            ],
        ),
        (
            runs / "rollout" / version / "index.json",
            [
                str(py),
                "-P",
                str(HERE / "rollout_diff.py"),
                "dump",
                "--out",
                str(runs / "rollout" / version),
            ],
        ),
    ]
    if pytest:
        out.append(
            (
                runs / f"pytest-{version}.xml",
                [
                    str(py),
                    "-m",
                    "pytest",
                    *PYTEST_ARGS,
                    f"--junitxml={runs / f'pytest-{version}.xml'}",
                ],
            )
        )
    return out


def run_parallel(
    jobs: list[tuple[str, list[tuple[Path, list[str]]]]], force: bool, work: Path
) -> None:
    """Run each version's steps in sequence and the versions in parallel threads."""
    env = os.environ | {"PYTHONWARNINGS": "ignore"}

    def run_version(version: str, seq: list[tuple[Path, list[str]]]) -> None:
        with open(work / "runs" / f"log-{version}.txt", "a") as log:
            for marker, cmd in seq:
                if force or not marker.exists():
                    # A failing test suite still writes its junit file; keep going either way.
                    subprocess.run(
                        cmd,
                        cwd=REPO,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=env,
                        check=False,
                    )

    with ThreadPoolExecutor(len(jobs)) as pool:
        list(pool.map(lambda job: run_version(*job), jobs))


def junit_outcomes(path: Path) -> dict[str, str]:
    out = {}
    for case in ET.parse(path).getroot().iter("testcase"):
        tags = {child.tag for child in case}
        outcome = next(
            (t for t in ("failure", "error", "skipped") if t in tags), "passed"
        )
        out[f"{case.get('classname')}::{case.get('name')}"] = outcome
    return out


def pytest_section(a: Path, b: Path, va: str, vb: str) -> str:
    oa, ob = junit_outcomes(a), junit_outcomes(b)
    kinds = ("passed", "failure", "error", "skipped")
    lines = [
        f"### CPU test suite (`pytest {' '.join(PYTEST_ARGS[:5])}`): MuJoCo {va} vs {vb}",
        "",
        "| Version | " + " | ".join(kinds) + " |",
        "|---|" + "---:|" * len(kinds),
    ]
    for v, o in ((va, oa), (vb, ob)):
        lines.append(
            f"| {v} | "
            + " | ".join(str(sum(x == k for x in o.values())) for k in kinds)
            + " |"
        )
    diff = sorted(k for k in oa.keys() | ob.keys() if oa.get(k) != ob.get(k))
    lines += ["", f"Tests whose outcome differs ({len(diff)}):", ""]
    lines += [f"- `{k}`: {oa.get(k, 'absent')} -> {ob.get(k, 'absent')}" for k in diff]
    return "\n".join(lines) + "\n"


def compare(work: Path, py: Path, va: str, vb: str) -> str:
    runs = work / "runs"
    parts = []
    for script, sub, extra in (
        (
            "tendon_sweep.py",
            "tendon",
            ["--csv", str(runs / f"tendon_{va}_vs_{vb}.csv")],
        ),
        ("model_diff.py", "model", []),
        ("rollout_diff.py", "rollout", []),
    ):
        md = runs / f"{sub}_{va}_vs_{vb}.md"
        subprocess.run(
            [
                str(py),
                "-P",
                str(HERE / script),
                "compare",
                str(runs / sub / va),
                str(runs / sub / vb),
                "--md",
                str(md),
                *extra,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        parts.append(md.read_text())
    ja, jb = runs / f"pytest-{va}.xml", runs / f"pytest-{vb}.xml"
    if ja.exists() and jb.exists():
        parts.append(pytest_section(ja, jb, va, vb))
    return "\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--work",
        type=Path,
        required=True,
        help="directory for venvs and results (outside the repo)",
    )
    ap.add_argument("--versions", nargs="+", default=["3.17.0", "4.0.1", "4.1.0"])
    ap.add_argument("--python", default="3.12")
    ap.add_argument("--skip-pytest", action="store_true")
    ap.add_argument("--force", action="store_true", help="redo finished steps")
    args = ap.parse_args()
    work = args.work.resolve()
    (work / "runs").mkdir(parents=True, exist_ok=True)
    pys = {v: setup_venv(work, v, args.python) for v in args.versions}
    run_parallel(
        [(v, steps(pys[v], work, v, not args.skip_pytest)) for v in args.versions],
        args.force,
        work,
    )
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=REPO,
        capture_output=True,
        text=True,
    ).stdout
    versions = subprocess.run(
        [
            str(pys[args.versions[-1]]),
            "-P",
            "-c",
            "import importlib.metadata as m; print(', '.join(f'{p} {m.version(p)}' for p in "
            "('myo-sim', 'musclemimic_models', 'numpy', 'torch')))",
        ],
        capture_output=True,
        text=True,
    ).stdout.strip()
    header = (
        f"MyoSuite `{commit.strip()}`, Python {args.python}, {platform.system()} {platform.machine()}, "
        f"{versions}.\n\n"
    )
    # Compare every version with the first one, and each later version with the one before it,
    # so a new release shows both its total change and its change against the last release.
    first, rest = args.versions[0], args.versions[1:]
    pairs = [(first, v) for v in rest] + list(zip(rest, rest[1:]))
    report = header + "\n".join(compare(work, pys[va], va, vb) for va, vb in pairs)
    (work / "report.md").write_text(report, newline="\n")
    print(f"wrote {work / 'report.md'}", file=sys.stderr)


if __name__ == "__main__":
    main()
