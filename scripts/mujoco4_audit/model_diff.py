"""Compare the compiled ``mjModel`` of every registered CPU env between two MuJoCo versions.

``dump`` builds each env and stores every numeric ``mjModel`` array plus the ``opt`` and ``stat``
fields. Arrays with more than ``--max-size`` entries (meshes, textures, height fields) are stored
as a hash. ``compare`` lists the fields that differ, in how many envs, and by how much. This
catches compile-time changes such as contact-pair ``solref`` mixing (4.0.0, commit 432376a59),
inertia bounding, tendon spring lengths, or actuator constants.

    python -P scripts/mujoco4_audit/model_diff.py dump --out runs/model/3.17.0
    python -P scripts/mujoco4_audit/model_diff.py dump --out runs/model/4.0.1
    python -P scripts/mujoco4_audit/model_diff.py compare runs/model/3.17.0 runs/model/4.0.1 --md runs/model.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def model_fields(m, max_size: int) -> dict[str, np.ndarray]:
    out = {}
    for obj, prefix in ((m, ""), (m.opt, "opt."), (m.stat, "stat.")):
        for name in dir(obj):
            if name.startswith("_"):
                continue
            try:
                val = getattr(obj, name)
            except Exception:  # noqa: BLE001  # some properties raise on models without that element
                continue
            if callable(val) or isinstance(val, (str, bytes)):
                continue
            arr = (
                np.asarray(val)
                if np.isscalar(val) or isinstance(val, np.ndarray)
                else None
            )
            if arr is None or arr.dtype == object:
                continue
            if arr.size > max_size:
                out[f"{prefix}{name}#sha1"] = np.frombuffer(
                    hashlib.sha1(np.ascontiguousarray(arr).tobytes()).digest(),
                    dtype=np.uint8,
                )
            else:
                out[prefix + name] = arr
    return out


def cmd_dump(args: argparse.Namespace) -> None:
    import mujoco

    import myosuite
    from myosuite import make_env

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    failed = {}
    for env_id in args.env_ids or sorted(myosuite.myosuite_env_suite):
        try:
            env = make_env(env_id)
            np.savez_compressed(
                out / f"{env_id}.npz",
                **model_fields(env.unwrapped.model, args.max_size),
            )
            env.close()
        except Exception as exc:  # noqa: BLE001  # record and continue
            failed[env_id] = f"{type(exc).__name__}: {exc}"[:300]
            print(f"[fail] {env_id}: {exc}", file=sys.stderr)
    (out / "index.json").write_text(
        json.dumps({"mujoco": mujoco.__version__, "failed": failed}, indent=1)
    )


def cmd_compare(args: argparse.Namespace) -> None:
    da, db = Path(args.a), Path(args.b)
    ia, ib = (json.loads((x / "index.json").read_text()) for x in (da, db))
    stats: dict[str, dict] = {}
    only_a, only_b, n_env = set(), set(), 0
    for fa in sorted(da.glob("*.npz")):
        fb = db / fa.name
        if not fb.exists():
            continue
        n_env += 1
        A, B = np.load(fa), np.load(fb)
        only_a |= set(A.files) - set(B.files)
        only_b |= set(B.files) - set(A.files)
        for key in set(A.files) & set(B.files):
            a, b = A[key], B[key]
            if a.shape != b.shape:
                d, r = float("inf"), float("inf")
            elif np.array_equal(a, b, equal_nan=True):
                continue
            else:
                a64, b64 = a.astype(np.float64), b.astype(np.float64)
                diff = np.abs(a64 - b64)
                d = float(np.nanmax(diff))
                r = float(np.nanmax(diff / np.maximum(np.abs(a64), 1e-12)))
            s = stats.setdefault(
                key, {"envs": 0, "abs": 0.0, "rel": 0.0, "example": fa.stem}
            )
            s["envs"] += 1
            if d > s["abs"]:
                s["abs"], s["example"] = d, fa.stem
            s["rel"] = max(s["rel"], r)
    lines = [
        f"### Compiled mjModel fields: MuJoCo {ia['mujoco']} vs {ib['mujoco']} ({n_env} registered CPU envs)",
        "",
        "| Field | Envs that differ | max abs diff | max rel diff | Env with the largest diff |",
        "|---|---:|---:|---:|---|",
    ]
    for key, s in sorted(stats.items(), key=lambda kv: (-kv[1]["envs"], kv[0])):
        lines.append(
            f"| `{key}` | {s['envs']} | {s['abs']:.3g} | {s['rel']:.3g} | `{s['example']}` |"
        )
    if only_a:
        lines += [
            "",
            f"Fields only in {ia['mujoco']}: "
            + ", ".join(f"`{k}`" for k in sorted(only_a)),
        ]
    if only_b:
        lines += [
            "",
            f"Fields only in {ib['mujoco']}: "
            + ", ".join(f"`{k}`" for k in sorted(only_b)),
        ]
    for label, idx in ((ia["mujoco"], ia), (ib["mujoco"], ib)):
        if idx["failed"]:
            lines += [
                "",
                f"Envs that failed to build on {label}: "
                + ", ".join(f"`{e}`" for e in idx["failed"]),
            ]
    text = "\n".join(lines) + "\n"
    if args.md:
        Path(args.md).write_text(text, newline="\n")
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(required=True)
    d = sub.add_parser("dump")
    d.add_argument("--out", required=True)
    d.add_argument("--env-ids", nargs="*")
    d.add_argument(
        "--max-size", type=int, default=50_000, help="hash arrays with more entries"
    )
    d.set_defaults(func=cmd_dump)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--md")
    c.set_defaults(func=cmd_compare)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
