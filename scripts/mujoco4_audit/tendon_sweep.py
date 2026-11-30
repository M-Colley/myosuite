"""Sweep the wrapped muscle-tendon paths of every registered model and compare MuJoCo versions.

MuJoCo 4.0.0 changed the side-site rule for spatial tendons that wrap a sphere or cylinder
(changelog 4.0.0, commit a65050166). The tendon now takes the shortest path homotopic to
endpoint, side site, endpoint, and snaps off when an endpoint crosses the ray opposite the
side site. The same release changed wrap onset for spheres and cylinders (commit 8694cc9ce).

``sweep`` builds every registered CPU env, keeps one model per distinct tendon geometry, and
sweeps each hinge and slide joint over its range while the other joints stay at a posture
(``qpos0`` and seeded random postures). Joint-equality couplings (such as the knee) follow the
swept joint. It stores the length and the moment arm of every geom-wrapping tendon that the
joint moves. ``compare`` reads two sweeps and reports, per tendon, the largest length step,
discontinuities that appear or vanish, and the largest length and moment-arm differences.

A discontinuity is a step whose length change differs from the trapezoid integral of the
analytic moment arm (``mjData.ten_J``) by more than ``--tol-mm``. A smooth path stays below
1e-6 mm at the default grid, so the test separates jumps from moment-arm kinks.

Run ``sweep`` once per MuJoCo version (see ``run.py`` for the venv setup), then ``compare``:

    python -P scripts/mujoco4_audit/tendon_sweep.py sweep --out runs/tendon/3.17.0
    python -P scripts/mujoco4_audit/tendon_sweep.py sweep --out runs/tendon/4.0.1
    python -P scripts/mujoco4_audit/tendon_sweep.py compare runs/tendon/3.17.0 runs/tendon/4.0.1 \
        --md runs/tendon_wrap.md --csv runs/tendon_wrap.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GEOM_WRAPS = (4, 5)  # mjWRAP_SPHERE, mjWRAP_CYLINDER in MuJoCo 3.x and 4.x
EQ_JOINT = 2  # mjEQ_JOINT
HINGE, SLIDE = 3, 2  # mjJNT_HINGE, mjJNT_SLIDE


@dataclass
class Coupling:
    """Joint equality ``q1 - q1_0 = poly(q2 - q2_0)``; ``src`` is -1 for a locked joint."""

    dst: int
    src: int
    coef: np.ndarray


def _name(mujoco, m, obj, i: int) -> str:
    return mujoco.mj_id2name(m, obj, int(i)) or f"#{int(i)}"


def wrap_tendons(m) -> tuple[np.ndarray, np.ndarray]:
    """Return ids of tendons with a geom wrap and whether any of their geom wraps has a side site."""
    ids, side = [], []
    for t in range(m.ntendon):
        adr, num = m.tendon_adr[t], m.tendon_num[t]
        geom = np.isin(m.wrap_type[adr : adr + num], GEOM_WRAPS)
        if geom.any():
            ids.append(t)
            # For a geom wrap, wrap_prm holds the side-site id, or -1.
            side.append(bool((m.wrap_prm[adr : adr + num][geom] >= 0).any()))
    return np.array(ids, dtype=int), np.array(side, dtype=bool)


def couplings(m) -> list[Coupling]:
    out = []
    for e in range(m.neq):
        if m.eq_type[e] == EQ_JOINT and m.eq_active0[e]:
            src = int(m.eq_obj2id[e])
            out.append(
                Coupling(
                    dst=int(m.jnt_qposadr[m.eq_obj1id[e]]),
                    src=int(m.jnt_qposadr[src]) if src >= 0 else -1,
                    coef=np.array(m.eq_data[e, :5]),
                )
            )
    return out


def apply_couplings(
    qpos: np.ndarray, qpos0: np.ndarray, cps: list[Coupling], dq: dict[int, float]
) -> None:
    """Set coupled joints from their source joints and propagate ``d qpos / d q_swept`` in ``dq``."""
    for _ in range(2):  # two passes resolve a coupling whose source is itself coupled
        for c in cps:
            if c.src < 0:
                qpos[c.dst] = qpos0[c.dst] + c.coef[0]
                dq[c.dst] = 0.0
                continue
            x = qpos[c.src] - qpos0[c.src]
            qpos[c.dst] = qpos0[c.dst] + c.coef @ x ** np.arange(5)
            dq[c.dst] = (
                (c.coef[1:] * np.arange(1, 5)) @ x ** np.arange(4) * dq.get(c.src, 0.0)
            )


def _bytes(*arrays) -> bytes:
    # Round so that 1e-17 compiler noise (which differs between MuJoCo versions) does
    # not split identical models; adding 0.0 turns -0.0 into 0.0.
    flat = np.concatenate([np.ravel(np.asarray(a, dtype=np.float64)) for a in arrays])
    return (np.round(flat, 9) + 0.0).tobytes()


def fingerprint(mujoco, m, tendons: np.ndarray) -> str:
    """Hash of everything the wrapped tendon lengths depend on: paths, wrap objects, joints, bodies."""
    h = hashlib.sha1()
    for t in tendons:
        adr, num = m.tendon_adr[t], m.tendon_num[t]
        h.update(_name(mujoco, m, mujoco.mjtObj.mjOBJ_TENDON, t).encode())
        for w in range(adr, adr + num):
            h.update(_bytes([m.wrap_type[w], m.wrap_prm[w]]))
            if m.wrap_type[w] in GEOM_WRAPS:
                g = m.wrap_objid[w]
                h.update(_name(mujoco, m, mujoco.mjtObj.mjOBJ_GEOM, g).encode())
                h.update(_bytes(m.geom_size[g], m.geom_pos[g], m.geom_quat[g]))
            elif m.wrap_type[w] == 3:  # mjWRAP_SITE
                h.update(_bytes(m.site_pos[m.wrap_objid[w]]))
    for arr in (
        m.body_parentid,
        m.body_pos,
        m.body_quat,
        m.jnt_type,
        m.jnt_bodyid,
        m.jnt_axis,
        m.jnt_pos,
        m.jnt_range,
        m.qpos0,
        m.site_pos,
        m.site_bodyid,
    ):
        h.update(_bytes(arr))
    return h.hexdigest()[:12]


def sweep_model(mujoco, m, points: int, postures: int, seed: int) -> dict:
    """Sweep each independent hinge/slide joint and record lengths and moment arms of wrapping tendons."""
    tendons, side = wrap_tendons(m)
    cps = couplings(m)
    dependent = {c.dst for c in cps}
    joints = [
        j
        for j in range(m.njnt)
        if m.jnt_type[j] in (HINGE, SLIDE)
        and int(m.jnt_qposadr[j]) not in dependent
        and (m.jnt_limited[j] or m.jnt_type[j] == HINGE)
    ]
    rng = np.random.default_rng(seed)
    base = np.tile(m.qpos0, (postures, 1))
    for p in range(
        1, postures
    ):  # posture 0 is qpos0, the others are uniform within joint ranges
        for j in joints:
            lo, hi = m.jnt_range[j] if m.jnt_limited[j] else (-np.pi, np.pi)
            base[p, m.jnt_qposadr[j]] = rng.uniform(lo, hi)
    for p in range(postures):
        apply_couplings(base[p], m.qpos0, cps, {})

    # Sparse index of ten_J[t, dof]; index len(ten_J) points at an appended zero.
    nnz = int(m.ten_J_rowadr[-1] + m.ten_J_rownnz[-1]) if m.ntendon else 0
    sparse = np.full((m.ntendon, m.nv), nnz, dtype=int)
    for t in range(m.ntendon):
        a, n = m.ten_J_rowadr[t], m.ten_J_rownnz[t]
        sparse[t, m.ten_J_colind[a : a + n]] = np.arange(a, a + n)
    qadr2dof = {
        int(m.jnt_qposadr[j]): int(m.jnt_dofadr[j])
        for j in range(m.njnt)
        if m.jnt_type[j] in (HINGE, SLIDE)
    }

    d = mujoco.MjData(m)
    grids, pairs, lengths, arms = [], [], [], []
    for j in joints:
        qadr = int(m.jnt_qposadr[j])
        lo, hi = m.jnt_range[j] if m.jnt_limited[j] else (-np.pi, np.pi)
        grid = np.linspace(lo, hi, points)
        grids.append(grid)
        for p in range(postures):
            L = np.empty((points, len(tendons)))
            J = np.empty((points, len(tendons)))
            for i, q in enumerate(grid):
                d.qpos[:] = base[p]
                d.qpos[qadr] = q
                dq = {qadr: 1.0}
                apply_couplings(d.qpos, m.qpos0, cps, dq)
                mujoco.mj_kinematics(m, d)
                mujoco.mj_comPos(m, d)
                mujoco.mj_tendon(m, d)
                tj = np.append(d.ten_J, 0.0)
                moved = [
                    (qadr2dof[a], v)
                    for a, v in dq.items()
                    if v != 0.0 and a in qadr2dof
                ]
                dofs = np.array([k for k, _ in moved])
                rates = np.array([v for _, v in moved])
                L[i] = d.ten_length[tendons]
                # Total derivative dL/dq_swept, including coupled joints.
                J[i] = tj[sparse[np.ix_(tendons, dofs)]] @ rates
            moves = (np.ptp(L, axis=0) > 1e-9) | (np.abs(J).max(axis=0) > 1e-9)
            for k in np.flatnonzero(moves):
                pairs.append((p, j, tendons[k]))
                lengths.append(L[:, k])
                arms.append(-J[:, k])  # moment arm = -dL/dq
    on_tendon = m.actuator_trntype == 3  # mjTRN_TENDON
    return {
        "tendons": tendons,
        "sidesite": side,
        # Compiled constants that depend on tendon geometry or on mj_setConst.
        "act_tendon": np.where(on_tendon, m.actuator_trnid[:, 0], -1),
        "act_muscle": m.actuator_gaintype == 2,  # mjGAIN_MUSCLE
        "act_lengthrange": np.array(m.actuator_lengthrange),
        "act_gainprm": np.array(m.actuator_gainprm),
        "act_biasprm": np.array(m.actuator_biasprm),
        "act_acc0": np.array(m.actuator_acc0),
        "ten_lengthspring": np.array(m.tendon_lengthspring),
        "joints": np.array(joints, dtype=int),
        "grids": np.array(grids).reshape(len(joints), points),
        "postures": base,
        "pairs": np.array(pairs, dtype=int).reshape(-1, 3),
        "length": np.array(lengths).reshape(-1, points),
        "moment_arm": np.array(arms).reshape(-1, points),
    }


def cmd_sweep(args: argparse.Namespace) -> None:
    import mujoco

    import myosuite
    from myosuite import make_env

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env_ids = args.env_ids or sorted(myosuite.myosuite_env_suite)
    index: dict = {
        "mujoco": mujoco.__version__,
        "models": {},
        "failed": {},
        "no_wrap": [],
    }
    seen: dict[str, str] = {}
    for env_id in env_ids:
        try:
            env = make_env(env_id)
            m = env.unwrapped.model
        except Exception as exc:  # noqa: BLE001  # record and continue: one env must not stop the audit
            index["failed"][env_id] = f"{type(exc).__name__}: {exc}"[:300]
            print(f"[fail] {env_id}: {exc}", file=sys.stderr)
            continue
        tendons, _ = wrap_tendons(m)
        if not len(tendons):
            index["no_wrap"].append(env_id)
            env.close()
            continue
        key = fingerprint(mujoco, m, tendons)
        if key in seen:
            index["models"][seen[key]]["env_ids"].append(env_id)
            env.close()
            continue
        name = f"{env_id}__{key}"
        seen[key] = name
        t0 = time.time()
        res = sweep_model(mujoco, m, args.points, args.postures, args.seed)
        np.savez(out / f"{name}.npz", **res)
        index["models"][name] = {
            "env_ids": [env_id],
            "tendon_names": [
                _name(mujoco, m, mujoco.mjtObj.mjOBJ_TENDON, t)
                for t in range(m.ntendon)
            ],
            "joint_names": [
                _name(mujoco, m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)
            ],
            "n_wrap_tendons": int(len(tendons)),
            "n_sidesite_tendons": int(res["sidesite"].sum()),
            "n_joints_swept": int(len(res["joints"])),
            "seconds": round(time.time() - t0, 1),
        }
        print(
            f"{name}: {len(tendons)} wrapping tendons, {len(res['joints'])} joints, "
            f"{len(res['pairs'])} sweeps, {time.time() - t0:.1f} s",
            flush=True,
        )
        env.close()
    index["args"] = vars(args) | {"func": None}
    (out / "index.json").write_text(json.dumps(index, indent=1))


def discontinuities(
    L: np.ndarray, MA: np.ndarray, grid: np.ndarray, tol: float
) -> np.ndarray:
    """Indices i where the step L[i] -> L[i+1] departs from the integrated moment arm by more than tol."""
    h = np.diff(grid)
    residual = np.diff(L) + 0.5 * (MA[:-1] + MA[1:]) * h  # dL/dq = -MA
    return np.flatnonzero(np.abs(residual) > tol)


def _match(a: np.ndarray, b: np.ndarray, slack: int = 2) -> int:
    """Number of events in a with no event in b within slack grid steps."""
    return int(sum(not np.any(np.abs(b - i) <= slack) for i in a))


def cmd_compare(args: argparse.Namespace) -> None:
    da, db = Path(args.a), Path(args.b)
    ia, ib = (json.loads((x / "index.json").read_text()) for x in (da, db))
    va, vb = ia["mujoco"], ib["mujoco"]
    tol = args.tol_mm * 1e-3
    rows, summary = [], []
    # Match models by env id: the grouping of env ids into models may differ by version.
    b_of_env = {e: n for n, meta in ib["models"].items() for e in meta["env_ids"]}
    for name, meta in ia["models"].items():
        name_b = b_of_env.get(meta["env_ids"][0])
        if name_b is None:
            summary.append({"model": name, "note": f"missing in {vb}"})
            continue
        A, B = np.load(da / f"{name}.npz"), np.load(db / f"{name_b}.npz")
        if not (
            A["grids"].shape == B["grids"].shape
            and np.allclose(A["grids"], B["grids"], rtol=0, atol=1e-12)
            and np.allclose(A["postures"], B["postures"], rtol=0, atol=1e-12)
        ):
            summary.append(
                {
                    "model": name,
                    "note": "sweep grids or postures differ between versions",
                }
            )
            continue
        grid_of = {int(j): g for j, g in zip(A["joints"], A["grids"])}
        side = dict(zip(A["tendons"].tolist(), A["sidesite"].tolist()))
        # Optimal fiber length of the muscle on each tendon: lengthrange span / normalized range span.
        lopt = {}
        for ac in np.flatnonzero(A["act_muscle"] & (A["act_tendon"] >= 0)):
            lr, gp = A["act_lengthrange"][ac], A["act_gainprm"][ac]
            lopt[int(A["act_tendon"][ac])] = (lr[1] - lr[0]) / (gp[1] - gp[0])
        consts = {}
        for key in (
            "act_lengthrange",
            "act_gainprm",
            "act_biasprm",
            "act_acc0",
            "ten_lengthspring",
        ):
            diff = np.abs(A[key] - B[key])
            consts[key] = float(
                np.max(diff / np.maximum(np.abs(A[key]), 1e-12), initial=0.0)
            )
        kb = {tuple(p): i for i, p in enumerate(B["pairs"].tolist())}
        per: dict[int, dict] = {}
        for ia_row, pair in enumerate(A["pairs"].tolist()):
            p, j, t = pair
            ib_row = kb.get(tuple(pair))
            if ib_row is None:
                continue
            g = grid_of[j]
            La, Lb = A["length"][ia_row], B["length"][ib_row]
            Ma, Mb = A["moment_arm"][ia_row], B["moment_arm"][ib_row]
            ea, eb = discontinuities(La, Ma, g, tol), discontinuities(Lb, Mb, g, tol)
            sa, sb = np.abs(np.diff(La)), np.abs(np.diff(Lb))
            r = per.setdefault(
                t,
                {
                    "step_a": 0.0,
                    "step_b": 0.0,
                    "at_a": "",
                    "at_b": "",
                    "jumps_a": 0,
                    "jumps_b": 0,
                    "new": 0,
                    "vanished": 0,
                    "dL": 0.0,
                    "dMA": 0.0,
                    "at_dL": "",
                },
            )
            jn = meta["joint_names"][j]
            if sa.max() > r["step_a"]:
                i = int(sa.argmax())
                r["step_a"], r["at_a"] = (
                    sa.max(),
                    f"{jn} {g[i]:.4f}..{g[i + 1]:.4f} (posture {p})",
                )
            if sb.max() > r["step_b"]:
                i = int(sb.argmax())
                r["step_b"], r["at_b"] = (
                    sb.max(),
                    f"{jn} {g[i]:.4f}..{g[i + 1]:.4f} (posture {p})",
                )
            r["jumps_a"] += len(ea)
            r["jumps_b"] += len(eb)
            r["new"] += _match(eb, ea)
            r["vanished"] += _match(ea, eb)
            dl = np.abs(La - Lb)
            if dl.max() > r["dL"]:
                i = int(dl.argmax())
                r["dL"], r["at_dL"] = dl.max(), f"{jn} = {g[i]:.4f} (posture {p})"
            r["dMA"] = max(r["dMA"], float(np.abs(Ma - Mb).max()))
        for t, r in per.items():
            r["dnorm"] = r["dL"] / lopt[t] if t in lopt else float("nan")
            rows.append(
                {"model": name, "tendon": meta["tendon_names"][t], "sidesite": side[t]}
                | r
            )
        changed = [
            r
            for r in per.values()
            if r["dL"] > args.changed_mm * 1e-3 or r["new"] or r["vanished"]
        ]
        summary.append(
            {
                "model": name,
                "env_ids": meta["env_ids"],
                "wrap": meta["n_wrap_tendons"],
                "side": meta["n_sidesite_tendons"],
                "joints": meta["n_joints_swept"],
                "jump_tendons_a": sum(r["jumps_a"] > 0 for r in per.values()),
                "jump_tendons_b": sum(r["jumps_b"] > 0 for r in per.values()),
                "step_a": max((r["step_a"] for r in per.values()), default=0.0),
                "step_b": max((r["step_b"] for r in per.values()), default=0.0),
                "changed": len(changed),
                "dL": max((r["dL"] for r in per.values()), default=0.0),
                "dMA": max((r["dMA"] for r in per.values()), default=0.0),
                "dnorm": max(
                    (r["dnorm"] for r in per.values() if r["dnorm"] == r["dnorm"]),
                    default=float("nan"),  # no muscle on a wrapping tendon
                ),
                "consts": max(consts.values()),
            }
        )

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(
                [
                    "model",
                    "tendon",
                    "sidesite",
                    f"max_step_mm_{va}",
                    f"at_{va}",
                    f"max_step_mm_{vb}",
                    f"at_{vb}",
                    f"jumps_{va}",
                    f"jumps_{vb}",
                    "new_jumps",
                    "vanished_jumps",
                    "max_abs_dlength_mm",
                    "at",
                    "max_abs_dlength_per_optimal_fiber_length",
                    "max_abs_dmoment_arm_mm",
                ]
            )
            for r in rows:
                w.writerow(
                    [
                        r["model"],
                        r["tendon"],
                        int(r["sidesite"]),
                        f"{1e3 * r['step_a']:.6f}",
                        r["at_a"],
                        f"{1e3 * r['step_b']:.6f}",
                        r["at_b"],
                        r["jumps_a"],
                        r["jumps_b"],
                        r["new"],
                        r["vanished"],
                        f"{1e3 * r['dL']:.6g}",
                        r["at_dL"],
                        f"{r['dnorm']:.6g}",
                        f"{1e3 * r['dMA']:.6g}",
                    ]
                )

    pts = ia["args"]["points"]
    lines = [
        f"### Wrapped tendon sweep: MuJoCo {va} vs {vb}",
        "",
        f"Each independent hinge and slide joint swept over its range in {pts} points, at qpos0 and "
        f"{ia['args']['postures'] - 1} seeded random postures (seed {ia['args']['seed']}). Jump: one grid "
        f"step whose length change departs from the integrated analytic moment arm by more than "
        f"{args.tol_mm} mm. Jump counts are summed over joints and postures. dL/L_opt divides the length "
        f"difference by the muscle's optimal fiber length (lengthrange span / normalized range span).",
        "",
        f"| Model (first env id) | Env ids | Wrapping tendons (with side site) | Joints | Tendons with jumps "
        f"{va} / {vb} | Largest step {va} / {vb} (mm) | Tendons changed (> {args.changed_mm} mm or jump "
        f"added/removed) | max abs dL (mm) | max abs dL/L_opt | max abs d moment arm (mm) | max rel. change of "
        f"compiled actuator/tendon constants |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary:
        if "note" in s:
            lines.append(f"| `{s['model']}` | | | | | | | | | | {s['note']} |")
            continue
        lines.append(
            f"| `{s['env_ids'][0]}` | {len(s['env_ids'])} | {s['wrap']} ({s['side']}) | {s['joints']} | "
            f"{s['jump_tendons_a']} / {s['jump_tendons_b']} | {1e3 * s['step_a']:.3f} / {1e3 * s['step_b']:.3f} | "
            f"{s['changed']} | {1e3 * s['dL']:.4g} | {s['dnorm']:.3g} | {1e3 * s['dMA']:.4g} | {s['consts']:.3g} |"
        )

    def unique(selected: list[dict]) -> list[tuple[dict, int]]:
        """Collapse rows of one tendon that several models share with identical results."""
        groups: dict[tuple, list[dict]] = {}
        for r in selected:
            base = r["tendon"].removeprefix("a0_").removeprefix("a1_")
            key = (
                base,
                round(r["step_a"], 7),
                round(r["step_b"], 7),
                round(r["dL"], 7),
            )
            groups.setdefault(key, []).append(r)
        return [(g[0], len(g) - 1) for g in groups.values()]

    header = (
        f"| Model | Tendon | Side site | Largest step {va} (mm) | Largest step {vb} (mm) | "
        f"Jumps {va} / {vb} | New / vanished | max abs dL (mm) at | dL/L_opt | "
        "max abs d moment arm (mm) |"
    )
    tables = (
        (
            "Tendons that changed",
            [
                r
                for r in rows
                if r["dL"] > args.changed_mm * 1e-3 or r["new"] or r["vanished"]
            ],
            lambda r: -r["dL"],
            "max abs dL",
        ),
        (
            f"Tendons that still jump on {vb}",
            [r for r in rows if r["jumps_b"]],
            lambda r: -r["step_b"],
            f"largest step on {vb}",
        ),
    )
    for title, selected, order, by in tables:
        top = sorted(unique(selected), key=lambda rk: order(rk[0]))
        if not top:
            continue
        lines += [
            "",
            f"#### {title} (top {min(args.top, len(top))} of {len(top)} distinct by {by}; "
            "+k = the same result in k more models)",
            "",
            header,
            "|---|---|:-:|---:|---:|---:|---:|---|---:|---:|",
        ]
        for r, more in top[: args.top]:
            model = r["model"].split("__")[0] + (f" (+{more})" if more else "")
            lines.append(
                f"| `{model}` | `{r['tendon']}` | {'yes' if r['sidesite'] else 'no'} | "
                f"{1e3 * r['step_a']:.3f} | {1e3 * r['step_b']:.3f} | {r['jumps_a']} / {r['jumps_b']} | "
                f"{r['new']} / {r['vanished']} | {1e3 * r['dL']:.4g} at {r['at_dL']} | {r['dnorm']:.3g} | "
                f"{1e3 * r['dMA']:.4g} |"
            )
    for label, idx in ((va, ia), (vb, ib)):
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
    s = sub.add_parser(
        "sweep", help="sweep every registered model under the installed MuJoCo"
    )
    s.add_argument("--out", required=True)
    s.add_argument("--env-ids", nargs="*", help="default: every registered CPU env id")
    s.add_argument(
        "--points", type=int, default=1001, help="grid points per joint range"
    )
    s.add_argument(
        "--postures",
        type=int,
        default=3,
        help="qpos0 plus this many minus one random postures",
    )
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_sweep)
    c = sub.add_parser("compare", help="compare two sweep directories")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--tol-mm", type=float, default=0.05, help="jump threshold (mm)")
    c.add_argument(
        "--changed-mm",
        type=float,
        default=0.01,
        help="report tendons whose length differs by more (mm)",
    )
    c.add_argument("--top", type=int, default=40)
    c.add_argument("--md")
    c.add_argument("--csv")
    c.set_defaults(func=cmd_compare)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
