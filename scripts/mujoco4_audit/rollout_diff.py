"""Record deterministic rollouts under the installed MuJoCo and compare two versions step by step.

Two kinds of rollouts:

* ``replay``: the frozen action streams of ``myosuite/tests/parity_baselines`` (open loop), replayed
  as ``test_parity.py`` does. Comparing two versions directly isolates the MuJoCo change from the
  machine on which the baselines were recorded.
* ``policy``: the published default policies (``find_checkpoint``, RSL-RL actor, mean action) in
  closed loop on the CPU env, ``--episodes`` episodes with seeds 0..n-1.

    python -P scripts/mujoco4_audit/rollout_diff.py dump --out runs/rollout/3.17.0
    python -P scripts/mujoco4_audit/rollout_diff.py dump --out runs/rollout/4.0.1
    python -P scripts/mujoco4_audit/rollout_diff.py compare runs/rollout/3.17.0 runs/rollout/4.0.1 \
        --md runs/rollout.md
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
BASELINES = REPO / "myosuite" / "tests" / "parity_baselines"
# Envs with a published default policy whose models wrap tendons (elbow, finger, hand, myo_sim
# arm, legs, torso).
POLICY_ENVS = (
    "myoElbowPose1D6MRandom-v0",
    "myoFingerPoseRandom-v0",
    "myoHandReachRandom-v0",
    "myoHandPose1Fixed-v0",
    "myoArmReachRandom-v0",
    "myoTorsoPoseFixed-v0",
    "myoLegWalk-v0",
)


def _record(env, step, n_steps: int | None = None) -> dict:
    """Run ``step(i, obs) -> (obs, rwd, term, trunc, info)`` and record obs, reward, qpos."""
    obs, rwd, qpos, flags, solved = [], [], [], [], []
    i = 0
    while n_steps is None or i < n_steps:
        o, r, te, tr, info = step(i)
        obs.append(np.asarray(o, dtype=np.float64).ravel())
        rwd.append(float(r))
        qpos.append(np.array(env.unwrapped.data.qpos))
        flags.append((bool(te), bool(tr)))
        solved.append(float(bool(info.get("solved", False))))
        i += 1
        if n_steps is None and (te or tr):
            break
    return {
        "obs": np.array(obs),
        "rwd": np.array(rwd),
        "qpos": np.array(qpos),
        "flags": np.array(flags),
        "solved": np.array(solved),
    }


def dump_replay(out: Path, env_ids: list[str]) -> None:
    from myosuite import make_env

    for env_id in env_ids:
        records = pickle.loads((BASELINES / f"{env_id}.pkl").read_bytes())
        env = make_env(env_id)
        env.reset()
        state = {"np": None}

        def step(i: int):
            rec = records[i]
            if rec["episode_np_state"] is not state["np"]:
                state["np"] = rec["episode_np_state"]
                env.unwrapped.np_random.bit_generator.state = state["np"]
                env.reset()
            return env.step(rec["action"])

        t0 = time.time()
        res = _record(env, step, len(records))
        env.close()
        np.savez(out / f"replay__{env_id}.npz", **res)
        print(
            f"replay {env_id}: {len(records)} steps, {time.time() - t0:.1f} s",
            flush=True,
        )


def dump_policy(out: Path, env_ids: list[str], episodes: int) -> None:
    from myosuite import make_env
    from myosuite.utils.checkpoint_utils import find_checkpoint
    from myosuite.utils.rslrl_policy import load_rslrl_policy

    for env_id in env_ids:
        try:
            ckpt = find_checkpoint(env_id)
            env = make_env(env_id)
            policy = load_rslrl_policy(ckpt, env.action_space.shape[0])
        except Exception as exc:  # noqa: BLE001  # a missing checkpoint must not stop the other envs
            print(f"[fail] policy {env_id}: {exc}", file=sys.stderr)
            continue
        t0 = time.time()
        for ep in range(episodes):
            policy.seed(ep)
            cur = {"obs": env.reset(seed=ep)[0]}

            def step(i: int):
                res = env.step(policy.act(cur["obs"][None], False)[0])
                cur["obs"] = res[0]
                return res

            np.savez(
                out / f"policy__{env_id}__ep{ep}.npz",
                checkpoint=str(ckpt),
                **_record(env, step),
            )
        env.close()
        print(
            f"policy {env_id}: {episodes} episodes, {time.time() - t0:.1f} s ({Path(ckpt).name})",
            flush=True,
        )


def dump_chasetag(out: Path, episodes: int) -> None:
    """Baseline ChaseTagFBVs ONNX chaser against an idle player, over many CHASE seeds.

    Same protocol as ``test_baseline_policy_tags_an_idle_player`` (600 steps, clipped
    actions), which checks one seed only.
    """
    import onnxruntime as ort

    from myosuite import make_env
    from myosuite.core.hf_io import download_baseline_file

    path = download_baseline_file("onnx/chasetag_fbvs_baseline.onnx")
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    env = make_env("myoChallengeChaseTagFBVs-v0")
    res, seed, t0 = [], 0, time.time()
    while len(res) < episodes:
        obs, info = env.reset(seed=seed)
        if info["task"] == "CHASE":
            ret, steps = 0.0, 0
            for steps in range(1, 601):
                batch = np.asarray(obs["agent_0"], np.float32)[None]
                action = np.clip(session.run(None, {name: batch})[0][0], 0, 1)
                obs, rwd, term, trunc, info = env.step(
                    {"agent_0": action, "agent_1": np.zeros(354)}
                )
                ret += float(rwd["agent_0"] if isinstance(rwd, dict) else rwd)
                if term["agent_0"] or trunc["agent_0"]:
                    break
            res.append(
                {
                    "seed": seed,
                    "steps": steps,
                    "tagged": bool(info["tagged"]),
                    "return": ret,
                }
            )
        seed += 1
    env.close()
    (out / "chasetag.json").write_text(json.dumps(res, indent=1))
    print(f"chasetag: {episodes} episodes, {time.time() - t0:.1f} s", flush=True)


def cmd_dump(args: argparse.Namespace) -> None:
    import mujoco

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    replay = args.replay or [p.stem for p in sorted(BASELINES.glob("*.pkl"))]
    dump_replay(out, replay)
    dump_policy(out, args.policy or list(POLICY_ENVS), args.episodes)
    if args.chasetag:
        dump_chasetag(out, args.chasetag)
    (out / "index.json").write_text(
        json.dumps({"mujoco": mujoco.__version__, "episodes": args.episodes})
    )


def _diverge(a: np.ndarray, b: np.ndarray, tol: float) -> int | None:
    """First step at which any component differs by more than tol."""
    bad = np.flatnonzero(np.abs(a - b).max(axis=1) > tol)
    return int(bad[0]) if len(bad) else None


def cmd_compare(args: argparse.Namespace) -> None:
    da, db = Path(args.a), Path(args.b)
    va = json.loads((da / "index.json").read_text())["mujoco"]
    vb = json.loads((db / "index.json").read_text())["mujoco"]
    lines = [
        f"### Open-loop replay of the parity action streams: MuJoCo {va} vs {vb}",
        "",
        "Same actions and reset states in both versions. Divergence: first step with any obs component "
        f"differing by more than {args.tol:g}.",
        "",
        "| Env | Steps | max abs d obs | max abs d reward | max abs d qpos | First divergent step | "
        "Termination flags equal |",
        "|---|---:|---:|---:|---:|---:|:-:|",
    ]
    for fa in sorted(da.glob("replay__*.npz")):
        fb = db / fa.name
        if not fb.exists():
            continue
        A, B = np.load(fa), np.load(fb)
        n = min(len(A["rwd"]), len(B["rwd"]))
        lines.append(
            f"| `{fa.stem.split('__')[1]}` | {n} | {np.abs(A['obs'][:n] - B['obs'][:n]).max():.3g} | "
            f"{np.abs(A['rwd'][:n] - B['rwd'][:n]).max():.3g} | {np.abs(A['qpos'][:n] - B['qpos'][:n]).max():.3g} | "
            f"{_diverge(A['obs'][:n], B['obs'][:n], args.tol)} | "
            f"{'yes' if np.array_equal(A['flags'][:n], B['flags'][:n]) else 'no'} |"
        )
    lines += [
        "",
        f"### Closed-loop rollouts of the published default policies (mean action): MuJoCo {va} vs {vb}",
        "",
        "Episode seeds 0..n-1, same checkpoint in both versions. Return and success are means over episodes; "
        "max abs d obs is taken over the common steps of each episode pair.",
        "",
        f"| Env | Episodes | Return {va} | Return {vb} | max abs d return | Success {va} | Success {vb} | "
        f"Episode length {va} / {vb} | Episodes bit-identical | Median first divergent step | max abs d obs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    envs = sorted({f.stem.split("__")[1] for f in da.glob("policy__*.npz")})
    for env_id in envs:
        ra, rb, sa, sb, la, lb, first, dmax, same = [], [], [], [], [], [], [], 0.0, 0
        for fa in sorted(da.glob(f"policy__{env_id}__ep*.npz")):
            fb = db / fa.name
            if not fb.exists():
                continue
            A, B = np.load(fa), np.load(fb)
            ra.append(A["rwd"].sum())
            rb.append(B["rwd"].sum())
            sa.append(A["solved"][-1])
            sb.append(B["solved"][-1])
            la.append(len(A["rwd"]))
            lb.append(len(B["rwd"]))
            n = min(la[-1], lb[-1])
            d = _diverge(A["obs"][:n], B["obs"][:n], args.tol)
            same += int(la[-1] == lb[-1] and np.array_equal(A["obs"], B["obs"]))
            first.append(n if d is None else d)
            dmax = max(dmax, float(np.abs(A["obs"][:n] - B["obs"][:n]).max()))
        if not ra:
            continue
        lines.append(
            f"| `{env_id}` | {len(ra)} | {np.mean(ra):.3f} | {np.mean(rb):.3f} | "
            f"{np.abs(np.array(ra) - np.array(rb)).max():.3g} | {100 * np.mean(sa):.0f}% | {100 * np.mean(sb):.0f}% | "
            f"{np.mean(la):.0f} / {np.mean(lb):.0f} | {same}/{len(ra)} | {int(np.median(first))} | {dmax:.3g} |"
        )
    ca, cb = da / "chasetag.json", db / "chasetag.json"
    if ca.exists() and cb.exists():
        lines += [
            "",
            "### `myoChallengeChaseTagFBVs-v0` baseline ONNX chaser vs an idle player",
            "",
            "Protocol of `test_baseline_policy_tags_an_idle_player` (600 steps), over the first "
            "CHASE seeds instead of one.",
            "",
            "| Version | Episodes | Tagged | Mean steps | Mean return | Seeds tagged |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for v, path in ((va, ca), (vb, cb)):
            eps = json.loads(path.read_text())
            tagged = [e["seed"] for e in eps if e["tagged"]]
            lines.append(
                f"| {v} | {len(eps)} | {len(tagged)} | {np.mean([e['steps'] for e in eps]):.0f} | "
                f"{np.mean([e['return'] for e in eps]):.2f} | {', '.join(map(str, tagged))} |"
            )
    text = "\n".join(lines) + "\n"
    if args.md:
        Path(args.md).write_text(text, newline="\n")
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(required=True)
    d = sub.add_parser("dump", help="record rollouts under the installed MuJoCo")
    d.add_argument("--out", required=True)
    d.add_argument("--replay", nargs="*", help="parity baseline env ids (default: all)")
    d.add_argument(
        "--policy",
        nargs="*",
        help=f"env ids with a default policy (default: {', '.join(POLICY_ENVS)})",
    )
    d.add_argument("--episodes", type=int, default=10)
    d.add_argument(
        "--chasetag", type=int, default=20, help="ChaseTagFBVs episodes (0: skip)"
    )
    d.set_defaults(func=cmd_dump)
    c = sub.add_parser("compare", help="compare two dump directories")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--tol", type=float, default=1e-6, help="obs divergence threshold")
    c.add_argument("--md")
    c.set_defaults(func=cmd_compare)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
