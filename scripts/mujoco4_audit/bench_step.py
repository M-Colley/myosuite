"""Time mj_step on MyoSuite models, for comparing MuJoCo versions on one machine.

Each env is reset with seed 0, all controls are set to 0.5, and mj_step runs from the reset
state. The reported time is the minimum over repeats, in microseconds per step. Run it once
per version, one after the other on an idle machine, and compare the JSON files:

    python -P scripts/mujoco4_audit/bench_step.py --cpu 2 --out bench-4.0.1.json
    python -P scripts/mujoco4_audit/bench_step.py --compare bench-4.0.1.json bench-4.1.0.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ENVS = (
    "myoElbowPose1D6MRandom-v0",
    "myoHandReorient8-v0",
    "myoLegWalk-v0",
    "myoTorsoPoseFixed-v0",
    "myoChallengeBimanual-v0",
    "myoChallengeTableTennisP0-v0",
    "myoChallengeChaseTagFBVs-v0",
)


def bench(env_id: str, steps: int, repeats: int) -> float:
    import mujoco

    from myosuite import make_env

    env = make_env(env_id)
    env.reset(seed=0)
    m, d = env.unwrapped.model, env.unwrapped.data
    start = mujoco.MjData(m)
    mujoco.mj_copyData(start, m, d)
    best = float("inf")
    for _ in range(repeats):
        mujoco.mj_copyData(d, m, start)
        d.ctrl[:] = 0.5
        t0 = time.perf_counter()
        for _ in range(steps):
            mujoco.mj_step(m, d)
        best = min(best, (time.perf_counter() - t0) / steps)
    env.close()
    return best * 1e6


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--compare", nargs="+", type=Path)
    ap.add_argument(
        "--cpu",
        type=int,
        help="pin the process to this logical CPU; on hybrid CPUs pick a performance core, "
        "because the scheduler otherwise moves the process between core types",
    )
    args = ap.parse_args()
    if args.cpu is not None:
        import psutil

        psutil.Process().cpu_affinity([args.cpu])
    if args.compare:
        runs = [json.loads(p.read_text()) for p in args.compare]
        head = " | ".join(f"{r['mujoco']} (us/step)" for r in runs)
        print(f"| Env | {head} | Speedup {runs[-1]['mujoco']} vs {runs[0]['mujoco']} |")
        print("|---|" + "---:|" * (len(runs) + 1))
        for env_id in runs[0]["us_per_step"]:
            t = [r["us_per_step"][env_id] for r in runs]
            cells = " | ".join(f"{x:.1f}" for x in t)
            print(f"| `{env_id}` | {cells} | {t[0] / t[-1]:.2f}x |")
        return
    import mujoco

    result = {
        "mujoco": mujoco.__version__,
        "steps": args.steps,
        "repeats": args.repeats,
        "cpu": args.cpu,
        "us_per_step": {e: bench(e, args.steps, args.repeats) for e in ENVS},
    }
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result["us_per_step"], indent=1))


if __name__ == "__main__":
    main()
