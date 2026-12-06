# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Reproducible throughput, full-episode parity, cross-playback, and 3-seed PPO benchmarks."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.os import dump_yaml

import myosuite
import myosuite.envs.myo.backends.mjlab  # noqa: F401
from myosuite import make_env
from myosuite.utils.rslrl_policy import load_rslrl_policy
from myosuite_newton.sim import make_newton_env, make_newton_vec_env


def _sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _make_mjlab_env(
    env_id: str,
    *,
    num_envs: int,
    device: str = "cuda:0",
    seed: int = 42,
    auto_reset: bool = True,
) -> ManagerBasedRlEnv:
    cfg = copy.deepcopy(load_env_cfg(env_id))
    cfg.scene.num_envs = int(num_envs)
    cfg.auto_reset = bool(auto_reset)
    cfg.seed = int(seed)
    return ManagerBasedRlEnv(cfg=cfg, device=device)


def run_throughput_benchmark(
    env_ids: tuple[str, ...] = (
        "myoElbowPose1D6MRandom-v0",
        "myoHandPoseRandom-v0",
        "myoArmReachRandom-v0",
        "myoLegWalk-v0",
    ),
    env_counts: tuple[int, ...] = (1, 64, 256, 1024, 2048, 4096),
    steps: int = 100,
    warmup: int = 15,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Measure env steps/s and physics substeps/s across CPU, mjlab, and Newton."""
    results: dict[str, Any] = {}
    for env_id in env_ids:
        row: dict[str, Any] = {
            "cpu": {},
            "mjlab": {},
            "newton_eager": {},
            "newton_graph": {},
        }
        cpu_env = make_env(env_id)
        try:
            cpu_env.reset(seed=0)
            act_np = np.zeros((cpu_env.action_space.shape[0],), dtype=np.float32)
            for _ in range(warmup):
                _, _, term, trunc, _ = cpu_env.step(act_np)
                if term or trunc:
                    cpu_env.reset()
            t0 = time.perf_counter()
            for _ in range(steps):
                _, _, term, trunc, _ = cpu_env.step(act_np)
                if term or trunc:
                    cpu_env.reset()
            dt_cpu = time.perf_counter() - t0
            row["cpu"]["1"] = round(steps / dt_cpu, 1)
        finally:
            cpu_env.close()

        for n_envs in env_counts:
            for label, factory in (
                (
                    "mjlab",
                    lambda n=n_envs, eid=env_id: _make_mjlab_env(
                        eid, num_envs=n, device=device
                    ),
                ),
                (
                    "newton_eager",
                    lambda n=n_envs, eid=env_id: make_newton_env(
                        eid, num_envs=n, device=device, use_cuda_graph=False
                    ),
                ),
                (
                    "newton_graph",
                    lambda n=n_envs, eid=env_id: make_newton_env(
                        eid, num_envs=n, device=device, use_cuda_graph=True
                    ),
                ),
            ):
                gc.collect()
                torch.cuda.empty_cache()
                env = factory()
                try:
                    env.reset(seed=0)
                    nu = env.action_manager.total_action_dim
                    act = torch.zeros((n_envs, nu), dtype=torch.float32, device=device)
                    for _ in range(warmup):
                        env.step(act)
                    _sync_cuda()
                    t0 = time.perf_counter()
                    for _ in range(steps):
                        env.step(act)
                    _sync_cuda()
                    elapsed = time.perf_counter() - t0
                    sps = (n_envs * steps) / elapsed
                    row[label][str(n_envs)] = round(sps, 1)
                    row["decimation"] = int(env.cfg.decimation)
                finally:
                    env.close()
        results[env_id] = row
    return results


def run_full_episode_parity_benchmark(
    mjlab_vs_newton_ids: tuple[str, ...] = (
        "myoElbowPose1D6MRandom-v0",
        "myoHandPoseRandom-v0",
        "myoArmReachRandom-v0",
        "myoLegWalk-v0",
    ),
    cpu_vs_gpu_fixed_ids: tuple[str, ...] = (
        "myoElbowPose1D6MFixed-v0",
        "myoHandPoseFixed-v0",
        "myoArmReachFixed-v0",
        "myoLegWalk-v0",
    ),
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Measure full-episode trajectory parity up to termination or max_episode_steps."""
    out: dict[str, Any] = {"mjlab_vs_newton": {}, "cpu_vs_newton_and_mjlab": {}}

    for env_id in mjlab_vs_newton_ids:
        m_env = _make_mjlab_env(
            env_id, num_envs=4, device=device, seed=42, auto_reset=False
        )
        n_env = make_newton_env(
            env_id,
            num_envs=4,
            device=device,
            seed=42,
            auto_reset=False,
            use_cuda_graph=True,
        )
        try:
            torch.manual_seed(777)
            obs_m, _ = m_env.reset(seed=42)
            torch.manual_seed(777)
            obs_n, _ = n_env.reset(seed=42)
            om0 = next(iter(obs_m.values()))
            on0 = next(iter(obs_n.values()))
            reset_diff = float((om0 - on0).abs().max().item())

            horizon = round(m_env.max_episode_length)
            gen = torch.Generator(device=device).manual_seed(2026)
            nu = m_env.action_manager.total_action_dim
            max_obs = 0.0
            sum_obs = 0.0
            cnt_obs = 0
            max_rwd = 0.0
            term_matches = True
            steps_executed = 0
            masked_resets = 0

            for step_i in range(horizon):
                act = (
                    torch.rand((4, nu), generator=gen, device=device) * 2.0 - 1.0
                ) * 0.5
                obs_m, rm, tm, trm, _ = m_env.step(act)
                obs_n, rn, tn, trn, _ = n_env.step(act)
                steps_executed += 1
                om = next(iter(obs_m.values()))
                on = next(iter(obs_n.values()))
                diff = (om - on).abs()
                max_obs = max(max_obs, float(diff.max().item()))
                sum_obs += float(diff.sum().item())
                cnt_obs += int(diff.numel())
                max_rwd = max(max_rwd, float((rm - rn).abs().max().item()))
                done_m = tm | trm
                done_n = tn | trn
                if not torch.equal(done_m, done_n):
                    term_matches = False
                done_any = done_m | done_n
                if torch.any(done_any):
                    done_ids = done_any.nonzero(as_tuple=False).squeeze(-1)
                    torch.manual_seed(10000 + step_i)
                    m_env.reset(env_ids=done_ids)
                    torch.manual_seed(10000 + step_i)
                    n_env.reset(env_ids=done_ids)
                    masked_resets += int(done_ids.numel())

            out["mjlab_vs_newton"][env_id] = {
                "horizon_steps": horizon,
                "active_steps_run": steps_executed,
                "physics_substeps_run": steps_executed * int(m_env.cfg.decimation),
                "masked_resets": masked_resets,
                "reset_max_obs_diff": reset_diff,
                "full_ep_max_obs_diff": max_obs,
                "full_ep_mean_obs_diff": sum_obs / max(1, cnt_obs),
                "full_ep_max_rwd_diff": max_rwd,
                "termination_exact_match": term_matches,
            }
        finally:
            m_env.close()
            n_env.close()

    for env_id in cpu_vs_gpu_fixed_ids:
        c_env = make_env(env_id)
        m_env = _make_mjlab_env(
            env_id, num_envs=1, device=device, seed=42, auto_reset=False
        )
        n_env = make_newton_env(
            env_id,
            num_envs=1,
            device=device,
            seed=42,
            auto_reset=False,
            use_cuda_graph=True,
        )
        try:
            obs_c, _ = c_env.reset(seed=42)
            obs_m, _ = m_env.reset(seed=42)
            obs_n, _ = n_env.reset(seed=42)
            om0 = next(iter(obs_m.values()))[0].detach().cpu().numpy()
            on0 = next(iter(obs_n.values()))[0].detach().cpu().numpy()

            rng = np.random.default_rng(2026)
            nu = int(c_env.action_space.shape[0])
            horizon = int(c_env.spec.max_episode_steps or 100)
            max_cn_obs = float(np.max(np.abs(obs_c - on0)))
            max_cm_obs = float(np.max(np.abs(obs_c - om0)))
            sum_cn_obs = 0.0
            cnt_cn = 0
            ret_c = 0.0
            ret_m = 0.0
            ret_n = 0.0
            steps_run = 0
            term_match = True

            for _ in range(horizon):
                act_np = (rng.uniform(-1.0, 1.0, size=(nu,)) * 0.5).astype(np.float32)
                act_t = torch.as_tensor(
                    act_np[None, :], dtype=torch.float32, device=device
                )
                obs_c, rc, tc, trc, _ = c_env.step(act_np)
                obs_m, rm, tm, trm, _ = m_env.step(act_t)
                obs_n, rn, tn, trn, _ = n_env.step(act_t)
                steps_run += 1
                om = next(iter(obs_m.values()))[0].detach().cpu().numpy()
                on = next(iter(obs_n.values()))[0].detach().cpu().numpy()
                d_cn = np.abs(obs_c - on)
                d_cm = np.abs(obs_c - om)
                max_cn_obs = max(max_cn_obs, float(np.max(d_cn)))
                max_cm_obs = max(max_cm_obs, float(np.max(d_cm)))
                sum_cn_obs += float(np.sum(d_cn))
                cnt_cn += int(d_cn.size)
                ret_c += float(rc)
                ret_m += float(rm[0].item())
                ret_n += float(rn[0].item())
                done_c = bool(tc or trc)
                done_m = bool((tm | trm)[0].item())
                done_n = bool((tn | trn)[0].item())
                if not (done_c == done_m == done_n):
                    term_match = False
                if done_c or done_m or done_n:
                    break

            out["cpu_vs_newton_and_mjlab"][env_id] = {
                "steps_run": steps_run,
                "physics_substeps_run": steps_run * int(m_env.cfg.decimation),
                "cpu_vs_newton_max_obs_diff": max_cn_obs,
                "cpu_vs_newton_mean_obs_diff": sum_cn_obs / max(1, cnt_cn),
                "cpu_vs_mjlab_max_obs_diff": max_cm_obs,
                "episode_return_cpu": round(ret_c, 4),
                "episode_return_mjlab": round(ret_m, 4),
                "episode_return_newton": round(ret_n, 4),
                "termination_all_three_match": term_match,
            }
        finally:
            c_env.close()
            m_env.close()
            n_env.close()

    return out


@torch.no_grad()
def _eval_policy_gpu(
    policy: torch.nn.Module,
    env: ManagerBasedRlEnv,
    episodes_per_env: int = 1,
) -> dict[str, float]:
    policy_gpu = copy.deepcopy(policy).to(env.device).eval()
    obs_dict, _ = env.reset(seed=999)
    n_envs = env.num_envs
    ep_ret = torch.zeros(n_envs, dtype=torch.float32, device=env.device)
    done_counts = torch.zeros(n_envs, dtype=torch.long, device=env.device)
    collected_returns: list[float] = []
    collected_success: list[float] = []

    has_success = "success" in env.metrics_manager._term_names
    max_steps = round(env.max_episode_length) * (episodes_per_env + 1)
    for _ in range(max_steps):
        obs_t = next(iter(obs_dict.values()))
        act = policy_gpu(obs_t)
        obs_dict, rwd, term, trunc, _ = env.step(act)
        ep_ret += rwd
        dones = term | trunc
        if torch.any(dones):
            done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
            for idx_t in done_ids:
                i = int(idx_t.item())
                if int(done_counts[i].item()) < episodes_per_env:
                    collected_returns.append(float(ep_ret[i].item()))
                    if has_success:
                        succ_val = float(
                            env.metrics_manager._episode_sums["success"][i].item()
                            if "success"
                            in getattr(env.metrics_manager, "_episode_sums", {})
                            else 0.0
                        )
                        collected_success.append(succ_val)
                    done_counts[i] += 1
                ep_ret[i] = 0.0
            if bool(torch.all(done_counts >= episodes_per_env).item()):
                break
    return {
        "mean_return": float(np.mean(collected_returns)) if collected_returns else 0.0,
        "std_return": float(np.std(collected_returns)) if collected_returns else 0.0,
        "episodes": len(collected_returns),
    }


@torch.no_grad()
def _eval_policy_cpu(
    policy: torch.nn.Module, env_id: str, episodes: int = 32, seed: int = 999
) -> dict[str, float]:
    policy_cpu = copy.deepcopy(policy).to("cpu").eval()
    env = make_env(env_id)
    returns: list[float] = []
    solved_flags: list[float] = []
    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep)
            ep_r = 0.0
            ep_solved = 0.0
            while True:
                obs_t = torch.as_tensor(obs[None, :], dtype=torch.float32)
                act = policy_cpu(obs_t)[0].cpu().numpy()
                obs, r, term, trunc, info = env.step(act)
                ep_r += float(r)
                if info.get("solved", False):
                    ep_solved = 1.0
                if term or trunc:
                    break
            returns.append(ep_r)
            solved_flags.append(ep_solved)
    finally:
        env.close()
    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "solve_rate": float(np.mean(solved_flags)),
        "episodes": episodes,
    }


def _train_single_ppo_run(
    env_id: str,
    backend: str,
    *,
    seed: int,
    num_envs: int,
    total_iterations: int,
    eval_interval: int,
    log_root: Path,
    device: str = "cuda:0",
) -> tuple[Path, list[dict[str, float]]]:
    os.environ["WANDB_MODE"] = "disabled"
    agent_cfg = copy.deepcopy(load_rl_cfg(env_id))
    assert isinstance(agent_cfg, RslRlOnPolicyRunnerCfg)
    agent_cfg.seed = int(seed)
    agent_cfg.logger = "tensorboard"  # type: ignore[attr-defined]
    agent_cfg.save_interval = max(1, total_iterations)

    run_dir = log_root / f"{env_id}_{backend}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    dump_yaml(run_dir / "params" / "agent.yaml", asdict(agent_cfg))

    if backend == "mjlab":
        base_env = _make_mjlab_env(env_id, num_envs=num_envs, device=device, seed=seed)
        vec_env = RslRlVecEnvWrapper(
            base_env, clip_actions=getattr(agent_cfg, "clip_actions", None)
        )
    elif backend == "newton":
        vec_env = make_newton_vec_env(
            env_id,
            num_envs=num_envs,
            device=device,
            seed=seed,
            use_cuda_graph=True,
            clip_actions=getattr(agent_cfg, "clip_actions", None),
        )
    else:
        raise ValueError(f"Unknown backend {backend!r}")

    runner_cls = load_runner_cls(env_id) or MjlabOnPolicyRunner
    torch.manual_seed(seed)
    np.random.seed(seed)
    runner = runner_cls(vec_env, asdict(agent_cfg), str(run_dir), device=device)

    curve: list[dict[str, float]] = []
    steps_per_iter = int(num_envs) * int(agent_cfg.num_steps_per_env)
    done_iters = 0
    wall_elapsed = 0.0

    ckpt0 = run_dir / "model_0.pt"
    runner.save(str(ckpt0))
    pol0 = load_rslrl_policy(ckpt0, vec_env.num_actions)
    ev0 = _eval_policy_cpu(pol0, env_id, episodes=16, seed=900 + seed * 100)
    curve.append(
        {
            "iteration": 0,
            "env_steps": 0,
            "wall_sec": 0.0,
            "cpu_mean_return": round(ev0["mean_return"], 3),
            "cpu_solve_rate": round(ev0["solve_rate"], 3),
        }
    )

    try:
        while done_iters < total_iterations:
            chunk = min(eval_interval, total_iterations - done_iters)
            _sync_cuda()
            t0 = time.perf_counter()
            runner.learn(
                num_learning_iterations=chunk,
                init_at_random_ep_len=(done_iters == 0),
            )
            _sync_cuda()
            wall_elapsed += time.perf_counter() - t0
            done_iters += chunk
            ckpt_path = run_dir / f"model_{done_iters}.pt"
            runner.save(str(ckpt_path))
            pol = load_rslrl_policy(ckpt_path, vec_env.num_actions)
            ev = _eval_policy_cpu(pol, env_id, episodes=16, seed=900 + seed * 100)
            curve.append(
                {
                    "iteration": done_iters,
                    "env_steps": done_iters * steps_per_iter,
                    "wall_sec": round(wall_elapsed, 2),
                    "cpu_mean_return": round(ev["mean_return"], 3),
                    "cpu_solve_rate": round(ev["solve_rate"], 3),
                }
            )
    finally:
        if hasattr(runner, "logger") and hasattr(runner.logger, "stop_logging_writer"):
            runner.logger.stop_logging_writer()
        vec_env.close()

    return run_dir / f"model_{total_iterations}.pt", curve


def run_ppo_and_cross_playback_benchmark(
    tasks_and_iters: tuple[tuple[str, int, int], ...] = (
        ("myoElbowPose1D6MRandom-v0", 512, 80),
        ("myoHandPoseRandom-v0", 512, 120),
        ("myoLegWalk-v0", 512, 120),
    ),
    seeds: tuple[int, ...] = (0, 1, 2),
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Run matched 3-seed PPO training and 3x3 cross-playback on CPU, mjlab, and Newton."""
    summary: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="myosuite_newton_ppo_") as tmp:
        log_root = Path(tmp)
        for env_id, num_envs, total_iters in tasks_and_iters:
            eval_interval = max(1, total_iters // 4)
            task_res: dict[str, Any] = {
                "num_envs": num_envs,
                "total_iterations": total_iters,
                "seeds": list(seeds),
                "runs": {"mjlab": [], "newton": []},
                "cross_playback": {"trained_on_mjlab": [], "trained_on_newton": []},
            }

            m_eval_env = _make_mjlab_env(env_id, num_envs=32, device=device, seed=888)
            n_eval_env = make_newton_env(
                env_id, num_envs=32, device=device, seed=888, use_cuda_graph=True
            )
            try:
                for backend in ("mjlab", "newton"):
                    for s in seeds:
                        gc.collect()
                        torch.cuda.empty_cache()
                        ckpt, curve = _train_single_ppo_run(
                            env_id,
                            backend,
                            seed=s,
                            num_envs=num_envs,
                            total_iterations=total_iters,
                            eval_interval=eval_interval,
                            log_root=log_root,
                            device=device,
                        )
                        pol = load_rslrl_policy(
                            ckpt, m_eval_env.action_manager.total_action_dim
                        )
                        cpu_ev = _eval_policy_cpu(
                            pol, env_id, episodes=32, seed=2000 + s * 100
                        )
                        mjl_ev = _eval_policy_gpu(pol, m_eval_env, episodes_per_env=1)
                        newt_ev = _eval_policy_gpu(pol, n_eval_env, episodes_per_env=1)

                        task_res["runs"][backend].append({"seed": s, "curve": curve})
                        task_res["cross_playback"][f"trained_on_{backend}"].append(
                            {
                                "seed": s,
                                "eval_on_cpu_return": round(cpu_ev["mean_return"], 3),
                                "eval_on_cpu_solve_rate": round(
                                    cpu_ev["solve_rate"], 3
                                ),
                                "eval_on_mjlab_return": round(mjl_ev["mean_return"], 3),
                                "eval_on_newton_return": round(
                                    newt_ev["mean_return"], 3
                                ),
                            }
                        )
            finally:
                m_eval_env.close()
                n_eval_env.close()

            summary[env_id] = task_res
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=("throughput", "parity", "ppo", "all"),
        default="all",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("newton_benchmark_results.json"),
    )
    args = parser.parse_args()

    payload: dict[str, Any] = {}
    if args.suite in ("throughput", "all"):
        payload["throughput"] = run_throughput_benchmark()
    if args.suite in ("parity", "all"):
        payload["parity"] = run_full_episode_parity_benchmark()
    if args.suite in ("ppo", "all"):
        payload["ppo_and_cross_playback"] = run_ppo_and_cross_playback_benchmark()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote benchmark results to {args.out}")


if __name__ == "__main__":
    main()
