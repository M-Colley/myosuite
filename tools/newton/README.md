# MyoSuite Newton Runner & Benchmark Suite (`myosuite-newton`)

Isolated optional package (`tools/newton/`) running MyoSuite's registered `ManagerBasedRlEnvCfg` task definitions on NVIDIA Newton's `SolverMuJoCo` without duplicating any task logic.

## Design

- **Zero per-task code:** `NewtonSimulation` subclasses `mjlab.sim.sim.Simulation` and executes physics through `newton.solvers.SolverMuJoCo` (supporting both eager kernel launches and Warp CUDA-graph capture), while reusing MyoSuite's existing `ManagerBasedRlEnvCfg` observation, reward, termination, command, action, and reset managers directly.
- **Standalone `EnvAccessor` adapter:** Pure `myosuite.terms.*` functions also run without `mjlab` via `myosuite.integrations.newton.NewtonAccessor` and `IndexMapping`.
- **Reproducible benchmark harness:** `myosuite-newton-benchmark` measures:
  1. Step throughput (`CPU`, `mjlab`, `Newton` eager, and `Newton` CUDA-graphed) across matched `num_envs`;
  2. Full-episode open-loop and closed-loop trajectory parity (`CPU` vs `mjlab` vs `Newton`);
  3. Bidirectional trained-policy cross-playback (`train on mjlab -> play on Newton & CPU`, and `train on Newton -> play on mjlab & CPU`);
  4. Matched 3-seed PPO learning curves (`seeds = 0, 1, 2`) using `load_rl_cfg(env_id)` and `MjlabOnPolicyRunner`.

## Installation

Inside a Python >= 3.11 environment with `mujoco>=4.0.1`, `mujoco-warp>=4.0.1`, `warp-lang>=1.19.0`, `mjlab`, `newton`, and `myosuite`:

```bash
uv pip install --no-deps -e tools/newton
```

## Running Benchmarks

```bash
myosuite-newton-benchmark --suite all --out newton_benchmark_results.json
```
