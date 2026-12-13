# MyoSuite Newton Runner, Multi-Physics Showcase, and Benchmark Suite (`myosuite-newton`)

`myosuite-newton` is an isolated optional package in `tools/newton/` that executes MyoSuite's registered `ManagerBasedRlEnvCfg` tasks on NVIDIA Newton's `SolverMuJoCo` and couples MyoSuite musculoskeletal models to Newton's deformable and continuum solvers.

## Capabilities

- **Shared-config rigid-body runner (`myosuite_newton.sim`):** `NewtonSimulation` subclasses `mjlab.sim.sim.Simulation` and executes physics through `newton.solvers.SolverMuJoCo` with optional Warp CUDA-graph capture. Accordingly, `NewtonManagerBasedRlEnv` reuses MyoSuite's registered observation, reward, termination, command, action, and reset managers directly.
- **Standalone `EnvAccessor` adapter (`myosuite.integrations.newton`):** Pure `myosuite.terms.*` functions evaluate joint states, wrapped muscle kinematics, Hill muscle forces, and site positions directly from `SolverMuJoCo` via `NewtonAccessor` and `IndexMapping`.
- **Two-way coupled multi-physics and hydroelastic tactile biomechanics (`myosuite_newton.showcase`):** `myosuite_newton.showcase` extends `SolverMuJoCo` Hill-muscle models inside one `newton.Model` with:
  1. `SolverVBD` volumetric Neo-Hookean tetrahedral finite-element soft objects grasped by the 39-muscle `MyoHand` via `SolverCoupledProxy`, capturing two-way soft-tissue compression, phalanx flexion arrest, and emergent Hill force-length tension changes;
  2. `SolverImplicitMPM` 3D Drucker-Prager continuum granular beds stepped on by the 80-muscle `MyoLeg` via `SolverCoupledProxy`, capturing two-way foot sinkage, granular crater formation, continuum ground-reaction wrenches, and zero-shot transfer of published MyoSuite locomotion policies onto yielding sand;
  3. `newton.sensors.SensorTactile` hydroelastic fingertip skin-deformation arrays (`1,125` taxels per `MyoHand` across 5 distal phalanges) paired directly with `SolverMuJoCo`, capturing per-digit 2D indentation maps, hydroelastic stiffness scaling, and batched CUDA-graphed scaling up to `256` parallel worlds (`288,000` live taxels).
- **Reproducible benchmark harness (`myosuite_newton.benchmark`):** `myosuite-newton-benchmark` measures step throughput, open-loop and closed-loop trajectory parity, bidirectional policy cross-playback, and 3-seed PPO training curves across `CPU`, `mjlab`, and `Newton`.

## Installation

Install inside a Python >= 3.11 environment containing `newton>=1.9.0`, `mujoco-core>=4.1.0`, `mujoco-warp>=4.1.0`, `warp-lang>=1.20.1`, `mjlab>=1.6.1`, and `myosuite` (removing any `mujoco` 3.x/4.0 wrapper wheel first so `mujoco-core` 4.1 owns the `mujoco` namespace):

```bash
pip uninstall -y mujoco
uv pip install --no-deps -e tools/newton
```

## Usage

Run the rigid-body parity, throughput, and PPO benchmark suite:

```bash
myosuite-newton-benchmark --suite all --out newton_benchmark_results.json
```

Run the coupled `MyoHand + SolverVBD`, `MyoLeg + SolverImplicitMPM`, and `MyoHand + SensorTactile` showcases and render figures:

```bash
myosuite-newton-showcase --out-dir newton_showcase_out
```
