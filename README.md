# Reports of the Newton 1.9.0 probes

Permanent copy of the reports behind [MyoHub/myosuite#563](https://github.com/MyoHub/myosuite/issues/563).

Versions: newton 1.9.0, warp-lang 1.20.1, mujoco-core 4.1.0, mujoco-warp 4.1.0, musclemimic_models 1.0.6.

## Conversion

`conversion/` is the artifact of the [CI run of 27 December 2026](https://github.com/MyoHub/myosuite/actions/runs/52089552798) (MyoSuite `dev` at 1e015f13, Linux, CPU). The converted XML files are left out, because the probe writes them again. Repeat it with `.github/newton_probe/newton_compat_probe.py`.

## Trajectories

128 steps from two poses, run on Windows 11 on 27 December 2026 with `.github/newton_probe/newton_dynamics_probe.py`. The local path of the checkout is removed from the files. The bounds are in `settings`.

| File | Model | Engine | Within the bounds |
|---|---|---|---|
| `trajectories/elbow_cpu.json` | `myoElbowPose1D6MRandom-v0` | CPU MuJoCo | yes |
| `trajectories/hand_cpu.json` | `myoHandPoseRandom-v0` | CPU MuJoCo | yes |
| `trajectories/arm_cpu.json` | `myoArmReachRandom-v0` | CPU MuJoCo | yes |
| `trajectories/leg_cpu.json` | `myoLegWalk-v0` | CPU MuJoCo | yes |
| `trajectories/bimanual_cpu.json` | `musclemimic:bimanual` | CPU MuJoCo | yes |
| `trajectories/full_body_cpu.json` | `musclemimic:myofullbody` | CPU MuJoCo | no |
| `trajectories/leg_warp_before_1129.json` | `myoLegWalk-v0` | MuJoCo Warp on the CPU | no |
| `trajectories/leg_warp_with_1129.json` | `myoLegWalk-v0` | MuJoCo Warp on the CPU | yes |

The reports of the CUDA runs are not included.
