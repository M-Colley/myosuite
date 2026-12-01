### MuJoCo 3.17.0 vs 4.0.1: model-level audit of MyoSuite

Setup: MyoSuite `dev` at `3395e72a`, myo-sim 0.2.5, musclemimic_models 1.0.6, numpy 2.5.5, torch 2.15.0, Python 3.12, Windows 11 x86-64. Each MuJoCo version runs in its own uv venv with `--override mujoco==<version>`. The scripts and the raw tables are on [`M-Colley/myosuite:mujoco4-model-audit`](https://github.com/M-Colley/myosuite/tree/mujoco4-model-audit/scripts/mujoco4_audit). One command reproduces every number below: `python scripts/mujoco4_audit/run.py --work ../mujoco4-audit`.

#### Correction to the earlier compatibility report in this issue

The [compatibility report](https://github.com/MyoHub/myosuite/issues/818#issuecomment-6903646597) attributed five rollout failures to 4.0.1 and stated that every other CPU test passes on 4.0.1. Both statements are wrong on `dev` `3395e72a`.

- `test_parity` fails for BaodingP2, RelocateP1, HandReorient8 and LegRoughTerrainWalk on 3.17.0 as well, with the same magnitudes as on 4.0.1. These four failures therefore do not come from 4.0.1. The frozen baselines also disagree with 3.17.0 on this machine, so they need regeneration regardless of the 4.x switch.
- Two tests change outcome with 4.0.1: `test_matches_upstream_terra_rollout` (qpos drift 4.9e-2) and `test_baseline_policy_tags_an_idle_player` (finding 7). The earlier report did not list the second test. Its body is unchanged since `7e4f9121`, and it skips itself when the baseline ONNX cannot be downloaded.

#### Findings

1. **The 4.0.0 side-site rule (`a65050166`) changes the muscle paths of every model that contains an arm or the finger.** The 228 registered CPU envs compile to 26 distinct wrapped-tendon models. 10 of them change, covering 54 env ids: the myo_sim arm (ArmReach, Relocate, TableTennis), the classic MyoArm (Bimanual), the full body (FullBody, Mimic, ChaseTagFB*, MimicBimanual) and the finger (myoFinger, motorFinger, 16 env ids). Elbow, hand, legs, OSL, Soccer and torso models give the same lengths and moment arms in both versions (max abs difference below 1e-12 mm).
2. **TMAJ and LAT2 on the myo_sim arm are 14.81 mm and 12.84 mm shorter on 4.0.1 in every posture.** Their first segment runs from `P1` over `TMAJ_LAThum_cylinder` (r = 7 mm) to `P2`, all on `humerus_r`. `P2` lies 10.3 deg (LAT2: 1.7 deg) past the ray opposite the shared side site, so 4.0.1 wraps the short way. The two arcs differ by 122 deg, which on r = 7 mm is 15.0 mm, close to the measured 14.8 mm. `lengthrange` is authored in the XML, so the offset shifts the operating point by 0.111 (TMAJ) and 0.033 (LAT2) optimal fiber lengths. At qpos0 TMAJ measures 141.7 mm on 4.0.1, below its authored `lengthrange` of [146.3, 243.6] mm, while 3.17.0 gives 156.5 mm.
3. **4.0.1 removes the largest 3.17.0 discontinuities and adds new ones at the supinator.** DELT1 (up to 106.5 mm), BIClong (72.8 mm full body, 40.1 mm myo_sim arm), TMAJ (34.5 mm full body) and the finger `extn` (62.9 mm, 66 jumps across its sweeps) no longer jump. SUP gains a 28.5 mm jump at `pro_sup` = 1.18 rad in every model with the myo_sim arm. Above that angle SUP differs from 3.17.0 by up to 33.0 mm (0.91 optimal fiber lengths).
4. **The classic MyoArm keeps jumps on 4.0.1.** In Bimanual, BIClong jumps 15.0 mm (3.17.0: 83.0 mm), BICshort 14.0 mm (22.5 mm) and SUP 26.5 mm (6.5 mm). The #905 reproduction (elbow sweep at `pro_sup` = 0) gives BIClong 8.17 mm at `elbow_flexion` = 0.0663 rad on 4.0.1 (3.17.0: 9.83 mm at 0.1531 rad). In that sweep BICshort no longer jumps (3.17.0: 9.93 mm).
5. **55 distinct tendons still jump on 4.0.1.** The hand `RI2` (7.1 to 9.8 mm) and the torso `ercspn` (15.2 mm, no side site) jumps are identical in both versions.
6. **The legs change only compile-time constants.** `recfem` is 170.8 mm longer on 3.17.0 at raw `qpos0`, where 3.17.0 wraps it around `KnExt_at_fem_wrap` (7 wrap points vs 5) although the straight segment clears the cylinder. Raw `qpos0` violates the knee joint couplings by 0.052. With the couplings applied, both versions give 511.97 mm. In the compiled models of 212 envs, the physics fields that differ are qpos0-derived constants (`tendon_length0`, `actuator_length0`, `actuator_acc0`, `tendon_invweight0`, `tendon_lengthspring`). None of them enters the dynamics: no muscle uses an automatic peak force (`force < 0`), and no changed tendon has stiffness, a limit or friction loss. Mesh polygon data (`mesh_poly*`) also differs in 43 envs. Whether it causes the contact drift in HandReorient8 and LegRoughTerrainWalk (replays diverge at steps 40 and 29, max obs difference 1.5e-3 and 1.2e-4) is untested.
7. **The published ChaseTag baseline stops working on 4.0.1.** The `myoChallengeChaseTagFBVs-v0` ONNX chaser tags an idle player in 20 of 20 CHASE seeds on 3.17.0 and in 0 of 20 on 4.0.1. `myoArmReachRandom-v0` diverges at step 0, with mean return 745.9 vs 743.8 and 80 % success in both. Elbow, finger, hand, torso and LegWalk policies keep their returns (max abs obs difference 0.015).

#### Other changes from 3.15.0 to 4.0.1

The 3.15 to 3.17 items are active in both arms of this comparison. They matter relative to the 3.14.0 in `uv.lock`.

| Change (commit) | Version | Applies | Evidence |
|---|---|---|---|
| Side-site homotopy rule (`a65050166`) | 4.0.0 | yes | Findings 1 to 5 |
| Sphere and cylinder wrap-onset stability (`8694cc9ce`) | 4.0.0 | no separate effect found | Models whose paths keep their side match to 1e-12 mm; in the changed models it is confounded with the side-site rule |
| Pair `solref` mixed by `solmix` when unset (`432376a59`) | 4.0.0 | no | All 221 pairs leave `solref` unset, but compiled `pair_solref` is identical in all 228 envs |
| Non-positive-definite inertia bounded by `boundinertia` (`432376a59`) | 4.0.0 | no | `body_mass` and `body_inertia` identical in all 228 envs |
| Same file included twice is rejected (`00057bcef`); stricter compiler checks (`a4c699040`, `b6192732b`) | 4.0.0 | no | All 228 envs compile on 4.0.1 |
| RK4 orientation order (`9a7f240f0`); saturated actuators lose implicit derivatives (`c4137ef7c`) | 4.0.0 | no | All 228 envs use Euler and Newton; no `actuatorfrcrange` |
| `cable` plugin and `composite` removed (`1d6cc8ff5`) | 4.0.0 | no | Not used |
| Sparse Cholesky bug of 4.0.0 fixed (`9ae9bad01`) | 4.0.1 | yes | Floor must be `>=4.0.1` |
| `dampratio` uses operational-space inertia (`b3dd9e617`) | 3.15.0 | no | No `dampratio` in myo_sim, musclemimic_models or MyoSuite |
| `mj_setConst` no longer resolves `dampratio`, `springlength="-1 -1"` or statistics (`55c1b585a`, `d6d41f324`) | 3.17.0 | statistics only | Fixed in #832; the runtime `mj_setConst` callers (TableTennis paddle mass, Bimanual object, `uncertainty.py`) do not edit tendon geometry |
| Solver termination scaled by trace(M), `meaninertia` deprecated (`c8362756d`) | 3.17.0 | no | Affects PGS, noslip or disabled islands only; all envs use Newton with islands, and no XML sets `meaninertia` |
| Keyframes no longer copied by `replicate` (`1961e8a2d`) | 3.16.0 | no | No `replicate` |
| `discardvisual` with `inertiafromgeom="true"` rejected (`1db889162`) | 3.16.0 | no | Neither attribute used |

#### Recommended steps

1. Set the floor to `mujoco>=4.0.1`.
2. In MyoHub/myo_sim, move the side sites that 4.0.1 now resolves differently, following the MuJoCo migration note (side site near the middle of the intended arc). Candidates: the side sites shared by TMAJ, LAT2 and LAT3 on `TMAJ_LAThum_cylinder` (`pos="0.0707 0.0257 0.0645"`) and the SUP side site on `SUP_cylinder`. The 3.17.0 path keeps TMAJ inside its authored `lengthrange`, which suggests the long-way path is the intended one. `tendon_sweep.py` confirms a fix in a few minutes.
3. After step 2, re-evaluate or retrain the checkpoints of the changed models (ChaseTagFBVs baseline, ArmReach, Relocate, TableTennis, Bimanual, FullBody, Mimic). Then regenerate the parity baselines and the TERRA fixture under the 4.0.1 lock.

#### Limits

The sweep moves one joint at a time from qpos0 and two seeded random postures, so jumps elsewhere in joint space can be missed. A jump is a 1001-point grid step that departs from the integrated analytic moment arm by more than 0.05 mm. The mjlab, MJX and newton backends were not run. All runs used one Windows x86-64 machine.

<details><summary>Full tables (generated by run.py)</summary>

See [`results/report_3.17.0_vs_4.0.1.md`](results/report_3.17.0_vs_4.0.1.md) and the per-tendon CSV [`results/tendon_3.17.0_vs_4.0.1.csv`](results/tendon_3.17.0_vs_4.0.1.csv).

</details>
