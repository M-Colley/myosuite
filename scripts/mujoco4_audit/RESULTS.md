### MuJoCo 3.17.0, 4.0.1 and 4.1.0: model-level audit of MyoSuite

Setup: MyoSuite `dev` at `3395e72a`, myo-sim 0.2.5, musclemimic_models 1.0.6, numpy 2.5.5, torch 2.15.0, Python 3.12, Windows 11 x86-64. Each MuJoCo version runs in its own uv venv with `--override mujoco==<version>`. The three venvs differ only in the MuJoCo packages (`results/freeze-*.txt`). The scripts and the raw tables are on [`M-Colley/myosuite:mujoco4-model-audit`](https://github.com/M-Colley/myosuite/tree/mujoco4-model-audit/scripts/mujoco4_audit). `python scripts/mujoco4_audit/run.py --work ../mujoco4-audit` reproduces the sweep, model, rollout and test results for all three versions. `exo_cable_forces.py`, `chasetag_arena.py` and `bench_step.py` reproduce findings 4 to 6.

#### MuJoCo 4.1.0 compared with 4.0.1

1. **4.1.0 keeps every muscle path of 4.0.1.** In all 26 wrapped-tendon models, the tendon lengths match exactly and the moment arms differ by less than 1e-12 mm. Every tendon jumps at the same places and by the same steps. 3.17.0 vs 4.1.0 therefore gives the same tables as 3.17.0 vs 4.0.1, including the TMAJ, LAT2 and SUP changes of findings 8 to 12. The new wrapping chains (`fa79308f9`) and spools (`a40c5690f`) do not apply. No tendon in myo_sim, musclemimic_models or MyoSuite has two consecutive geom wraps or a `turns` attribute.
2. **The compiled models differ only in the tendon Jacobian layout and in memory sizes.** The lowest-common-ancestor change (`30c53c3d3`) shrinks the stored tendon Jacobian (`nJten`) in 194 of 228 envs, by up to 67 % (Relocate: 1202 to 395 entries). `actuator_acc0` changes by at most 2e-13 in absolute terms, and `tendon_invweight0` by at most 3e-14 relative. All 228 envs compile. The per-geom `solmix` fields are removed, and no model sets `solmix`. The new defaults `opt.fricmix` (max) and `opt.solmix` (average) reproduce the previous mixing for these models.
3. **Rollouts agree up to contact-driven roundoff.** 9 of the 10 parity action streams replay within 1e-6 in every observation. HandReorient8 diverges at step 43 (max abs obs difference 3.9e-4). The published policies keep their mean returns and success rates, with the largest return difference 0.014 on `myoFingerPoseRandom-v0`. 46 of the 70 policy episodes are bit-identical. The ChaseTagFBVs baseline tags in 0 of 20 seeds, as on 4.0.1.
4. **The new cable rule (`69798e647`) has no effect on the torso exosuit.** `myoTorsoExoPoseFixed-v0` contains the only two cables: `Exo_LS_RL` and `Exo_RS_LL`, with stiffness 515.6 N/m, springlength "0 0.37" and no damping. Over 400 states of a seeded random-action rollout, the cable lengths and velocities and `qfrc_spring`, `qfrc_damper` and `qfrc_passive` are bit-identical in both versions. The cables stay taut in these states (0.377 to 0.630 m). A slack cable without damping exerts zero force in both versions.
5. **One test fails only on 4.1.0: `test_arena_fits_every_contact_and_limit_active`.** In its worst case, the body is buried in the hfield with 5 m contact margins (4,479 contacts, 18,053 constraint rows). There, the arena use rises from 26.4 MiB to 42.0 MiB. This fits the 64 MiB arena and raises no `CONTACTFULL` or `CNSTRFULL` warning. The test requires 2x headroom, and 4.1.0 leaves 1.52x. At reset, the arena use falls from 0.31 MiB to 0.09 MiB, and in the buried case without contact margins from 2.79 MiB to 1.83 MiB. Test totals: 3016 passed and 6 failed on 4.0.1, 3015 passed and 7 failed on 4.1.0.
6. **`mj_step` is 1.07x to 1.52x faster on 4.1.0.** All controls are set to 0.5 after the seeded reset. Each time is the minimum over 3 alternating processes with 5 repeats of 1000 steps, pinned to one performance core of an i7-14700K. In Bimanual and LegWalk, the mean contact and constraint counts along the benchmark trajectory match between the versions, so the speedup there comes from the engine. Unpinned runs vary by up to 2x between processes, because Windows moves them between performance and efficiency cores.

   | Env | 4.0.1 (µs/step) | 4.1.0 (µs/step) | Speedup |
   |---|---:|---:|---:|
   | `myoElbowPose1D6MRandom-v0` | 4.9 | 4.6 | 1.07x |
   | `myoHandReorient8-v0` | 36.4 | 30.7 | 1.18x |
   | `myoLegWalk-v0` | 37.2 | 27.1 | 1.37x |
   | `myoTorsoPoseFixed-v0` | 50.0 | 43.4 | 1.15x |
   | `myoChallengeBimanual-v0` | 93.6 | 64.1 | 1.46x |
   | `myoChallengeTableTennisP0-v0` | 168.4 | 110.6 | 1.52x |
   | `myoChallengeChaseTagFBVs-v0` | 510.3 | 353.7 | 1.44x |

7. **mjlab `main` and newton 1.9.0rc1 now require different MuJoCo minor versions.** mujoco-warp 4.1.0 was released on 2026-12-01. newton 1.9.0rc1 requires `mujoco-core~=4.1.0` and `mujoco-warp~=4.1.0`. mjlab `main` (`a982b210`) requires `mujoco-core~=4.0.1` and `mujoco-warp~=4.0.1`, and mjlab 1.6.1 on PyPI requires `mujoco~=3.11.0`. One environment can hold mjlab `main` and newton 1.9.0rc1 only after mjlab moves to 4.1.

#### Correction to the earlier compatibility report in this issue

The [compatibility report](https://github.com/MyoHub/myosuite/issues/818#issuecomment-6903646597) attributed five rollout failures to 4.0.1 and stated that every other CPU test passes on 4.0.1. Both statements are wrong on `dev` `3395e72a`.

- `test_parity` fails for BaodingP2, RelocateP1, HandReorient8 and LegRoughTerrainWalk on 3.17.0 as well, with the same magnitudes as on 4.0.1. These four failures therefore do not come from 4.0.1. The frozen baselines also disagree with 3.17.0 on this machine, so they need regeneration regardless of the 4.x switch.
- Two tests change outcome with 4.0.1: `test_matches_upstream_terra_rollout` (qpos drift 4.9e-2) and `test_baseline_policy_tags_an_idle_player` (finding 14). The earlier report did not list the second test. Its body is unchanged since `7e4f9121`, and it skips itself when the baseline ONNX cannot be downloaded.

#### MuJoCo 4.0.1 compared with 3.17.0

8. **The 4.0.0 side-site rule (`a65050166`) changes the muscle paths of every model that contains an arm or the finger.** The 228 registered CPU envs compile to 26 distinct wrapped-tendon models. 10 of them change, covering 54 env ids: the myo_sim arm (ArmReach, Relocate, TableTennis), the classic MyoArm (Bimanual), the full body (FullBody, Mimic, ChaseTagFB*, MimicBimanual) and the finger (myoFinger, motorFinger, 16 env ids). Elbow, hand, legs, OSL, Soccer and torso models give the same lengths and moment arms in both versions (max abs difference below 1e-12 mm).
9. **TMAJ and LAT2 on the myo_sim arm are 14.81 mm and 12.84 mm shorter on 4.0.1 in every posture.** Their first segment runs from `P1` over `TMAJ_LAThum_cylinder` (r = 7 mm) to `P2`, all on `humerus_r`. `P2` lies 10.3 deg (LAT2: 1.7 deg) past the ray opposite the shared side site, so 4.0.1 wraps the short way. The two arcs differ by 122 deg, which on r = 7 mm is 15.0 mm, close to the measured 14.8 mm. `lengthrange` is authored in the XML, so the offset shifts the operating point by 0.111 (TMAJ) and 0.033 (LAT2) optimal fiber lengths. At qpos0 TMAJ measures 141.7 mm on 4.0.1, below its authored `lengthrange` of [146.3, 243.6] mm, while 3.17.0 gives 156.5 mm.
10. **4.0.1 removes the largest 3.17.0 discontinuities and adds new ones at the supinator.** DELT1 (up to 106.5 mm), BIClong (72.8 mm full body, 40.1 mm myo_sim arm), TMAJ (34.5 mm full body) and the finger `extn` (62.9 mm, 66 jumps across its sweeps) no longer jump. SUP gains a 28.5 mm jump at `pro_sup` = 1.18 rad in every model with the myo_sim arm. Above that angle SUP differs from 3.17.0 by up to 33.0 mm (0.91 optimal fiber lengths).
11. **The classic MyoArm keeps jumps on 4.0.1.** In Bimanual, BIClong jumps 15.0 mm (3.17.0: 83.0 mm), BICshort 14.0 mm (22.5 mm) and SUP 26.5 mm (6.5 mm). The #905 reproduction (elbow sweep at `pro_sup` = 0) gives BIClong 8.17 mm at `elbow_flexion` = 0.0663 rad on 4.0.1 (3.17.0: 9.83 mm at 0.1531 rad). In that sweep BICshort no longer jumps (3.17.0: 9.93 mm).
12. **55 distinct tendons still jump on 4.0.1.** The hand `RI2` (7.1 to 9.8 mm) and the torso `ercspn` (15.2 mm, no side site) jumps are identical in both versions.
13. **The legs change only compile-time constants.** `recfem` is 170.8 mm longer on 3.17.0 at raw `qpos0`, where 3.17.0 wraps it around `KnExt_at_fem_wrap` (7 wrap points vs 5) although the straight segment clears the cylinder. Raw `qpos0` violates the knee joint couplings by 0.052. With the couplings applied, both versions give 511.97 mm. In the compiled models of 212 envs, the physics fields that differ are qpos0-derived constants (`tendon_length0`, `actuator_length0`, `actuator_acc0`, `tendon_invweight0`, `tendon_lengthspring`). None of them enters the dynamics: no muscle uses an automatic peak force (`force < 0`), and no changed tendon has stiffness, a limit or friction loss. Mesh polygon data (`mesh_poly*`) also differs in 43 envs. Whether it causes the contact drift in HandReorient8 and LegRoughTerrainWalk (replays diverge at steps 40 and 29, max obs difference 1.5e-3 and 1.2e-4) is untested.
14. **The published ChaseTag baseline stops working on 4.0.1.** The `myoChallengeChaseTagFBVs-v0` ONNX chaser tags an idle player in 20 of 20 CHASE seeds on 3.17.0 and in 0 of 20 on 4.0.1. `myoArmReachRandom-v0` diverges at step 0, with mean return 745.9 vs 743.8 and 80 % success in both. Elbow, finger, hand, torso and LegWalk policies keep their returns (max abs obs difference 0.015).

#### Other changes from 3.15.0 to 4.1.0

The 3.15 to 3.17 items are active in all three versions of this comparison. They matter relative to the 3.14.0 in `uv.lock`.

| Change (commit) | Version | Applies | Evidence |
|---|---|---|---|
| CPU stepping optimizations (SIMD kernels, sparse contact assembly) | 4.1.0 | yes | Finding 6 |
| Tendon Jacobian stops at the lowest common ancestor (`30c53c3d3`) | 4.1.0 | yes | `nJten` smaller in 194 envs, by up to 67 %; lengths unchanged (findings 1 and 2) |
| Wrapping chains (`fa79308f9`) and spools (`a40c5690f`) | 4.1.0 | no | No consecutive geom wraps and no `turns` attribute |
| Cables become pull-only spring-dampers (`69798e647`) | 4.1.0 | no effect | Two undamped exosuit cables, forces bit-identical (finding 4) |
| Per-geom `solmix` removed, global `fricmix` and `solmix` added (`06d5f051c`, `188926bab`, `49adf9709`) | 4.1.0 | no | No model sets `solmix`; the defaults keep max friction and averaged `solref`/`solimp` |
| `mjContact.H` and `flg_coneHessian` removed (`7842fd7ca`); elliptic-cone Hessian (`3e57ab8a6`) | 4.1.0 | no | Not used in MyoSuite; all 228 envs use the pyramidal cone |
| Capsule-box (`026907613`) and tilted plane-capsule/cylinder (`ce23b6e70`) contact fixes | 4.1.0 | not isolated | Replays match except HandReorient8 from step 43 (finding 3) |
| Filament rendering defaults (`ca95109ec`), orthographic free cameras (`ed8323d45`) | 4.1.0 | no | No MyoSuite code selects Filament or an orthographic camera |
| Side-site homotopy rule (`a65050166`) | 4.0.0 | yes | Findings 8 to 12 |
| Sphere and cylinder wrap-onset stability (`8694cc9ce`) | 4.0.0 | no separate effect found | Models whose paths keep their side match to 1e-12 mm; in the changed models it is confounded with the side-site rule |
| Pair `solref` mixed by `solmix` when unset (`432376a59`) | 4.0.0 | no | All 221 pairs leave `solref` unset, but compiled `pair_solref` is identical in all 228 envs |
| Non-positive-definite inertia bounded by `boundinertia` (`432376a59`) | 4.0.0 | no | `body_mass` and `body_inertia` identical in all 228 envs |
| Same file included twice is rejected (`00057bcef`); stricter compiler checks (`a4c699040`, `b6192732b`) | 4.0.0 | no | All 228 envs compile on 4.0.1 and 4.1.0 |
| RK4 orientation order (`9a7f240f0`); saturated actuators lose implicit derivatives (`c4137ef7c`) | 4.0.0 | no | All 228 envs use Euler and Newton; no `actuatorfrcrange` |
| `cable` plugin and `composite` removed (`1d6cc8ff5`) | 4.0.0 | no | Not used |
| Sparse Cholesky bug of 4.0.0 fixed (`9ae9bad01`) | 4.0.1 | yes | Floor must be `>=4.0.1` |
| `dampratio` uses operational-space inertia (`b3dd9e617`) | 3.15.0 | no | No `dampratio` in myo_sim, musclemimic_models or MyoSuite |
| `mj_setConst` no longer resolves `dampratio`, `springlength="-1 -1"` or statistics (`55c1b585a`, `d6d41f324`) | 3.17.0 | statistics only | Fixed in #832; the runtime `mj_setConst` callers (TableTennis paddle mass, Bimanual object, `uncertainty.py`) do not edit tendon geometry |
| Solver termination scaled by trace(M), `meaninertia` deprecated (`c8362756d`) | 3.17.0 | no | Affects PGS, noslip or disabled islands only; all envs use Newton with islands, and no XML sets `meaninertia` |
| Keyframes no longer copied by `replicate` (`1961e8a2d`) | 3.16.0 | no | No `replicate` |
| `discardvisual` with `inertiafromgeom="true"` rejected (`1db889162`) | 3.16.0 | no | Neither attribute used |

#### Recommended steps

1. Set the floor to `mujoco>=4.0.1` and allow 4.1. Relative to 4.0.1, 4.1.0 changes no muscle path and steps 1.07x to 1.52x faster. Lock 4.1.0 once mjlab accepts it (finding 7).
2. In MyoHub/myo_sim, move the side sites that 4.0.x and 4.1.0 resolve differently from 3.x, following the MuJoCo migration note (side site near the middle of the intended arc). Candidates: the side sites shared by TMAJ, LAT2 and LAT3 on `TMAJ_LAThum_cylinder` (`pos="0.0707 0.0257 0.0645"`) and the SUP side site on `SUP_cylinder`. The 3.17.0 path keeps TMAJ inside its authored `lengthrange`, which suggests the long-way path is the intended one. `tendon_sweep.py` confirms a fix in a few minutes.
3. For 4.1.0, relax the 2x headroom assertion of `test_arena_fits_every_contact_and_limit_active`, or raise `CHASETAG_FB_ARENA_BYTES` to 96 MiB (2.3x over 42.0 MiB). The worst case fits the current 64 MiB without warnings, and the nominal use drops to 0.09 MiB.
4. After step 2, re-evaluate or retrain the checkpoints of the changed models (ChaseTagFBVs baseline, ArmReach, Relocate, TableTennis, Bimanual, FullBody, Mimic). Then regenerate the parity baselines and the TERRA fixture under the new lock.

#### Limits

The sweep moves one joint at a time from qpos0 and two seeded random postures, so jumps elsewhere in joint space can be missed. A jump is a 1001-point grid step that departs from the integrated analytic moment arm by more than 0.05 mm. The mjlab, MJX and newton backends were not run. All runs used one Windows x86-64 machine. The 3.17.0 and 4.0.1 results come from the first run on 2026-12-01. A temp-folder cleanup later deleted package files from those two venvs, so they were reinstalled with the same package versions before the 4.1.0 comparison. Their package lists were recorded after that reinstall.

<details><summary>Full tables (generated by run.py and bench_step.py)</summary>

See [`results/report.md`](results/report.md) for all three version pairs, the per-tendon CSVs [`results/tendon_3.17.0_vs_4.0.1.csv`](results/tendon_3.17.0_vs_4.0.1.csv), [`results/tendon_3.17.0_vs_4.1.0.csv`](results/tendon_3.17.0_vs_4.1.0.csv) and [`results/tendon_4.0.1_vs_4.1.0.csv`](results/tendon_4.0.1_vs_4.1.0.csv), the timings [`results/bench-4.0.1.json`](results/bench-4.0.1.json) and [`results/bench-4.1.0.json`](results/bench-4.1.0.json), and the package lists `results/freeze-*.txt`.

</details>
