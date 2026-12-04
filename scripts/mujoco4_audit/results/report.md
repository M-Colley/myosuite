MyoSuite `e8e51703`, Python 3.12, Windows AMD64, myo-sim 0.2.5, musclemimic_models 1.0.6, numpy 2.5.5, torch 2.15.0.

### Wrapped tendon sweep: MuJoCo 3.17.0 vs 4.0.1

Each independent hinge and slide joint swept over its range in 1001 points, at qpos0 and 2 seeded random postures (seed 0). Jump: one grid step whose length change departs from the integrated analytic moment arm by more than 0.05 mm. Jump counts are summed over joints and postures. dL/L_opt divides the length difference by the muscle's optimal fiber length (lengthrange span / normalized range span).

| Model (first env id) | Env ids | Wrapping tendons (with side site) | Joints | Tendons with jumps 3.17.0 / 4.0.1 | Largest step 3.17.0 / 4.0.1 (mm) | Tendons changed (> 0.01 mm or jump added/removed) | max abs dL (mm) | max abs dL/L_opt | max abs d moment arm (mm) | max rel. change of compiled actuator/tendon constants |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `motorFingerPoseFixed-v0` | 16 | 5 (1) | 4 | 1 / 0 | 62.878 / 0.046 | 1 | 62.83 | nan | 1.388e-13 | 0 |
| `myoArmReachFixed-v0` | 6 | 52 (51) | 7 | 2 / 3 | 13.531 / 28.523 | 5 | 33.01 | 0.909 | 30.03 | 0.0947 |
| `myoChallengeBaodingP1-v1` | 6 | 33 (33) | 23 | 1 / 1 | 7.865 / 7.865 | 0 | 6.661e-13 | 3.3e-14 | 1.703e-12 | 7.82e-16 |
| `myoChallengeBimanual-v0` | 3 | 60 (59) | 52 | 7 / 8 | 94.221 / 26.550 | 8 | 98.28 | 0.958 | 32.11 | 0.0947 |
| `myoChallengeChaseTagFBP2-v0` | 3 | 134 (132) | 31 | 13 / 11 | 72.817 / 28.523 | 13 | 72.74 | 0.909 | 84.81 | 0.652 |
| `myoChallengeChaseTagFBVs-v0` | 1 | 268 (264) | 62 | 27 / 24 | 106.538 / 28.523 | 27 | 106.5 | 1.08 | 84.81 | 0.652 |
| `myoChallengeChaseTagP1-v0` | 9 | 36 (36) | 14 | 0 / 0 | 0.202 / 0.202 | 0 | 4.441e-13 | 5.95e-15 | 2.88e-13 | 0.652 |
| `myoChallengeDieReorientDemo-v0` | 9 | 33 (33) | 29 | 1 / 1 | 7.098 / 7.098 | 0 | 6.661e-13 | 3.3e-14 | 9.307e-13 | 7.82e-16 |
| `myoChallengeOslRunFixed-v0` | 6 | 22 (22) | 16 | 0 / 0 | 0.224 / 0.224 | 0 | 4.441e-13 | 5.95e-15 | 3.634e-13 | 0.652 |
| `myoChallengeRelocateP1-v0` | 9 | 60 (59) | 33 | 3 / 2 | 40.059 / 28.523 | 5 | 39.95 | 0.909 | 47.38 | 0.0947 |
| `myoChallengeSoccerP1-v0` | 6 | 64 (64) | 17 | 2 / 2 | 6.239 / 6.239 | 0 | 5.551e-13 | 7.92e-15 | 1.464e-12 | 0.652 |
| `myoChallengeTableTennisP0-v0` | 9 | 88 (87) | 32 | 11 / 10 | 95.508 / 28.523 | 9 | 95.51 | 0.972 | 40.29 | 0.0947 |
| `myoElbowPose1D6MExoFixed-v0` | 6 | 5 (5) | 1 | 0 / 0 | 0.112 / 0.112 | 0 | 2.776e-13 | 2.91e-15 | 2.064e-13 | 1.43e-15 |
| `myoElbowPose1D6MFixed-v0` | 6 | 5 (5) | 1 | 0 / 0 | 0.112 / 0.112 | 0 | 2.776e-13 | 2.91e-15 | 2.064e-13 | 1.33e-15 |
| `myoElbowPoseTaskFixed-v0` | 6 | 5 (5) | 1 | 0 / 0 | 0.112 / 0.112 | 0 | 2.776e-13 | 2.91e-15 | 2.064e-13 | 1.33e-15 |
| `myoFatiHandKeyTurnFixed-v0` | 8 | 33 (33) | 24 | 1 / 1 | 9.786 / 9.786 | 0 | 6.661e-13 | 3.3e-14 | 9.298e-13 | 7.82e-16 |
| `myoFatiHandObjHoldFixed-v0` | 8 | 33 (33) | 23 | 1 / 1 | 7.865 / 7.865 | 0 | 6.661e-13 | 3.3e-14 | 1.703e-12 | 7.82e-16 |
| `myoFatiHandPenTwirlFixed-v0` | 8 | 33 (33) | 26 | 1 / 1 | 7.098 / 7.098 | 0 | 7.772e-13 | 3.43e-14 | 2.127e-12 | 7.82e-16 |
| `myoFatiHandPose0Fixed-v0` | 56 | 33 (33) | 23 | 1 / 1 | 7.865 / 7.865 | 0 | 7.216e-13 | 2.32e-14 | 1.562e-11 | 7.57e-15 |
| `myoFatiHandReorient100-v0` | 16 | 33 (33) | 26 | 1 / 1 | 7.098 / 7.098 | 0 | 7.216e-13 | 3.06e-14 | 1.562e-11 | 7.35e-15 |
| `myoFatiLegHillyTerrainWalk-v0` | 18 | 36 (36) | 14 | 0 / 0 | 0.202 / 0.202 | 0 | 4.441e-13 | 5.95e-15 | 2.88e-13 | 0.652 |
| `myoFatiTorsoExoPoseFixed-v0` | 3 | 32 (30) | 3 | 4 / 4 | 15.178 / 15.178 | 0 | 4.441e-13 | 6.41e-15 | 2.866e-12 | 1.88e-08 |
| `myoFatiTorsoPoseFixed-v0` | 3 | 30 (28) | 3 | 4 / 4 | 15.178 / 15.178 | 0 | 4.441e-13 | 6.41e-15 | 2.859e-12 | 0.000265 |
| `myoFullBodyDirectional-v0` | 4 | 134 (132) | 31 | 13 / 11 | 72.817 / 28.521 | 13 | 72.74 | 0.909 | 84.81 | 0.652 |
| `myoMimic-v0` | 1 | 134 (132) | 31 | 13 / 11 | 72.817 / 28.523 | 13 | 72.74 | 0.909 | 84.81 | 0.652 |
| `myoMimicBimanual-v0` | 2 | 70 (68) | 14 | 6 / 8 | 71.107 / 28.521 | 10 | 71.03 | 0.909 | 134.6 | 0.0947 |

#### Tendons that changed (top 40 of 66 distinct by max abs dL; +k = the same result in k more models)

| Model | Tendon | Side site | Largest step 3.17.0 (mm) | Largest step 4.0.1 (mm) | Jumps 3.17.0 / 4.0.1 | New / vanished | max abs dL (mm) at | dL/L_opt | max abs d moment arm (mm) |
|---|---|:-:|---:|---:|---:|---:|---|---:|---:|
| `myoChallengeChaseTagFBVs-v0` | `a1_DELT1_tendon` | yes | 106.538 | 0.186 | 6 / 0 | 0 / 6 | 106.5 at a1_elv_angle_r = -0.6173 (posture 2) | 1.08 | 27.09 |
| `myoChallengeChaseTagFBVs-v0` | `a0_DELT1_tendon_l` | yes | 105.848 | 0.154 | 6 / 0 | 0 / 6 | 105.8 at a0_elv_angle_l = -1.3674 (posture 2) | 1.08 | 37.44 |
| `myoChallengeBimanual-v0` | `BIClong_tendon` | yes | 83.047 | 15.030 | 17 / 6 | 6 / 17 | 98.28 at shoulder_rot = 0.8113 (posture 1) | 0.773 | 28.91 |
| `myoChallengeTableTennisP0-v0` | `DELT1_tendon` | yes | 95.508 | 0.203 | 2 / 1 | 0 / 1 | 95.51 at elv_angle_r = -1.1357 (posture 2) | 0.972 | 20.64 |
| `myoChallengeBimanual-v0` | `DELT1_tendon` | yes | 94.221 | 1.257 | 5 / 4 | 0 / 1 | 94.19 at shoulder_rot = -1.2118 (posture 1) | 0.958 | 31.79 |
| `myoFullBodyDirectional-v0` | `BIClong_tendon` | yes | 72.817 | 0.161 | 6 / 0 | 0 / 6 | 72.74 at elv_angle_r = -1.2732 (posture 1) | 0.572 | 47.52 |
| `myoChallengeChaseTagFBP2-v0 (+2)` | `BIClong_tendon` | yes | 72.817 | 0.161 | 6 / 0 | 0 / 6 | 72.74 at elv_angle_r = -1.2732 (posture 1) | 0.572 | 47.52 |
| `myoChallengeChaseTagFBVs-v0` | `a1_BIClong_tendon` | yes | 72.666 | 0.136 | 2 / 0 | 0 / 2 | 72.61 at a1_shoulder_elv_r = 2.4193 (posture 2) | 0.571 | 33.2 |
| `myoMimicBimanual-v0` | `BIClong_tendon_left` | yes | 71.107 | 12.774 | 4 / 1 | 1 / 4 | 71.03 at shoulder_elv_l = 2.6801 (posture 2) | 0.558 | 43.25 |
| `motorFingerPoseFixed-v0` | `extn` | yes | 62.878 | 0.046 | 66 / 0 | 0 / 66 | 62.83 at IFmcp = -0.3592 (posture 0) | nan | 1.388e-13 |
| `myoChallengeChaseTagFBP2-v0 (+3)` | `TMAJ_tendon` | yes | 34.495 | 0.197 | 4 / 0 | 0 / 4 | 49.28 at elv_angle_r = -0.5781 (posture 1) | 0.37 | 22.73 |
| `myoMimicBimanual-v0` | `TMAJ_tendon_left` | yes | 33.241 | 17.083 | 2 / 2 | 1 / 1 | 47.96 at shoulder_elv_l = 2.5702 (posture 2) | 0.36 | 74.15 |
| `myoChallengeChaseTagFBVs-v0` | `a0_TMAJ_tendon_l` | yes | 25.476 | 14.135 | 4 / 3 | 1 / 2 | 40.26 at a0_shoulder_rot_l = 2.0097 (posture 2) | 0.302 | 41.37 |
| `myoChallengeRelocateP1-v0` | `BIClong_tendon` | yes | 40.059 | 0.131 | 2 / 0 | 0 / 2 | 39.95 at elv_angle_r = -0.4878 (posture 2) | 0.314 | 47.38 |
| `myoFullBodyDirectional-v0` | `BIClong_tendon_left` | yes | 39.625 | 0.147 | 4 / 0 | 0 / 4 | 39.55 at shoulder_elv_l = 1.9323 (posture 2) | 0.311 | 47.53 |
| `myoChallengeChaseTagFBP2-v0 (+2)` | `BIClong_tendon_l` | yes | 39.625 | 0.147 | 4 / 0 | 0 / 4 | 39.55 at shoulder_elv_l = 1.9323 (posture 2) | 0.311 | 47.53 |
| `myoChallengeChaseTagFBVs-v0` | `a1_TMAJ_tendon` | yes | 23.542 | 15.475 | 4 / 4 | 4 / 4 | 38.3 at a1_elv_angle_r = -0.0833 (posture 2) | 0.288 | 38.3 |
| `myoChallengeTableTennisP0-v0` | `TMAJ_tendon` | yes | 20.373 | 13.273 | 5 / 6 | 6 / 5 | 35.12 at elv_angle_r = -1.3478 (posture 2) | 0.264 | 40.29 |
| `myoChallengeBimanual-v0` | `SUP_tendon` | yes | 6.489 | 26.550 | 3 / 3 | 3 / 3 | 34.5 at pro_sup = 1.3132 (posture 1) | 0.95 | 11.51 |
| `myoArmReachFixed-v0 (+6)` | `SUP_tendon` | yes | 0.025 | 28.523 | 0 / 3 | 3 / 0 | 33.01 at pro_sup_r = 1.5708 (posture 2) | 0.909 | 12.37 |
| `myoChallengeChaseTagFBP2-v0 (+3)` | `SUP_tendon_l` | yes | 0.025 | 28.523 | 0 / 3 | 3 / 0 | 33.01 at pro_sup_l = 1.5708 (posture 1) | 0.909 | 12.37 |
| `myoFullBodyDirectional-v0 (+1)` | `SUP_tendon` | yes | 0.025 | 28.521 | 0 / 3 | 3 / 0 | 33.01 at pro_sup_r = 1.5708 (posture 1) | 0.909 | 12.37 |
| `myoFullBodyDirectional-v0 (+1)` | `SUP_tendon_left` | yes | 0.025 | 28.521 | 0 / 3 | 3 / 0 | 33.01 at pro_sup_l = 1.5708 (posture 2) | 0.909 | 12.37 |
| `myoChallengeBimanual-v0` | `BICshort_tendon` | yes | 22.453 | 14.025 | 6 / 2 | 2 / 6 | 28.48 at pro_sup = 1.5708 (posture 0) | 0.16 | 13.49 |
| `myoChallengeBimanual-v0` | `TMAJ_tendon` | yes | 4.860 | 4.482 | 1 / 1 | 1 / 1 | 19.62 at shoulder_elv = 2.9378 (posture 2) | 0.147 | 32.11 |
| `myoChallengeChaseTagFBVs-v0` | `a1_TMAJ_tendon_l` | yes | 4.587 | 4.601 | 1 / 1 | 1 / 1 | 19.4 at a1_shoulder_elv_l = 3.1200 (posture 2) | 0.146 | 3.779 |
| `myoMimicBimanual-v0` | `DELT1_tendon_left` | yes | 15.641 | 10.754 | 4 / 4 | 4 / 4 | 15.54 at shoulder_rot_l = 0.2835 (posture 2) | 0.158 | 134.6 |
| `myoArmReachFixed-v0 (+2)` | `TMAJ_tendon` | yes | 0.134 | 0.134 | 0 / 0 | 0 / 0 | 14.81 at shoulder_elv_r = 1.3479 (posture 2) | 0.111 | 2.22e-13 |
| `myoFullBodyDirectional-v0` | `TMAJ_tendon_left` | yes | 0.135 | 0.135 | 0 / 0 | 0 / 0 | 14.81 at shoulder_rot_l = 1.5626 (posture 2) | 0.111 | 3.296e-13 |
| `myoChallengeChaseTagFBP2-v0 (+1)` | `TMAJ_tendon_l` | yes | 0.135 | 0.135 | 0 / 0 | 0 / 0 | 14.81 at shoulder_elv_l = 1.9795 (posture 0) | 0.111 | 2.776e-13 |
| `myoMimicBimanual-v0` | `LAT3_tendon_left` | yes | 14.809 | 7.800 | 4 / 4 | 4 / 4 | 14.56 at shoulder_elv_l = 1.3322 (posture 2) | 0.095 | 23.84 |
| `myoArmReachFixed-v0` | `LAT3_tendon` | yes | 13.531 | 7.800 | 1 / 1 | 1 / 1 | 13.52 at elv_angle_r = -0.1186 (posture 2) | 0.0882 | 23.84 |
| `myoChallengeChaseTagFBVs-v0` | `a0_LAT3_tendon` | yes | 13.448 | 5.637 | 4 / 3 | 3 / 4 | 13.52 at a0_elv_angle_r = -1.0218 (posture 2) | 0.0882 | 84.81 |
| `myoChallengeChaseTagFBVs-v0` | `a1_LAT3_tendon` | yes | 13.425 | 7.234 | 3 / 3 | 3 / 3 | 13.31 at a1_shoulder_elv_r = 0.7038 (posture 2) | 0.0868 | 38.65 |
| `myoChallengeTableTennisP0-v0` | `LAT3_tendon` | yes | 13.261 | 7.549 | 2 / 3 | 3 / 2 | 13.23 at elv_angle_r = -0.6959 (posture 1) | 0.0863 | 24.99 |
| `myoFullBodyDirectional-v0` | `LAT3_tendon_left` | yes | 13.248 | 7.560 | 1 / 1 | 1 / 1 | 13.21 at shoulder_rot_l = 1.4819 (posture 2) | 0.0862 | 20.49 |
| `myoChallengeChaseTagFBP2-v0 (+2)` | `LAT3_tendon_l` | yes | 13.248 | 7.560 | 1 / 1 | 1 / 1 | 13.21 at shoulder_rot_l = 1.4819 (posture 2) | 0.0862 | 20.49 |
| `myoChallengeTableTennisP0-v0` | `LAT2_tendon` | yes | 0.160 | 0.160 | 0 / 0 | 0 / 0 | 12.84 at elv_angle_r = 0.2780 (posture 2) | 0.0325 | 5.49e-13 |
| `myoChallengeChaseTagFBVs-v0` | `a1_LAT2_tendon` | yes | 0.219 | 0.219 | 0 / 0 | 0 / 0 | 12.84 at a1_shoulder_elv_r = 2.3754 (posture 2) | 0.0325 | 4.58e-13 |
| `myoFullBodyDirectional-v0` | `LAT2_tendon_left` | yes | 0.178 | 0.178 | 0 / 0 | 0 / 0 | 12.84 at shoulder_rot_l = 0.8442 (posture 2) | 0.0325 | 4.233e-13 |

#### Tendons that still jump on 4.0.1 (top 40 of 55 distinct by largest step on 4.0.1; +k = the same result in k more models)

| Model | Tendon | Side site | Largest step 3.17.0 (mm) | Largest step 4.0.1 (mm) | Jumps 3.17.0 / 4.0.1 | New / vanished | max abs dL (mm) at | dL/L_opt | max abs d moment arm (mm) |
|---|---|:-:|---:|---:|---:|---:|---|---:|---:|
| `myoArmReachFixed-v0 (+6)` | `SUP_tendon` | yes | 0.025 | 28.523 | 0 / 3 | 3 / 0 | 33.01 at pro_sup_r = 1.5708 (posture 2) | 0.909 | 12.37 |
| `myoChallengeChaseTagFBP2-v0 (+3)` | `SUP_tendon_l` | yes | 0.025 | 28.523 | 0 / 3 | 3 / 0 | 33.01 at pro_sup_l = 1.5708 (posture 1) | 0.909 | 12.37 |
| `myoFullBodyDirectional-v0 (+1)` | `SUP_tendon` | yes | 0.025 | 28.521 | 0 / 3 | 3 / 0 | 33.01 at pro_sup_r = 1.5708 (posture 1) | 0.909 | 12.37 |
| `myoFullBodyDirectional-v0 (+1)` | `SUP_tendon_left` | yes | 0.025 | 28.521 | 0 / 3 | 3 / 0 | 33.01 at pro_sup_l = 1.5708 (posture 2) | 0.909 | 12.37 |
| `myoChallengeBimanual-v0` | `SUP_tendon` | yes | 6.489 | 26.550 | 3 / 3 | 3 / 3 | 34.5 at pro_sup = 1.3132 (posture 1) | 0.95 | 11.51 |
| `myoMimicBimanual-v0` | `TMAJ_tendon_left` | yes | 33.241 | 17.083 | 2 / 2 | 1 / 1 | 47.96 at shoulder_elv_l = 2.5702 (posture 2) | 0.36 | 74.15 |
| `myoChallengeChaseTagFBVs-v0` | `a1_TMAJ_tendon` | yes | 23.542 | 15.475 | 4 / 4 | 4 / 4 | 38.3 at a1_elv_angle_r = -0.0833 (posture 2) | 0.288 | 38.3 |
| `myoFatiTorsoExoPoseFixed-v0 (+1)` | `ercspn_r_tendon` | no | 15.178 | 15.178 | 5 / 5 | 0 / 0 | 3.053e-13 at flex_extension = -0.8198 (posture 1) | 1.69e-15 | 2.866e-12 |
| `myoChallengeBimanual-v0` | `BIClong_tendon` | yes | 83.047 | 15.030 | 17 / 6 | 6 / 17 | 98.28 at shoulder_rot = 0.8113 (posture 1) | 0.773 | 28.91 |
| `myoChallengeChaseTagFBVs-v0` | `a0_TMAJ_tendon_l` | yes | 25.476 | 14.135 | 4 / 3 | 1 / 2 | 40.26 at a0_shoulder_rot_l = 2.0097 (posture 2) | 0.302 | 41.37 |
| `myoChallengeBimanual-v0` | `BICshort_tendon` | yes | 22.453 | 14.025 | 6 / 2 | 2 / 6 | 28.48 at pro_sup = 1.5708 (posture 0) | 0.16 | 13.49 |
| `myoChallengeTableTennisP0-v0` | `TMAJ_tendon` | yes | 20.373 | 13.273 | 5 / 6 | 6 / 5 | 35.12 at elv_angle_r = -1.3478 (posture 2) | 0.264 | 40.29 |
| `myoMimicBimanual-v0` | `BIClong_tendon_left` | yes | 71.107 | 12.774 | 4 / 1 | 1 / 4 | 71.03 at shoulder_elv_l = 2.6801 (posture 2) | 0.558 | 43.25 |
| `myoMimicBimanual-v0` | `DELT1_tendon_left` | yes | 15.641 | 10.754 | 4 / 4 | 4 / 4 | 15.54 at shoulder_rot_l = 0.2835 (posture 2) | 0.158 | 134.6 |
| `myoFatiTorsoExoPoseFixed-v0 (+1)` | `ercspn_l_tendon` | no | 10.165 | 10.165 | 4 / 4 | 0 / 0 | 2.776e-13 at flex_extension = -0.9377 (posture 1) | 1.67e-15 | 9.992e-13 |
| `myoFatiHandKeyTurnFixed-v0` | `RI2_tendon` | yes | 9.786 | 9.786 | 4 / 4 | 0 / 0 | 1.527e-13 at mcp2_flexion = 0.1759 (posture 2) | 4.18e-15 | 7.338e-13 |
| `myoChallengeBimanual-v0` | `RI2_tendon` | yes | 8.518 | 8.518 | 4 / 4 | 0 / 0 | 2.637e-13 at mcp2_abduction = -0.0262 (posture 1) | 7.22e-15 | 4.88e-12 |
| `myoFatiHandPose0Fixed-v0` | `RI2_tendon_r` | yes | 7.865 | 7.865 | 4 / 4 | 0 / 0 | 3.261e-13 at mcp2_flexion_r = 0.0314 (posture 1) | 8.93e-15 | 1.562e-11 |
| `myoChallengeBaodingP1-v1 (+1)` | `RI2_tendon` | yes | 7.865 | 7.865 | 4 / 4 | 0 / 0 | 1.527e-13 at mcp2_flexion = 0.2152 (posture 2) | 4.18e-15 | 1.703e-12 |
| `myoMimicBimanual-v0` | `LAT3_tendon_left` | yes | 14.809 | 7.800 | 4 / 4 | 4 / 4 | 14.56 at shoulder_elv_l = 1.3322 (posture 2) | 0.095 | 23.84 |
| `myoArmReachFixed-v0` | `LAT3_tendon` | yes | 13.531 | 7.800 | 1 / 1 | 1 / 1 | 13.52 at elv_angle_r = -0.1186 (posture 2) | 0.0882 | 23.84 |
| `myoFullBodyDirectional-v0` | `LAT3_tendon_left` | yes | 13.248 | 7.560 | 1 / 1 | 1 / 1 | 13.21 at shoulder_rot_l = 1.4819 (posture 2) | 0.0862 | 20.49 |
| `myoChallengeChaseTagFBP2-v0 (+2)` | `LAT3_tendon_l` | yes | 13.248 | 7.560 | 1 / 1 | 1 / 1 | 13.21 at shoulder_rot_l = 1.4819 (posture 2) | 0.0862 | 20.49 |
| `myoChallengeTableTennisP0-v0` | `LAT3_tendon` | yes | 13.261 | 7.549 | 2 / 3 | 3 / 2 | 13.23 at elv_angle_r = -0.6959 (posture 1) | 0.0863 | 24.99 |
| `myoChallengeChaseTagFBVs-v0` | `a1_LAT3_tendon` | yes | 13.425 | 7.234 | 3 / 3 | 3 / 3 | 13.31 at a1_shoulder_elv_r = 0.7038 (posture 2) | 0.0868 | 38.65 |
| `myoChallengeDieReorientDemo-v0 (+3)` | `RI2_tendon` | yes | 7.098 | 7.098 | 3 / 3 | 0 / 0 | 1.527e-13 at mcp2_abduction = 0.2021 (posture 1) | 4.18e-15 | 7.338e-13 |
| `myoFatiHandReorient100-v0` | `RI2_tendon_r` | yes | 7.098 | 7.098 | 4 / 4 | 0 / 0 | 3.261e-13 at mcp2_flexion_r = 0.0314 (posture 1) | 8.93e-15 | 1.562e-11 |
| `myoChallengeBimanual-v0` | `SUBSC_tendon` | yes | 12.514 | 6.574 | 5 / 5 | 4 / 4 | 12.44 at shoulder_rot = -1.0322 (posture 2) | 0.162 | 32 |
| `myoChallengeTableTennisP0-v0` | `rect_abd_l_tendon` | yes | 6.349 | 6.349 | 3 / 3 | 0 / 0 | 4.996e-13 at flex_extension = -0.6095 (posture 2) | 1.53e-15 | 2.47e-12 |
| `myoChallengeChaseTagFBP2-v0 (+7)` | `rect_abd_l_tendon` | yes | 6.239 | 6.239 | 2 / 2 | 0 / 0 | 2.22e-13 at flex_extension = -0.7041 (posture 0) | 6.82e-16 | 6.384e-13 |
| `myoChallengeChaseTagFBP2-v0 (+8)` | `rect_abd_r_tendon` | yes | 6.239 | 6.239 | 2 / 2 | 0 / 0 | 2.22e-13 at flex_extension = 0.3751 (posture 2) | 6.82e-16 | 8.327e-13 |
| `myoChallengeChaseTagFBVs-v0` | `a0_LAT3_tendon` | yes | 13.448 | 5.637 | 4 / 3 | 3 / 4 | 13.52 at a0_elv_angle_r = -1.0218 (posture 2) | 0.0882 | 84.81 |
| `myoChallengeChaseTagFBP2-v0 (+2)` | `LAT3_tendon` | yes | 10.247 | 5.637 | 3 / 3 | 3 / 3 | 10.21 at elv_angle_r = 0.0777 (posture 1) | 0.0666 | 84.81 |
| `myoFullBodyDirectional-v0` | `DELT1_tendon_left` | yes | 7.764 | 4.725 | 1 / 1 | 1 / 1 | 7.649 at shoulder_rot_l = 2.0244 (posture 2) | 0.0778 | 69.37 |
| `myoChallengeChaseTagFBP2-v0 (+2)` | `DELT1_tendon_l` | yes | 7.764 | 4.725 | 1 / 1 | 1 / 1 | 7.649 at shoulder_rot_l = 2.0244 (posture 2) | 0.0778 | 69.37 |
| `myoChallengeChaseTagFBVs-v0` | `a1_TMAJ_tendon_l` | yes | 4.587 | 4.601 | 1 / 1 | 1 / 1 | 19.4 at a1_shoulder_elv_l = 3.1200 (posture 2) | 0.146 | 3.779 |
| `myoChallengeBimanual-v0` | `TMAJ_tendon` | yes | 4.860 | 4.482 | 1 / 1 | 1 / 1 | 19.62 at shoulder_elv = 2.9378 (posture 2) | 0.147 | 32.11 |
| `myoChallengeChaseTagFBVs-v0` | `a0_LAT3_tendon_l` | yes | 8.241 | 4.281 | 2 / 2 | 2 / 2 | 8.221 at a0_shoulder_rot_l = 1.4673 (posture 2) | 0.0536 | 20.54 |
| `myoChallengeTableTennisP0-v0` | `m_glenohum_ligament` | yes | 2.937 | 3.033 | 1 / 1 | 1 / 1 | 3.012 at shoulder_rot_r = -1.3878 (posture 1) | nan | 10.64 |
| `myoChallengeChaseTagFBVs-v0` | `a1_SUPSP_tendon` | yes | 6.534 | 2.926 | 2 / 2 | 1 / 1 | 6.434 at a1_shoulder_elv_r = 1.1248 (posture 2) | 0.0718 | 46.91 |

### Compiled mjModel fields: MuJoCo 3.17.0 vs 4.0.1 (228 registered CPU envs)

| Field | Envs that differ | max abs diff | max rel diff | Env with the largest diff |
|---|---:|---:|---:|---|
| `nbuffer` | 228 | 1.45e+04 | 0.0175 | `myoChallengeChaseTagFBVs-v0` |
| `actuator_acc0` | 212 | 29.3 | 0.652 | `myoChallengeChaseTagP1-v0` |
| `actuator_length0` | 212 | 0.171 | 0.247 | `myoChallengeChaseTagFBVs-v0` |
| `mesh_pathadr` | 212 | 207 | 0.00575 | `myoChallengeChaseTagFBVs-v0` |
| `npaths` | 212 | 208 | 0.00573 | `myoChallengeChaseTagFBVs-v0` |
| `tendon_invweight0` | 212 | 67.3 | 0.876 | `myoChallengeChaseTagP1-v0` |
| `tendon_length0` | 212 | 0.171 | 0.247 | `myoChallengeChaseTagFBVs-v0` |
| `body_invweight0` | 191 | 1.15e-10 | 4.79e-13 | `myoChallengeChaseTagFBVs-v0` |
| `dof_invweight0` | 191 | 1.98e-10 | 6.37e-13 | `myoChallengeChaseTagFBVs-v0` |
| `tendon_lengthspring` | 161 | 0.0148 | 0.0947 | `myoChallengeChaseTagFBP2-v0` |
| `dof_M0` | 160 | 5.33e-15 | 4.82e-15 | `myoChallengeTableTennisP0-v0` |
| `cam_mat0` | 155 | 4.44e-16 | 5.68e-05 | `myoChallengeTableTennisP0-v0` |
| `tex_pathadr` | 120 | 109 | 0.00571 | `myoChallengeTableTennisP0-v0` |
| `cam_pos0` | 109 | 2.22e-16 | 2.78e-05 | `myoArmReachFixed-v0` |
| `cam_poscom0` | 109 | 3.33e-16 | 4.15e-14 | `myoChallengeTableTennisP0-v0` |
| `dof_length` | 100 | 1.67e-16 | 8.55e-16 | `myoChallengeChaseTagFBVs-v0` |
| `body_pos` | 72 | 2.73e-17 | 1.4e-14 | `myoFatiHandPose0Fixed-v0` |
| `body_quat` | 72 | 2.6e-17 | 1.6e-14 | `myoFatiHandPose0Fixed-v0` |
| `stat.meaninertia` | 71 | 1.78e-15 | 7.7e-16 | `myoChallengeTableTennisP0-v0` |
| `mesh_polyvertadr` | 43 | 202 | 1 | `myoChallengeOslRunFixed-v0` |
| `mesh_polyvertnum` | 43 | 112 | 28 | `myoChallengeOslRunFixed-v0` |
| `mesh_polymap` | 22 | 2.1e+03 | 6.38e+14 | `myoChallengeOslRunFixed-v0` |
| `mesh_polynormal` | 22 | 2 | 1e+12 | `myoChallengeChaseTagFBVs-v0` |
| `mesh_polyvert` | 22 | 5.66e+04 | 2.93e+15 | `myoChallengeOslRunFixed-v0` |
| `stat.meansize` | 22 | 1.39e-17 | 1.87e-16 | `myoArmReachFixed-v0` |
| `mesh_polymap#sha1` | 21 | 195 | 8.69 | `myoChallengeBimanual-v0` |
| `mesh_polynormal#sha1` | 21 | 227 | 227 | `myoElbowPose1D6MExoFixed-v0` |
| `mesh_polyvert#sha1` | 21 | 233 | 1.85e+14 | `myoElbowPose1D6MExoFixed-v0` |
| `actuator_lengthrange` | 12 | 1.94e-16 | 7.84e-16 | `myoFatiFingerPoseFixed-v0` |
| `light_poscom0` | 12 | 2.22e-16 | 4.34e-16 | `myoArmReachFixed-v0` |
| `hfield_data` | 6 | 0.234 | 2.05e+11 | `myoChallengeChaseTagP2eval-v0` |
| `stat.center` | 4 | 2.22e-16 | 4.44e-15 | `myoFullBodyDirectional-v0` |
| `stat.extent` | 4 | 4.44e-16 | 2.03e-16 | `myoFullBodyDirectional-v0` |
| `eq_data` | 3 | 1.11e-16 | 4.81e-15 | `myoFatiTorsoExoPoseFixed-v0` |

Fields only in 3.17.0: `flex_vertedge`, `flex_vertedgeadr`, `flex_vertedgenum`, `flex_vertmetric`, `flexvert_J_colind`, `flexvert_J_rowadr`, `flexvert_J_rownnz`, `nJfv`

Fields only in 4.0.1: `flex_plasticadr`, `flex_plasticmode`, `flex_vertcell`, `flex_yield`, `geom_castshadow`, `jnt_plasticadr`, `jnt_springyield`, `key_plastic`, `nplastic`, `tendon_plasticadr`, `tendon_springyield`, `tendon_type`

### Open-loop replay of the parity action streams: MuJoCo 3.17.0 vs 4.0.1

Same actions and reset states in both versions. Divergence: first step with any obs component differing by more than 1e-06.

| Env | Steps | max abs d obs | max abs d reward | max abs d qpos | First divergent step | Termination flags equal |
|---|---:|---:|---:|---:|---:|:-:|
| `myoChallengeBaodingP2-v1` | 200 | 1.19e-07 | 1.43e-08 | 1.15e-07 | None | yes |
| `myoChallengeRelocateP1-v0` | 200 | 0.0676 | 0.0267 | 0.0676 | 0 | no |
| `myoElbowPose1D6MFixed-v0` | 200 | 0 | 2.44e-15 | 2.44e-15 | None | yes |
| `myoElbowPose1D6MRandom-v0` | 200 | 0 | 2.44e-15 | 2.44e-15 | None | yes |
| `myoFingerPoseFixed-v0` | 100 | 0 | 1.81e-11 | 2.2e-10 | None | yes |
| `myoFingerPoseRandom-v0` | 100 | 0 | 4.11e-11 | 2.2e-10 | None | yes |
| `myoHandPoseRandom-v0` | 200 | 0 | 1.24e-14 | 9.3e-14 | None | yes |
| `myoHandReorient8-v0` | 200 | 0.00148 | 1.8e-06 | 7.89e-06 | 40 | yes |
| `myoLegRoughTerrainWalk-v0` | 200 | 0.000118 | 9.07e-05 | 3.52e-05 | 29 | yes |
| `myoLegWalk-v0` | 200 | 0 | 1.37e-13 | 4.43e-14 | None | yes |

### Closed-loop rollouts of the published default policies (mean action): MuJoCo 3.17.0 vs 4.0.1

Episode seeds 0..n-1, same checkpoint in both versions. Return and success are means over episodes; max abs d obs is taken over the common steps of each episode pair.

| Env | Episodes | Return 3.17.0 | Return 4.0.1 | max abs d return | Success 3.17.0 | Success 4.0.1 | Episode length 3.17.0 / 4.0.1 | Episodes bit-identical | Median first divergent step | max abs d obs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `myoArmReachRandom-v0` | 10 | 745.884 | 743.785 | 24 | 80% | 80% | 150 / 150 | 0/10 | 0 | 0.471 |
| `myoElbowPose1D6MRandom-v0` | 10 | 771.245 | 771.245 | 2.27e-13 | 100% | 100% | 100 / 100 | 3/10 | 100 | 8.88e-16 |
| `myoFingerPoseRandom-v0` | 10 | 721.165 | 721.164 | 0.00777 | 90% | 90% | 100 / 100 | 1/10 | 98 | 0.0145 |
| `myoHandPose1Fixed-v0` | 10 | 513.276 | 513.276 | 1.14e-13 | 100% | 100% | 100 / 100 | 0/10 | 100 | 5.68e-14 |
| `myoHandReachRandom-v0` | 10 | 689.726 | 689.726 | 7.22e-09 | 80% | 80% | 100 / 100 | 5/10 | 100 | 3.67e-06 |
| `myoLegWalk-v0` | 10 | 2032.212 | 2032.212 | 1.66e-06 | 0% | 0% | 161 / 161 | 0/10 | 153 | 2.03e-06 |
| `myoTorsoPoseFixed-v0` | 10 | 1493.843 | 1493.843 | 1.14e-12 | 100% | 100% | 200 / 200 | 10/10 | 200 | 0 |

### `myoChallengeChaseTagFBVs-v0` baseline ONNX chaser vs an idle player

Protocol of `test_baseline_policy_tags_an_idle_player` (600 steps), over the first CHASE seeds instead of one.

| Version | Episodes | Tagged | Mean steps | Mean return | Seeds tagged |
|---|---:|---:|---:|---:|---|
| 3.17.0 | 20 | 20 | 306 | 176.23 | 1, 6, 9, 11, 14, 21, 23, 24, 27, 30, 34, 35, 36, 37, 38, 42, 47, 48, 49, 51 |
| 4.0.1 | 20 | 0 | 495 | 195.67 |  |

### CPU test suite (`pytest -o addopts= myosuite/tests -m not slow and not mjlab`): MuJoCo 3.17.0 vs 4.0.1

| Version | passed | failure | error | skipped |
|---|---:|---:|---:|---:|
| 3.17.0 | 3018 | 4 | 0 | 114 |
| 4.0.1 | 3016 | 6 | 0 | 114 |

Tests whose outcome differs (2):

- `myosuite.tests.test_chase_tag_registry.TestChaseTagFullbodyBody::test_baseline_policy_tags_an_idle_player`: passed -> failure
- `myosuite.tests.test_terra::test_matches_upstream_terra_rollout`: passed -> failure

### Wrapped tendon sweep: MuJoCo 3.17.0 vs 4.1.0

Each independent hinge and slide joint swept over its range in 1001 points, at qpos0 and 2 seeded random postures (seed 0). Jump: one grid step whose length change departs from the integrated analytic moment arm by more than 0.05 mm. Jump counts are summed over joints and postures. dL/L_opt divides the length difference by the muscle's optimal fiber length (lengthrange span / normalized range span).

| Model (first env id) | Env ids | Wrapping tendons (with side site) | Joints | Tendons with jumps 3.17.0 / 4.1.0 | Largest step 3.17.0 / 4.1.0 (mm) | Tendons changed (> 0.01 mm or jump added/removed) | max abs dL (mm) | max abs dL/L_opt | max abs d moment arm (mm) | max rel. change of compiled actuator/tendon constants |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `motorFingerPoseFixed-v0` | 16 | 5 (1) | 4 | 1 / 0 | 62.878 / 0.046 | 1 | 62.83 | nan | 1.492e-13 | 0 |
| `myoArmReachFixed-v0` | 6 | 52 (51) | 7 | 2 / 3 | 13.531 / 28.523 | 5 | 33.01 | 0.909 | 30.03 | 0.0947 |
| `myoChallengeBaodingP1-v1` | 6 | 33 (33) | 23 | 1 / 1 | 7.865 / 7.865 | 0 | 6.661e-13 | 3.3e-14 | 1.703e-12 | 3.7e-15 |
| `myoChallengeBimanual-v0` | 3 | 60 (59) | 52 | 7 / 8 | 94.221 / 26.550 | 8 | 98.28 | 0.958 | 32.11 | 0.0947 |
| `myoChallengeChaseTagFBP2-v0` | 3 | 134 (132) | 31 | 13 / 11 | 72.817 / 28.523 | 13 | 72.74 | 0.909 | 84.81 | 0.652 |
| `myoChallengeChaseTagFBVs-v0` | 1 | 268 (264) | 62 | 27 / 24 | 106.538 / 28.523 | 27 | 106.5 | 1.08 | 84.81 | 0.652 |
| `myoChallengeChaseTagP1-v0` | 9 | 36 (36) | 14 | 0 / 0 | 0.202 / 0.202 | 0 | 4.441e-13 | 5.95e-15 | 2.88e-13 | 0.652 |
| `myoChallengeDieReorientDemo-v0` | 9 | 33 (33) | 29 | 1 / 1 | 7.098 / 7.098 | 0 | 6.661e-13 | 3.3e-14 | 9.307e-13 | 3.7e-15 |
| `myoChallengeOslRunFixed-v0` | 6 | 22 (22) | 16 | 0 / 0 | 0.224 / 0.224 | 0 | 4.441e-13 | 5.95e-15 | 3.634e-13 | 0.652 |
| `myoChallengeRelocateP1-v0` | 9 | 60 (59) | 33 | 3 / 2 | 40.059 / 28.523 | 5 | 39.95 | 0.909 | 47.38 | 0.0947 |
| `myoChallengeSoccerP1-v0` | 6 | 64 (64) | 17 | 2 / 2 | 6.239 / 6.239 | 0 | 5.551e-13 | 7.92e-15 | 1.464e-12 | 0.652 |
| `myoChallengeTableTennisP0-v0` | 9 | 88 (87) | 32 | 11 / 10 | 95.508 / 28.523 | 9 | 95.51 | 0.972 | 40.29 | 0.0947 |
| `myoElbowPose1D6MExoFixed-v0` | 6 | 5 (5) | 1 | 0 / 0 | 0.112 / 0.112 | 0 | 2.776e-13 | 2.91e-15 | 2.064e-13 | 1.43e-15 |
| `myoElbowPose1D6MFixed-v0` | 6 | 5 (5) | 1 | 0 / 0 | 0.112 / 0.112 | 0 | 2.776e-13 | 2.91e-15 | 2.064e-13 | 1.33e-15 |
| `myoElbowPoseTaskFixed-v0` | 6 | 5 (5) | 1 | 0 / 0 | 0.112 / 0.112 | 0 | 2.776e-13 | 2.91e-15 | 2.064e-13 | 1.33e-15 |
| `myoFatiHandKeyTurnFixed-v0` | 8 | 33 (33) | 24 | 1 / 1 | 9.786 / 9.786 | 0 | 6.661e-13 | 3.3e-14 | 9.298e-13 | 3.7e-15 |
| `myoFatiHandObjHoldFixed-v0` | 8 | 33 (33) | 23 | 1 / 1 | 7.865 / 7.865 | 0 | 6.661e-13 | 3.3e-14 | 1.703e-12 | 3.7e-15 |
| `myoFatiHandPenTwirlFixed-v0` | 8 | 33 (33) | 26 | 1 / 1 | 7.098 / 7.098 | 0 | 7.772e-13 | 3.43e-14 | 2.127e-12 | 3.7e-15 |
| `myoFatiHandPose0Fixed-v0` | 56 | 33 (33) | 23 | 1 / 1 | 7.865 / 7.865 | 0 | 7.216e-13 | 2.32e-14 | 1.562e-11 | 7.57e-15 |
| `myoFatiHandReorient100-v0` | 16 | 33 (33) | 26 | 1 / 1 | 7.098 / 7.098 | 0 | 7.216e-13 | 3.06e-14 | 1.562e-11 | 7.35e-15 |
| `myoFatiLegHillyTerrainWalk-v0` | 18 | 36 (36) | 14 | 0 / 0 | 0.202 / 0.202 | 0 | 4.441e-13 | 5.95e-15 | 2.88e-13 | 0.652 |
| `myoFatiTorsoExoPoseFixed-v0` | 3 | 32 (30) | 3 | 4 / 4 | 15.178 / 15.178 | 0 | 4.441e-13 | 6.41e-15 | 2.866e-12 | 0.000549 |
| `myoFatiTorsoPoseFixed-v0` | 3 | 30 (28) | 3 | 4 / 4 | 15.178 / 15.178 | 0 | 4.441e-13 | 6.41e-15 | 2.859e-12 | 0.000549 |
| `myoFullBodyDirectional-v0` | 4 | 134 (132) | 31 | 13 / 11 | 72.817 / 28.521 | 13 | 72.74 | 0.909 | 84.81 | 0.652 |
| `myoMimic-v0` | 1 | 134 (132) | 31 | 13 / 11 | 72.817 / 28.523 | 13 | 72.74 | 0.909 | 84.81 | 0.652 |
| `myoMimicBimanual-v0` | 2 | 70 (68) | 14 | 6 / 8 | 71.107 / 28.521 | 10 | 71.03 | 0.909 | 134.6 | 0.0947 |

#### Tendons that changed (top 40 of 66 distinct by max abs dL; +k = the same result in k more models)

| Model | Tendon | Side site | Largest step 3.17.0 (mm) | Largest step 4.1.0 (mm) | Jumps 3.17.0 / 4.1.0 | New / vanished | max abs dL (mm) at | dL/L_opt | max abs d moment arm (mm) |
|---|---|:-:|---:|---:|---:|---:|---|---:|---:|
| `myoChallengeChaseTagFBVs-v0` | `a1_DELT1_tendon` | yes | 106.538 | 0.186 | 6 / 0 | 0 / 6 | 106.5 at a1_elv_angle_r = -0.6173 (posture 2) | 1.08 | 27.09 |
| `myoChallengeChaseTagFBVs-v0` | `a0_DELT1_tendon_l` | yes | 105.848 | 0.154 | 6 / 0 | 0 / 6 | 105.8 at a0_elv_angle_l = -1.3674 (posture 2) | 1.08 | 37.44 |
| `myoChallengeBimanual-v0` | `BIClong_tendon` | yes | 83.047 | 15.030 | 17 / 6 | 6 / 17 | 98.28 at shoulder_rot = 0.8113 (posture 1) | 0.773 | 28.91 |
| `myoChallengeTableTennisP0-v0` | `DELT1_tendon` | yes | 95.508 | 0.203 | 2 / 1 | 0 / 1 | 95.51 at elv_angle_r = -1.1357 (posture 2) | 0.972 | 20.64 |
| `myoChallengeBimanual-v0` | `DELT1_tendon` | yes | 94.221 | 1.257 | 5 / 4 | 0 / 1 | 94.19 at shoulder_rot = -1.2118 (posture 1) | 0.958 | 31.79 |
| `myoFullBodyDirectional-v0` | `BIClong_tendon` | yes | 72.817 | 0.161 | 6 / 0 | 0 / 6 | 72.74 at elv_angle_r = -1.2732 (posture 1) | 0.572 | 47.52 |
| `myoChallengeChaseTagFBP2-v0 (+2)` | `BIClong_tendon` | yes | 72.817 | 0.161 | 6 / 0 | 0 / 6 | 72.74 at elv_angle_r = -1.2732 (posture 1) | 0.572 | 47.52 |
| `myoChallengeChaseTagFBVs-v0` | `a1_BIClong_tendon` | yes | 72.666 | 0.136 | 2 / 0 | 0 / 2 | 72.61 at a1_shoulder_elv_r = 2.4193 (posture 2) | 0.571 | 33.2 |
| `myoMimicBimanual-v0` | `BIClong_tendon_left` | yes | 71.107 | 12.774 | 4 / 1 | 1 / 4 | 71.03 at shoulder_elv_l = 2.6801 (posture 2) | 0.558 | 43.25 |
| `motorFingerPoseFixed-v0` | `extn` | yes | 62.878 | 0.046 | 66 / 0 | 0 / 66 | 62.83 at IFmcp = -0.3592 (posture 0) | nan | 1.492e-13 |
| `myoChallengeChaseTagFBP2-v0 (+3)` | `TMAJ_tendon` | yes | 34.495 | 0.197 | 4 / 0 | 0 / 4 | 49.28 at elv_angle_r = -0.5781 (posture 1) | 0.37 | 22.73 |
| `myoMimicBimanual-v0` | `TMAJ_tendon_left` | yes | 33.241 | 17.083 | 2 / 2 | 1 / 1 | 47.96 at shoulder_elv_l = 2.5702 (posture 2) | 0.36 | 74.15 |
| `myoChallengeChaseTagFBVs-v0` | `a0_TMAJ_tendon_l` | yes | 25.476 | 14.135 | 4 / 3 | 1 / 2 | 40.26 at a0_shoulder_rot_l = 2.0097 (posture 2) | 0.302 | 41.37 |
| `myoChallengeRelocateP1-v0` | `BIClong_tendon` | yes | 40.059 | 0.131 | 2 / 0 | 0 / 2 | 39.95 at elv_angle_r = -0.4878 (posture 2) | 0.314 | 47.38 |
| `myoFullBodyDirectional-v0` | `BIClong_tendon_left` | yes | 39.625 | 0.147 | 4 / 0 | 0 / 4 | 39.55 at shoulder_elv_l = 1.9323 (posture 2) | 0.311 | 47.53 |
| `myoChallengeChaseTagFBP2-v0 (+2)` | `BIClong_tendon_l` | yes | 39.625 | 0.147 | 4 / 0 | 0 / 4 | 39.55 at shoulder_elv_l = 1.9323 (posture 2) | 0.311 | 47.53 |
| `myoChallengeChaseTagFBVs-v0` | `a1_TMAJ_tendon` | yes | 23.542 | 15.475 | 4 / 4 | 4 / 4 | 38.3 at a1_elv_angle_r = -0.0833 (posture 2) | 0.288 | 38.3 |
| `myoChallengeTableTennisP0-v0` | `TMAJ_tendon` | yes | 20.373 | 13.273 | 5 / 6 | 6 / 5 | 35.12 at elv_angle_r = -1.3478 (posture 2) | 0.264 | 40.29 |
| `myoChallengeBimanual-v0` | `SUP_tendon` | yes | 6.489 | 26.550 | 3 / 3 | 3 / 3 | 34.5 at pro_sup = 1.3132 (posture 1) | 0.95 | 11.51 |
| `myoArmReachFixed-v0 (+6)` | `SUP_tendon` | yes | 0.025 | 28.523 | 0 / 3 | 3 / 0 | 33.01 at pro_sup_r = 1.5708 (posture 2) | 0.909 | 12.37 |
| `myoChallengeChaseTagFBP2-v0 (+3)` | `SUP_tendon_l` | yes | 0.025 | 28.523 | 0 / 3 | 3 / 0 | 33.01 at pro_sup_l = 1.5708 (posture 1) | 0.909 | 12.37 |
| `myoFullBodyDirectional-v0 (+1)` | `SUP_tendon` | yes | 0.025 | 28.521 | 0 / 3 | 3 / 0 | 33.01 at pro_sup_r = 1.5708 (posture 1) | 0.909 | 12.37 |
| `myoFullBodyDirectional-v0 (+1)` | `SUP_tendon_left` | yes | 0.025 | 28.521 | 0 / 3 | 3 / 0 | 33.01 at pro_sup_l = 1.5708 (posture 2) | 0.909 | 12.37 |
| `myoChallengeBimanual-v0` | `BICshort_tendon` | yes | 22.453 | 14.025 | 6 / 2 | 2 / 6 | 28.48 at pro_sup = 1.5708 (posture 0) | 0.16 | 13.49 |
| `myoChallengeBimanual-v0` | `TMAJ_tendon` | yes | 4.860 | 4.482 | 1 / 1 | 1 / 1 | 19.62 at shoulder_elv = 2.9378 (posture 2) | 0.147 | 32.11 |
| `myoChallengeChaseTagFBVs-v0` | `a1_TMAJ_tendon_l` | yes | 4.587 | 4.601 | 1 / 1 | 1 / 1 | 19.4 at a1_shoulder_elv_l = 3.1200 (posture 2) | 0.146 | 3.779 |
| `myoMimicBimanual-v0` | `DELT1_tendon_left` | yes | 15.641 | 10.754 | 4 / 4 | 4 / 4 | 15.54 at shoulder_rot_l = 0.2835 (posture 2) | 0.158 | 134.6 |
| `myoArmReachFixed-v0 (+2)` | `TMAJ_tendon` | yes | 0.134 | 0.134 | 0 / 0 | 0 / 0 | 14.81 at shoulder_elv_r = 1.3479 (posture 2) | 0.111 | 2.22e-13 |
| `myoFullBodyDirectional-v0` | `TMAJ_tendon_left` | yes | 0.135 | 0.135 | 0 / 0 | 0 / 0 | 14.81 at shoulder_rot_l = 1.5626 (posture 2) | 0.111 | 3.296e-13 |
| `myoChallengeChaseTagFBP2-v0 (+1)` | `TMAJ_tendon_l` | yes | 0.135 | 0.135 | 0 / 0 | 0 / 0 | 14.81 at shoulder_elv_l = 1.9795 (posture 0) | 0.111 | 2.776e-13 |
| `myoMimicBimanual-v0` | `LAT3_tendon_left` | yes | 14.809 | 7.800 | 4 / 4 | 4 / 4 | 14.56 at shoulder_elv_l = 1.3322 (posture 2) | 0.095 | 23.84 |
| `myoArmReachFixed-v0` | `LAT3_tendon` | yes | 13.531 | 7.800 | 1 / 1 | 1 / 1 | 13.52 at elv_angle_r = -0.1186 (posture 2) | 0.0882 | 23.84 |
| `myoChallengeChaseTagFBVs-v0` | `a0_LAT3_tendon` | yes | 13.448 | 5.637 | 4 / 3 | 3 / 4 | 13.52 at a0_elv_angle_r = -1.0218 (posture 2) | 0.0882 | 84.81 |
| `myoChallengeChaseTagFBVs-v0` | `a1_LAT3_tendon` | yes | 13.425 | 7.234 | 3 / 3 | 3 / 3 | 13.31 at a1_shoulder_elv_r = 0.7038 (posture 2) | 0.0868 | 38.65 |
| `myoChallengeTableTennisP0-v0` | `LAT3_tendon` | yes | 13.261 | 7.549 | 2 / 3 | 3 / 2 | 13.23 at elv_angle_r = -0.6959 (posture 1) | 0.0863 | 24.99 |
| `myoFullBodyDirectional-v0` | `LAT3_tendon_left` | yes | 13.248 | 7.560 | 1 / 1 | 1 / 1 | 13.21 at shoulder_rot_l = 1.4819 (posture 2) | 0.0862 | 20.49 |
| `myoChallengeChaseTagFBP2-v0 (+2)` | `LAT3_tendon_l` | yes | 13.248 | 7.560 | 1 / 1 | 1 / 1 | 13.21 at shoulder_rot_l = 1.4819 (posture 2) | 0.0862 | 20.49 |
| `myoChallengeTableTennisP0-v0` | `LAT2_tendon` | yes | 0.160 | 0.160 | 0 / 0 | 0 / 0 | 12.84 at elv_angle_r = 0.2780 (posture 2) | 0.0325 | 5.49e-13 |
| `myoChallengeChaseTagFBVs-v0` | `a1_LAT2_tendon` | yes | 0.219 | 0.219 | 0 / 0 | 0 / 0 | 12.84 at a1_shoulder_elv_r = 2.3754 (posture 2) | 0.0325 | 4.58e-13 |
| `myoFullBodyDirectional-v0` | `LAT2_tendon_left` | yes | 0.178 | 0.178 | 0 / 0 | 0 / 0 | 12.84 at shoulder_rot_l = 0.8442 (posture 2) | 0.0325 | 4.302e-13 |

#### Tendons that still jump on 4.1.0 (top 40 of 55 distinct by largest step on 4.1.0; +k = the same result in k more models)

| Model | Tendon | Side site | Largest step 3.17.0 (mm) | Largest step 4.1.0 (mm) | Jumps 3.17.0 / 4.1.0 | New / vanished | max abs dL (mm) at | dL/L_opt | max abs d moment arm (mm) |
|---|---|:-:|---:|---:|---:|---:|---|---:|---:|
| `myoArmReachFixed-v0 (+6)` | `SUP_tendon` | yes | 0.025 | 28.523 | 0 / 3 | 3 / 0 | 33.01 at pro_sup_r = 1.5708 (posture 2) | 0.909 | 12.37 |
| `myoChallengeChaseTagFBP2-v0 (+3)` | `SUP_tendon_l` | yes | 0.025 | 28.523 | 0 / 3 | 3 / 0 | 33.01 at pro_sup_l = 1.5708 (posture 1) | 0.909 | 12.37 |
| `myoFullBodyDirectional-v0 (+1)` | `SUP_tendon` | yes | 0.025 | 28.521 | 0 / 3 | 3 / 0 | 33.01 at pro_sup_r = 1.5708 (posture 1) | 0.909 | 12.37 |
| `myoFullBodyDirectional-v0 (+1)` | `SUP_tendon_left` | yes | 0.025 | 28.521 | 0 / 3 | 3 / 0 | 33.01 at pro_sup_l = 1.5708 (posture 2) | 0.909 | 12.37 |
| `myoChallengeBimanual-v0` | `SUP_tendon` | yes | 6.489 | 26.550 | 3 / 3 | 3 / 3 | 34.5 at pro_sup = 1.3132 (posture 1) | 0.95 | 11.51 |
| `myoMimicBimanual-v0` | `TMAJ_tendon_left` | yes | 33.241 | 17.083 | 2 / 2 | 1 / 1 | 47.96 at shoulder_elv_l = 2.5702 (posture 2) | 0.36 | 74.15 |
| `myoChallengeChaseTagFBVs-v0` | `a1_TMAJ_tendon` | yes | 23.542 | 15.475 | 4 / 4 | 4 / 4 | 38.3 at a1_elv_angle_r = -0.0833 (posture 2) | 0.288 | 38.3 |
| `myoFatiTorsoExoPoseFixed-v0 (+1)` | `ercspn_r_tendon` | no | 15.178 | 15.178 | 5 / 5 | 0 / 0 | 3.053e-13 at flex_extension = -0.8198 (posture 1) | 1.69e-15 | 2.866e-12 |
| `myoChallengeBimanual-v0` | `BIClong_tendon` | yes | 83.047 | 15.030 | 17 / 6 | 6 / 17 | 98.28 at shoulder_rot = 0.8113 (posture 1) | 0.773 | 28.91 |
| `myoChallengeChaseTagFBVs-v0` | `a0_TMAJ_tendon_l` | yes | 25.476 | 14.135 | 4 / 3 | 1 / 2 | 40.26 at a0_shoulder_rot_l = 2.0097 (posture 2) | 0.302 | 41.37 |
| `myoChallengeBimanual-v0` | `BICshort_tendon` | yes | 22.453 | 14.025 | 6 / 2 | 2 / 6 | 28.48 at pro_sup = 1.5708 (posture 0) | 0.16 | 13.49 |
| `myoChallengeTableTennisP0-v0` | `TMAJ_tendon` | yes | 20.373 | 13.273 | 5 / 6 | 6 / 5 | 35.12 at elv_angle_r = -1.3478 (posture 2) | 0.264 | 40.29 |
| `myoMimicBimanual-v0` | `BIClong_tendon_left` | yes | 71.107 | 12.774 | 4 / 1 | 1 / 4 | 71.03 at shoulder_elv_l = 2.6801 (posture 2) | 0.558 | 43.25 |
| `myoMimicBimanual-v0` | `DELT1_tendon_left` | yes | 15.641 | 10.754 | 4 / 4 | 4 / 4 | 15.54 at shoulder_rot_l = 0.2835 (posture 2) | 0.158 | 134.6 |
| `myoFatiTorsoExoPoseFixed-v0 (+1)` | `ercspn_l_tendon` | no | 10.165 | 10.165 | 4 / 4 | 0 / 0 | 2.776e-13 at flex_extension = -0.9377 (posture 1) | 1.67e-15 | 9.992e-13 |
| `myoFatiHandKeyTurnFixed-v0` | `RI2_tendon` | yes | 9.786 | 9.786 | 4 / 4 | 0 / 0 | 1.527e-13 at mcp2_flexion = 0.1759 (posture 2) | 4.18e-15 | 7.338e-13 |
| `myoChallengeBimanual-v0` | `RI2_tendon` | yes | 8.518 | 8.518 | 4 / 4 | 0 / 0 | 2.637e-13 at mcp2_abduction = -0.0262 (posture 1) | 7.22e-15 | 4.88e-12 |
| `myoFatiHandPose0Fixed-v0` | `RI2_tendon_r` | yes | 7.865 | 7.865 | 4 / 4 | 0 / 0 | 3.261e-13 at mcp2_flexion_r = 0.0314 (posture 1) | 8.93e-15 | 1.562e-11 |
| `myoChallengeBaodingP1-v1 (+1)` | `RI2_tendon` | yes | 7.865 | 7.865 | 4 / 4 | 0 / 0 | 1.527e-13 at mcp2_flexion = 0.2152 (posture 2) | 4.18e-15 | 1.703e-12 |
| `myoMimicBimanual-v0` | `LAT3_tendon_left` | yes | 14.809 | 7.800 | 4 / 4 | 4 / 4 | 14.56 at shoulder_elv_l = 1.3322 (posture 2) | 0.095 | 23.84 |
| `myoArmReachFixed-v0` | `LAT3_tendon` | yes | 13.531 | 7.800 | 1 / 1 | 1 / 1 | 13.52 at elv_angle_r = -0.1186 (posture 2) | 0.0882 | 23.84 |
| `myoFullBodyDirectional-v0` | `LAT3_tendon_left` | yes | 13.248 | 7.560 | 1 / 1 | 1 / 1 | 13.21 at shoulder_rot_l = 1.4819 (posture 2) | 0.0862 | 20.49 |
| `myoChallengeChaseTagFBP2-v0 (+2)` | `LAT3_tendon_l` | yes | 13.248 | 7.560 | 1 / 1 | 1 / 1 | 13.21 at shoulder_rot_l = 1.4819 (posture 2) | 0.0862 | 20.49 |
| `myoChallengeTableTennisP0-v0` | `LAT3_tendon` | yes | 13.261 | 7.549 | 2 / 3 | 3 / 2 | 13.23 at elv_angle_r = -0.6959 (posture 1) | 0.0863 | 24.99 |
| `myoChallengeChaseTagFBVs-v0` | `a1_LAT3_tendon` | yes | 13.425 | 7.234 | 3 / 3 | 3 / 3 | 13.31 at a1_shoulder_elv_r = 0.7038 (posture 2) | 0.0868 | 38.65 |
| `myoChallengeDieReorientDemo-v0 (+3)` | `RI2_tendon` | yes | 7.098 | 7.098 | 3 / 3 | 0 / 0 | 1.527e-13 at mcp2_abduction = 0.2021 (posture 1) | 4.18e-15 | 7.338e-13 |
| `myoFatiHandReorient100-v0` | `RI2_tendon_r` | yes | 7.098 | 7.098 | 4 / 4 | 0 / 0 | 3.261e-13 at mcp2_flexion_r = 0.0314 (posture 1) | 8.93e-15 | 1.562e-11 |
| `myoChallengeBimanual-v0` | `SUBSC_tendon` | yes | 12.514 | 6.574 | 5 / 5 | 4 / 4 | 12.44 at shoulder_rot = -1.0322 (posture 2) | 0.162 | 32 |
| `myoChallengeTableTennisP0-v0` | `rect_abd_l_tendon` | yes | 6.349 | 6.349 | 3 / 3 | 0 / 0 | 4.996e-13 at flex_extension = -0.6095 (posture 2) | 1.53e-15 | 2.47e-12 |
| `myoChallengeChaseTagFBP2-v0 (+7)` | `rect_abd_l_tendon` | yes | 6.239 | 6.239 | 2 / 2 | 0 / 0 | 2.22e-13 at flex_extension = -0.7041 (posture 0) | 6.82e-16 | 6.384e-13 |
| `myoChallengeChaseTagFBP2-v0 (+8)` | `rect_abd_r_tendon` | yes | 6.239 | 6.239 | 2 / 2 | 0 / 0 | 2.22e-13 at flex_extension = 0.3751 (posture 2) | 6.82e-16 | 8.327e-13 |
| `myoChallengeChaseTagFBVs-v0` | `a0_LAT3_tendon` | yes | 13.448 | 5.637 | 4 / 3 | 3 / 4 | 13.52 at a0_elv_angle_r = -1.0218 (posture 2) | 0.0882 | 84.81 |
| `myoChallengeChaseTagFBP2-v0 (+2)` | `LAT3_tendon` | yes | 10.247 | 5.637 | 3 / 3 | 3 / 3 | 10.21 at elv_angle_r = 0.0777 (posture 1) | 0.0666 | 84.81 |
| `myoFullBodyDirectional-v0` | `DELT1_tendon_left` | yes | 7.764 | 4.725 | 1 / 1 | 1 / 1 | 7.649 at shoulder_rot_l = 2.0244 (posture 2) | 0.0778 | 69.37 |
| `myoChallengeChaseTagFBP2-v0 (+2)` | `DELT1_tendon_l` | yes | 7.764 | 4.725 | 1 / 1 | 1 / 1 | 7.649 at shoulder_rot_l = 2.0244 (posture 2) | 0.0778 | 69.37 |
| `myoChallengeChaseTagFBVs-v0` | `a1_TMAJ_tendon_l` | yes | 4.587 | 4.601 | 1 / 1 | 1 / 1 | 19.4 at a1_shoulder_elv_l = 3.1200 (posture 2) | 0.146 | 3.779 |
| `myoChallengeBimanual-v0` | `TMAJ_tendon` | yes | 4.860 | 4.482 | 1 / 1 | 1 / 1 | 19.62 at shoulder_elv = 2.9378 (posture 2) | 0.147 | 32.11 |
| `myoChallengeChaseTagFBVs-v0` | `a0_LAT3_tendon_l` | yes | 8.241 | 4.281 | 2 / 2 | 2 / 2 | 8.221 at a0_shoulder_rot_l = 1.4673 (posture 2) | 0.0536 | 20.54 |
| `myoChallengeTableTennisP0-v0` | `m_glenohum_ligament` | yes | 2.937 | 3.033 | 1 / 1 | 1 / 1 | 3.012 at shoulder_rot_r = -1.3878 (posture 1) | nan | 10.64 |
| `myoChallengeChaseTagFBVs-v0` | `a1_SUPSP_tendon` | yes | 6.534 | 2.926 | 2 / 2 | 1 / 1 | 6.434 at a1_shoulder_elv_r = 1.1248 (posture 2) | 0.0718 | 46.91 |

### Compiled mjModel fields: MuJoCo 3.17.0 vs 4.1.0 (228 registered CPU envs)

| Field | Envs that differ | max abs diff | max rel diff | Env with the largest diff |
|---|---:|---:|---:|---|
| `nbuffer` | 228 | 2.64e+04 | 0.0146 | `myoChallengeChaseTagFBVs-v0` |
| `actuator_acc0` | 212 | 29.3 | 0.652 | `myoChallengeChaseTagP1-v0` |
| `actuator_length0` | 212 | 0.171 | 0.247 | `myoChallengeChaseTagFBVs-v0` |
| `mesh_pathadr` | 212 | 207 | 0.00575 | `myoChallengeChaseTagFBVs-v0` |
| `npaths` | 212 | 208 | 0.00573 | `myoChallengeChaseTagFBVs-v0` |
| `tendon_invweight0` | 212 | 67.3 | 0.876 | `myoChallengeChaseTagP1-v0` |
| `tendon_length0` | 212 | 0.171 | 0.247 | `myoChallengeChaseTagFBVs-v0` |
| `nJmom` | 194 | 8.26e+03 | 0.68 | `myoChallengeChaseTagFBVs-v0` |
| `nJten` | 194 | 8.7e+03 | 0.671 | `myoChallengeChaseTagFBVs-v0` |
| `ten_J_colind` | 194 | inf | inf | `myoArmReachFixed-v0` |
| `ten_J_rowadr` | 194 | 8.7e+03 | 0.713 | `myoChallengeChaseTagFBVs-v0` |
| `ten_J_rownnz` | 194 | 36 | 1 | `myoChallengeChaseTagFBP2-v0` |
| `body_invweight0` | 191 | 1.15e-10 | 4.79e-13 | `myoChallengeChaseTagFBVs-v0` |
| `dof_invweight0` | 191 | 1.98e-10 | 6.37e-13 | `myoChallengeChaseTagFBVs-v0` |
| `tendon_lengthspring` | 161 | 0.0148 | 0.0947 | `myoChallengeChaseTagFBP2-v0` |
| `dof_M0` | 160 | 5.33e-15 | 4.82e-15 | `myoChallengeTableTennisP0-v0` |
| `cam_mat0` | 155 | 4.44e-16 | 5.68e-05 | `myoChallengeTableTennisP0-v0` |
| `tex_pathadr` | 120 | 109 | 0.00571 | `myoChallengeTableTennisP0-v0` |
| `cam_pos0` | 109 | 2.22e-16 | 2.78e-05 | `myoArmReachFixed-v0` |
| `cam_poscom0` | 109 | 3.33e-16 | 4.15e-14 | `myoChallengeTableTennisP0-v0` |
| `dof_length` | 100 | 1.67e-16 | 8.55e-16 | `myoChallengeChaseTagFBVs-v0` |
| `body_pos` | 72 | 2.73e-17 | 1.4e-14 | `myoFatiHandPose0Fixed-v0` |
| `body_quat` | 72 | 2.6e-17 | 1.6e-14 | `myoFatiHandPose0Fixed-v0` |
| `stat.meaninertia` | 71 | 1.78e-15 | 7.7e-16 | `myoChallengeTableTennisP0-v0` |
| `narena` | 70 | 1.05e+06 | 0.0196 | `myoChallengeChaseTagP1-v0` |
| `mesh_polyvertadr` | 43 | 202 | 1 | `myoChallengeOslRunFixed-v0` |
| `mesh_polyvertnum` | 43 | 112 | 28 | `myoChallengeOslRunFixed-v0` |
| `mesh_polymap` | 22 | 2.1e+03 | 6.38e+14 | `myoChallengeOslRunFixed-v0` |
| `mesh_polynormal` | 22 | 2 | 1e+12 | `myoChallengeChaseTagFBVs-v0` |
| `mesh_polyvert` | 22 | 5.66e+04 | 2.93e+15 | `myoChallengeOslRunFixed-v0` |
| `stat.meansize` | 22 | 1.39e-17 | 1.87e-16 | `myoArmReachFixed-v0` |
| `mesh_polymap#sha1` | 21 | 195 | 8.69 | `myoChallengeBimanual-v0` |
| `mesh_polynormal#sha1` | 21 | 227 | 227 | `myoElbowPose1D6MExoFixed-v0` |
| `mesh_polyvert#sha1` | 21 | 233 | 1.85e+14 | `myoElbowPose1D6MExoFixed-v0` |
| `actuator_lengthrange` | 12 | 1.94e-16 | 7.84e-16 | `myoFatiFingerPoseFixed-v0` |
| `light_poscom0` | 12 | 2.22e-16 | 4.34e-16 | `myoArmReachFixed-v0` |
| `hfield_data` | 6 | 0.241 | 2.11e+11 | `myoChallengeChaseTagP2-v0` |
| `stat.center` | 4 | 2.22e-16 | 4.44e-15 | `myoFullBodyDirectional-v0` |
| `stat.extent` | 4 | 4.44e-16 | 2.03e-16 | `myoFullBodyDirectional-v0` |
| `eq_data` | 3 | 1.11e-16 | 4.81e-15 | `myoFatiTorsoExoPoseFixed-v0` |

Fields only in 3.17.0: `flex_solmix`, `flex_vertedge`, `flex_vertedgeadr`, `flex_vertedgenum`, `flex_vertmetric`, `flexvert_J_colind`, `flexvert_J_rowadr`, `flexvert_J_rownnz`, `geom_solmix`, `nJfv`

Fields only in 4.1.0: `cam_distortion`, `flex_celladr`, `flex_cellempty`, `flex_plasticadr`, `flex_plasticmode`, `flex_vertcell`, `flex_yield`, `geom_castshadow`, `jnt_plasticadr`, `jnt_springyield`, `key_plastic`, `nflexcell`, `nplastic`, `opt.fricmix`, `opt.solmix`, `tendon_plasticadr`, `tendon_springyield`, `tendon_type`

### Open-loop replay of the parity action streams: MuJoCo 3.17.0 vs 4.1.0

Same actions and reset states in both versions. Divergence: first step with any obs component differing by more than 1e-06.

| Env | Steps | max abs d obs | max abs d reward | max abs d qpos | First divergent step | Termination flags equal |
|---|---:|---:|---:|---:|---:|:-:|
| `myoChallengeBaodingP2-v1` | 200 | 5.96e-07 | 7.67e-08 | 6.05e-07 | None | yes |
| `myoChallengeRelocateP1-v0` | 200 | 0.0676 | 0.0267 | 0.0676 | 0 | no |
| `myoElbowPose1D6MFixed-v0` | 200 | 0 | 2.44e-15 | 2.44e-15 | None | yes |
| `myoElbowPose1D6MRandom-v0` | 200 | 0 | 2.44e-15 | 2.44e-15 | None | yes |
| `myoFingerPoseFixed-v0` | 100 | 0 | 2.97e-11 | 3.62e-10 | None | yes |
| `myoFingerPoseRandom-v0` | 100 | 0 | 6.75e-11 | 3.62e-10 | None | yes |
| `myoHandPoseRandom-v0` | 200 | 0 | 1.2e-14 | 9.04e-14 | None | yes |
| `myoHandReorient8-v0` | 200 | 0.00143 | 1.06e-06 | 5.8e-06 | 40 | yes |
| `myoLegRoughTerrainWalk-v0` | 200 | 0.000118 | 9.07e-05 | 3.52e-05 | 29 | yes |
| `myoLegWalk-v0` | 200 | 0 | 9.37e-14 | 4.5e-14 | None | yes |

### Closed-loop rollouts of the published default policies (mean action): MuJoCo 3.17.0 vs 4.1.0

Episode seeds 0..n-1, same checkpoint in both versions. Return and success are means over episodes; max abs d obs is taken over the common steps of each episode pair.

| Env | Episodes | Return 3.17.0 | Return 4.1.0 | max abs d return | Success 3.17.0 | Success 4.1.0 | Episode length 3.17.0 / 4.1.0 | Episodes bit-identical | Median first divergent step | max abs d obs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `myoArmReachRandom-v0` | 10 | 745.884 | 743.785 | 24 | 80% | 80% | 150 / 150 | 0/10 | 0 | 0.471 |
| `myoElbowPose1D6MRandom-v0` | 10 | 771.245 | 771.245 | 2.27e-13 | 100% | 100% | 100 / 100 | 3/10 | 100 | 8.88e-16 |
| `myoFingerPoseRandom-v0` | 10 | 721.165 | 721.163 | 0.0216 | 90% | 90% | 100 / 100 | 1/10 | 91 | 0.027 |
| `myoHandPose1Fixed-v0` | 10 | 513.276 | 513.276 | 0 | 100% | 100% | 100 / 100 | 0/10 | 100 | 5.68e-14 |
| `myoHandReachRandom-v0` | 10 | 689.726 | 689.726 | 7.23e-09 | 80% | 80% | 100 / 100 | 5/10 | 100 | 3.67e-06 |
| `myoLegWalk-v0` | 10 | 2032.212 | 2032.212 | 1.66e-06 | 0% | 0% | 161 / 161 | 0/10 | 153 | 2.03e-06 |
| `myoTorsoPoseFixed-v0` | 10 | 1493.843 | 1493.843 | 2.05e-12 | 100% | 100% | 200 / 200 | 10/10 | 200 | 0 |

### `myoChallengeChaseTagFBVs-v0` baseline ONNX chaser vs an idle player

Protocol of `test_baseline_policy_tags_an_idle_player` (600 steps), over the first CHASE seeds instead of one.

| Version | Episodes | Tagged | Mean steps | Mean return | Seeds tagged |
|---|---:|---:|---:|---:|---|
| 3.17.0 | 20 | 20 | 306 | 176.23 | 1, 6, 9, 11, 14, 21, 23, 24, 27, 30, 34, 35, 36, 37, 38, 42, 47, 48, 49, 51 |
| 4.1.0 | 20 | 0 | 495 | 195.67 |  |

### CPU test suite (`pytest -o addopts= myosuite/tests -m not slow and not mjlab`): MuJoCo 3.17.0 vs 4.1.0

| Version | passed | failure | error | skipped |
|---|---:|---:|---:|---:|
| 3.17.0 | 3018 | 4 | 0 | 114 |
| 4.1.0 | 3015 | 7 | 0 | 114 |

Tests whose outcome differs (3):

- `myosuite.tests.test_chase_tag_registry.TestChaseTagFullbodyBody::test_baseline_policy_tags_an_idle_player`: passed -> failure
- `myosuite.tests.test_chase_tag_registry.TestFullBodyChaseTagRegistry::test_arena_fits_every_contact_and_limit_active`: passed -> failure
- `myosuite.tests.test_terra::test_matches_upstream_terra_rollout`: passed -> failure

### Wrapped tendon sweep: MuJoCo 4.0.1 vs 4.1.0

Each independent hinge and slide joint swept over its range in 1001 points, at qpos0 and 2 seeded random postures (seed 0). Jump: one grid step whose length change departs from the integrated analytic moment arm by more than 0.05 mm. Jump counts are summed over joints and postures. dL/L_opt divides the length difference by the muscle's optimal fiber length (lengthrange span / normalized range span).

| Model (first env id) | Env ids | Wrapping tendons (with side site) | Joints | Tendons with jumps 4.0.1 / 4.1.0 | Largest step 4.0.1 / 4.1.0 (mm) | Tendons changed (> 0.01 mm or jump added/removed) | max abs dL (mm) | max abs dL/L_opt | max abs d moment arm (mm) | max rel. change of compiled actuator/tendon constants |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `motorFingerPoseFixed-v0` | 16 | 5 (1) | 4 | 0 / 0 | 0.046 / 0.046 | 0 | 0 | nan | 4.51e-14 | 0 |
| `myoArmReachFixed-v0` | 6 | 52 (51) | 7 | 3 / 3 | 28.523 / 28.523 | 0 | 0 | 0 | 2.619e-13 | 4.12e-15 |
| `myoChallengeBaodingP1-v1` | 6 | 33 (33) | 23 | 1 / 1 | 7.865 / 7.865 | 0 | 0 | 0 | 2.168e-13 | 3.7e-15 |
| `myoChallengeBimanual-v0` | 3 | 60 (59) | 52 | 8 / 8 | 26.550 / 26.550 | 0 | 0 | 0 | 2.793e-13 | 6.69e-15 |
| `myoChallengeChaseTagFBP2-v0` | 3 | 134 (132) | 31 | 11 / 11 | 28.523 / 28.523 | 0 | 0 | 0 | 2.342e-13 | 0.000128 |
| `myoChallengeChaseTagFBVs-v0` | 1 | 268 (264) | 62 | 24 / 24 | 28.523 / 28.523 | 0 | 0 | 0 | 2.602e-13 | 0.000131 |
| `myoChallengeChaseTagP1-v0` | 9 | 36 (36) | 14 | 0 / 0 | 0.202 / 0.202 | 0 | 0 | 0 | 2.498e-13 | 1.62e-15 |
| `myoChallengeDieReorientDemo-v0` | 9 | 33 (33) | 29 | 1 / 1 | 7.098 / 7.098 | 0 | 0 | 0 | 2.168e-13 | 3.7e-15 |
| `myoChallengeOslRunFixed-v0` | 6 | 22 (22) | 16 | 0 / 0 | 0.224 / 0.224 | 0 | 0 | 0 | 1.704e-13 | 1.97e-15 |
| `myoChallengeRelocateP1-v0` | 9 | 60 (59) | 33 | 2 / 2 | 28.523 / 28.523 | 0 | 0 | 0 | 2.29e-13 | 3.49e-15 |
| `myoChallengeSoccerP1-v0` | 6 | 64 (64) | 17 | 2 / 2 | 6.239 / 6.239 | 0 | 0 | 0 | 2.22e-13 | 0.000485 |
| `myoChallengeTableTennisP0-v0` | 9 | 88 (87) | 32 | 10 / 10 | 28.523 / 28.523 | 0 | 0 | 0 | 7.598e-13 | 0.000194 |
| `myoElbowPose1D6MExoFixed-v0` | 6 | 5 (5) | 1 | 0 / 0 | 0.112 / 0.112 | 0 | 0 | 0 | 0 | 0 |
| `myoElbowPose1D6MFixed-v0` | 6 | 5 (5) | 1 | 0 / 0 | 0.112 / 0.112 | 0 | 0 | 0 | 0 | 0 |
| `myoElbowPoseTaskFixed-v0` | 6 | 5 (5) | 1 | 0 / 0 | 0.112 / 0.112 | 0 | 0 | 0 | 0 | 0 |
| `myoFatiHandKeyTurnFixed-v0` | 8 | 33 (33) | 24 | 1 / 1 | 9.786 / 9.786 | 0 | 0 | 0 | 2.168e-13 | 3.7e-15 |
| `myoFatiHandObjHoldFixed-v0` | 8 | 33 (33) | 23 | 1 / 1 | 7.865 / 7.865 | 0 | 0 | 0 | 2.168e-13 | 3.7e-15 |
| `myoFatiHandPenTwirlFixed-v0` | 8 | 33 (33) | 26 | 1 / 1 | 7.098 / 7.098 | 0 | 0 | 0 | 2.489e-13 | 3.7e-15 |
| `myoFatiHandPose0Fixed-v0` | 56 | 33 (33) | 23 | 1 / 1 | 7.865 / 7.865 | 0 | 0 | 0 | 2.411e-13 | 1.91e-15 |
| `myoFatiHandReorient100-v0` | 16 | 33 (33) | 26 | 1 / 1 | 7.098 / 7.098 | 0 | 0 | 0 | 2.411e-13 | 1.91e-15 |
| `myoFatiLegHillyTerrainWalk-v0` | 18 | 36 (36) | 14 | 0 / 0 | 0.202 / 0.202 | 0 | 0 | 0 | 2.498e-13 | 1.62e-15 |
| `myoFatiTorsoExoPoseFixed-v0` | 3 | 32 (30) | 3 | 4 / 4 | 15.178 / 15.178 | 0 | 0 | 0 | 6.158e-14 | 0.000549 |
| `myoFatiTorsoPoseFixed-v0` | 3 | 30 (28) | 3 | 4 / 4 | 15.178 / 15.178 | 0 | 0 | 0 | 6.245e-14 | 0.000473 |
| `myoFullBodyDirectional-v0` | 4 | 134 (132) | 31 | 11 / 11 | 28.521 / 28.521 | 0 | 0 | 0 | 2.585e-13 | 0.000926 |
| `myoMimic-v0` | 1 | 134 (132) | 31 | 11 / 11 | 28.523 / 28.523 | 0 | 0 | 0 | 2.533e-13 | 0.000411 |
| `myoMimicBimanual-v0` | 2 | 70 (68) | 14 | 8 / 8 | 28.521 / 28.521 | 0 | 0 | 0 | 1.579e-13 | 2.65e-14 |

#### Tendons that still jump on 4.1.0 (top 40 of 54 distinct by largest step on 4.1.0; +k = the same result in k more models)

| Model | Tendon | Side site | Largest step 4.0.1 (mm) | Largest step 4.1.0 (mm) | Jumps 4.0.1 / 4.1.0 | New / vanished | max abs dL (mm) at | dL/L_opt | max abs d moment arm (mm) |
|---|---|:-:|---:|---:|---:|---:|---|---:|---:|
| `myoArmReachFixed-v0 (+6)` | `SUP_tendon` | yes | 28.523 | 28.523 | 3 / 3 | 0 / 0 | 0 at  | 0 | 0 |
| `myoChallengeChaseTagFBP2-v0 (+3)` | `SUP_tendon_l` | yes | 28.523 | 28.523 | 3 / 3 | 0 / 0 | 0 at  | 0 | 0 |
| `myoFullBodyDirectional-v0 (+1)` | `SUP_tendon` | yes | 28.521 | 28.521 | 3 / 3 | 0 / 0 | 0 at  | 0 | 0 |
| `myoFullBodyDirectional-v0 (+1)` | `SUP_tendon_left` | yes | 28.521 | 28.521 | 3 / 3 | 0 / 0 | 0 at  | 0 | 0 |
| `myoChallengeBimanual-v0` | `SUP_tendon` | yes | 26.550 | 26.550 | 3 / 3 | 0 / 0 | 0 at  | 0 | 0 |
| `myoMimicBimanual-v0` | `TMAJ_tendon_left` | yes | 17.083 | 17.083 | 2 / 2 | 0 / 0 | 0 at  | 0 | 2.776e-14 |
| `myoChallengeChaseTagFBVs-v0` | `a1_TMAJ_tendon` | yes | 15.475 | 15.475 | 4 / 4 | 0 / 0 | 0 at  | 0 | 3.469e-14 |
| `myoFatiTorsoExoPoseFixed-v0 (+1)` | `ercspn_r_tendon` | no | 15.178 | 15.178 | 5 / 5 | 0 / 0 | 0 at  | 0 | 0 |
| `myoChallengeBimanual-v0` | `BIClong_tendon` | yes | 15.030 | 15.030 | 6 / 6 | 0 / 0 | 0 at  | 0 | 1.021e-13 |
| `myoChallengeChaseTagFBVs-v0` | `a0_TMAJ_tendon_l` | yes | 14.135 | 14.135 | 3 / 3 | 0 / 0 | 0 at  | 0 | 3.469e-14 |
| `myoChallengeBimanual-v0` | `BICshort_tendon` | yes | 14.025 | 14.025 | 2 / 2 | 0 / 0 | 0 at  | 0 | 1.388e-13 |
| `myoChallengeTableTennisP0-v0` | `TMAJ_tendon` | yes | 13.273 | 13.273 | 6 / 6 | 0 / 0 | 0 at  | 0 | 4.163e-14 |
| `myoMimicBimanual-v0` | `BIClong_tendon_left` | yes | 12.774 | 12.774 | 1 / 1 | 0 / 0 | 0 at  | 0 | 1.067e-13 |
| `myoMimicBimanual-v0` | `DELT1_tendon_left` | yes | 10.754 | 10.754 | 4 / 4 | 0 / 0 | 0 at  | 0 | 2.776e-14 |
| `myoFatiTorsoExoPoseFixed-v0 (+1)` | `ercspn_l_tendon` | no | 10.165 | 10.165 | 4 / 4 | 0 / 0 | 0 at  | 0 | 0 |
| `myoFatiHandKeyTurnFixed-v0` | `RI2_tendon` | yes | 9.786 | 9.786 | 4 / 4 | 0 / 0 | 0 at  | 0 | 0 |
| `myoChallengeBimanual-v0` | `RI2_tendon` | yes | 8.518 | 8.518 | 4 / 4 | 0 / 0 | 0 at  | 0 | 0 |
| `myoFatiHandPose0Fixed-v0` | `RI2_tendon_r` | yes | 7.865 | 7.865 | 4 / 4 | 0 / 0 | 0 at  | 0 | 0 |
| `myoChallengeBaodingP1-v1 (+1)` | `RI2_tendon` | yes | 7.865 | 7.865 | 4 / 4 | 0 / 0 | 0 at  | 0 | 0 |
| `myoMimicBimanual-v0` | `LAT3_tendon_left` | yes | 7.800 | 7.800 | 4 / 4 | 0 / 0 | 0 at  | 0 | 2.776e-14 |
| `myoArmReachFixed-v0` | `LAT3_tendon` | yes | 7.800 | 7.800 | 1 / 1 | 0 / 0 | 0 at  | 0 | 4.163e-14 |
| `myoFullBodyDirectional-v0` | `LAT3_tendon_left` | yes | 7.560 | 7.560 | 1 / 1 | 0 / 0 | 0 at  | 0 | 4.163e-14 |
| `myoChallengeChaseTagFBP2-v0 (+2)` | `LAT3_tendon_l` | yes | 7.560 | 7.560 | 1 / 1 | 0 / 0 | 0 at  | 0 | 4.163e-14 |
| `myoChallengeTableTennisP0-v0` | `LAT3_tendon` | yes | 7.549 | 7.549 | 3 / 3 | 0 / 0 | 0 at  | 0 | 5.551e-14 |
| `myoChallengeChaseTagFBVs-v0` | `a1_LAT3_tendon` | yes | 7.234 | 7.234 | 3 / 3 | 0 / 0 | 0 at  | 0 | 4.163e-14 |
| `myoChallengeDieReorientDemo-v0 (+3)` | `RI2_tendon` | yes | 7.098 | 7.098 | 3 / 3 | 0 / 0 | 0 at  | 0 | 0 |
| `myoFatiHandReorient100-v0` | `RI2_tendon_r` | yes | 7.098 | 7.098 | 4 / 4 | 0 / 0 | 0 at  | 0 | 0 |
| `myoChallengeBimanual-v0` | `SUBSC_tendon` | yes | 6.574 | 6.574 | 5 / 5 | 0 / 0 | 0 at  | 0 | 1.735e-14 |
| `myoChallengeTableTennisP0-v0` | `rect_abd_l_tendon` | yes | 6.349 | 6.349 | 3 / 3 | 0 / 0 | 0 at  | 0 | 0 |
| `myoChallengeChaseTagFBP2-v0 (+7)` | `rect_abd_l_tendon` | yes | 6.239 | 6.239 | 2 / 2 | 0 / 0 | 0 at  | 0 | 0 |
| `myoChallengeChaseTagFBP2-v0 (+8)` | `rect_abd_r_tendon` | yes | 6.239 | 6.239 | 2 / 2 | 0 / 0 | 0 at  | 0 | 0 |
| `myoChallengeChaseTagFBP2-v0 (+3)` | `LAT3_tendon` | yes | 5.637 | 5.637 | 3 / 3 | 0 / 0 | 0 at  | 0 | 4.163e-14 |
| `myoFullBodyDirectional-v0` | `DELT1_tendon_left` | yes | 4.725 | 4.725 | 1 / 1 | 0 / 0 | 0 at  | 0 | 5.551e-14 |
| `myoChallengeChaseTagFBP2-v0 (+2)` | `DELT1_tendon_l` | yes | 4.725 | 4.725 | 1 / 1 | 0 / 0 | 0 at  | 0 | 4.51e-14 |
| `myoChallengeChaseTagFBVs-v0` | `a1_TMAJ_tendon_l` | yes | 4.601 | 4.601 | 1 / 1 | 0 / 0 | 0 at  | 0 | 3.469e-14 |
| `myoChallengeBimanual-v0` | `TMAJ_tendon` | yes | 4.482 | 4.482 | 1 / 1 | 0 / 0 | 0 at  | 0 | 2.082e-14 |
| `myoChallengeChaseTagFBVs-v0` | `a0_LAT3_tendon_l` | yes | 4.281 | 4.281 | 2 / 2 | 0 / 0 | 0 at  | 0 | 4.163e-14 |
| `myoChallengeTableTennisP0-v0` | `m_glenohum_ligament` | yes | 3.033 | 3.033 | 1 / 1 | 0 / 0 | 0 at  | nan | 4.424e-14 |
| `myoChallengeChaseTagFBVs-v0` | `a1_SUPSP_tendon` | yes | 2.926 | 2.926 | 2 / 2 | 0 / 0 | 0 at  | 0 | 4.337e-14 |
| `myoChallengeChaseTagFBVs-v0` | `a1_LAT1_tendon` | yes | 2.870 | 2.870 | 3 / 3 | 0 / 0 | 0 at  | 0 | 5.204e-14 |

### Compiled mjModel fields: MuJoCo 4.0.1 vs 4.1.0 (228 registered CPU envs)

| Field | Envs that differ | max abs diff | max rel diff | Env with the largest diff |
|---|---:|---:|---:|---|
| `nbuffer` | 228 | 4.09e+04 | 0.00286 | `myoChallengeChaseTagFBVs-v0` |
| `actuator_acc0` | 194 | 1.99e-13 | 0.000926 | `myoFatiHandPose0Fixed-v0` |
| `nJmom` | 194 | 8.26e+03 | 0.68 | `myoChallengeChaseTagFBVs-v0` |
| `nJten` | 194 | 8.7e+03 | 0.671 | `myoChallengeChaseTagFBVs-v0` |
| `ten_J_colind` | 194 | inf | inf | `myoArmReachFixed-v0` |
| `ten_J_rowadr` | 194 | 8.7e+03 | 0.713 | `myoChallengeChaseTagFBVs-v0` |
| `ten_J_rownnz` | 194 | 36 | 1 | `myoChallengeChaseTagFBP2-v0` |
| `tendon_invweight0` | 194 | 4.44e-15 | 2.86e-14 | `myoFatiHandPose0Fixed-v0` |
| `narena` | 70 | 1.05e+06 | 0.0196 | `myoChallengeChaseTagP1-v0` |
| `actuator_lengthrange` | 12 | 5.55e-17 | 2.04e-16 | `myoFatiFingerPoseFixed-v0` |
| `hfield_data` | 6 | 0.24 | 2.11e+11 | `myoChallengeChaseTagP2-v0` |

Fields only in 4.0.1: `flex_solmix`, `geom_solmix`

Fields only in 4.1.0: `cam_distortion`, `flex_celladr`, `flex_cellempty`, `nflexcell`, `opt.fricmix`, `opt.solmix`

### Open-loop replay of the parity action streams: MuJoCo 4.0.1 vs 4.1.0

Same actions and reset states in both versions. Divergence: first step with any obs component differing by more than 1e-06.

| Env | Steps | max abs d obs | max abs d reward | max abs d qpos | First divergent step | Termination flags equal |
|---|---:|---:|---:|---:|---:|:-:|
| `myoChallengeBaodingP2-v1` | 200 | 6.56e-07 | 6.24e-08 | 6.73e-07 | None | yes |
| `myoChallengeRelocateP1-v0` | 200 | 0 | 6.82e-13 | 1.73e-14 | None | yes |
| `myoElbowPose1D6MFixed-v0` | 200 | 0 | 0 | 0 | None | yes |
| `myoElbowPose1D6MRandom-v0` | 200 | 0 | 0 | 0 | None | yes |
| `myoFingerPoseFixed-v0` | 100 | 0 | 1.16e-11 | 1.42e-10 | None | yes |
| `myoFingerPoseRandom-v0` | 100 | 0 | 2.64e-11 | 1.42e-10 | None | yes |
| `myoHandPoseRandom-v0` | 200 | 0 | 4.44e-15 | 9.77e-15 | None | yes |
| `myoHandReorient8-v0` | 200 | 0.000389 | 1.46e-06 | 2.85e-06 | 43 | yes |
| `myoLegRoughTerrainWalk-v0` | 200 | 0 | 3.07e-13 | 4.43e-14 | None | yes |
| `myoLegWalk-v0` | 200 | 0 | 1.77e-13 | 4.08e-14 | None | yes |

### Closed-loop rollouts of the published default policies (mean action): MuJoCo 4.0.1 vs 4.1.0

Episode seeds 0..n-1, same checkpoint in both versions. Return and success are means over episodes; max abs d obs is taken over the common steps of each episode pair.

| Env | Episodes | Return 4.0.1 | Return 4.1.0 | max abs d return | Success 4.0.1 | Success 4.1.0 | Episode length 4.0.1 / 4.1.0 | Episodes bit-identical | Median first divergent step | max abs d obs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `myoArmReachRandom-v0` | 10 | 743.785 | 743.785 | 1.41e-05 | 80% | 80% | 150 / 150 | 0/10 | 25 | 0.000391 |
| `myoElbowPose1D6MRandom-v0` | 10 | 771.245 | 771.245 | 0 | 100% | 100% | 100 / 100 | 10/10 | 100 | 0 |
| `myoFingerPoseRandom-v0` | 10 | 721.164 | 721.163 | 0.0138 | 90% | 90% | 100 / 100 | 1/10 | 98 | 0.0142 |
| `myoHandPose1Fixed-v0` | 10 | 513.276 | 513.276 | 1.14e-13 | 100% | 100% | 100 / 100 | 10/10 | 100 | 0 |
| `myoHandReachRandom-v0` | 10 | 689.726 | 689.726 | 2.39e-12 | 80% | 80% | 100 / 100 | 5/10 | 100 | 5.82e-11 |
| `myoLegWalk-v0` | 10 | 2032.212 | 2032.212 | 2.67e-10 | 0% | 0% | 161 / 161 | 10/10 | 161 | 0 |
| `myoTorsoPoseFixed-v0` | 10 | 1493.843 | 1493.843 | 9.09e-13 | 100% | 100% | 200 / 200 | 10/10 | 200 | 0 |

### `myoChallengeChaseTagFBVs-v0` baseline ONNX chaser vs an idle player

Protocol of `test_baseline_policy_tags_an_idle_player` (600 steps), over the first CHASE seeds instead of one.

| Version | Episodes | Tagged | Mean steps | Mean return | Seeds tagged |
|---|---:|---:|---:|---:|---|
| 4.0.1 | 20 | 0 | 495 | 195.67 |  |
| 4.1.0 | 20 | 0 | 495 | 195.67 |  |

### CPU test suite (`pytest -o addopts= myosuite/tests -m not slow and not mjlab`): MuJoCo 4.0.1 vs 4.1.0

| Version | passed | failure | error | skipped |
|---|---:|---:|---:|---:|
| 4.0.1 | 3016 | 6 | 0 | 114 |
| 4.1.0 | 3015 | 7 | 0 | 114 |

Tests whose outcome differs (1):

- `myosuite.tests.test_chase_tag_registry.TestFullBodyChaseTagRegistry::test_arena_fits_every_contact_and_limit_active`: passed -> failure
