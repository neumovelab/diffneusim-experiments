# Muscle-body sim2sim: results

Every number below is in a record file under `results/`, written by the scripts named. `check/agreement.py` recomputes the
summary numbers from those files.

## Setup

- **Policy:** R14, the paper's KIT generalist imitation policy.
  - Training config `training_configs/imitation_kit/imitation_kit_r14_s2.toml`, checkpoint epoch 1,320, EMA (CHECKPOINTS.md).
  - sha256 `143fa9f81d11e4e63fb29947457b99c59b587be4e154949437e9bd5382ee2565` (INPUTS.toml `r14.checkpoint`).
- **Body:** M356C-SRC, the full body R14 trained on.
  - 66 rigid bodies, 40 position coordinates (37 velocity), 356 Millard muscles with elastic tendons.
  - Built for MuJoCo from the run's own law, body file and muscle case (INPUTS.toml `[body]`), not from the paper's text.
- **MuJoCo:** mujoco-neumove 3.16.0+neumove1.0 (neumovelab release wheel, macOS arm64, cp311), CPU, float64.
  - The muscles are its `<millard2012>` compliant-tendon actuators, with `tausmooth="0.1" actearly="true"`.
  - The physics settings are the run's: Newton 6 iterations, tolerance 1e-12, Euler, five 2 ms steps per 10 ms control step.
- **DiffNeuSim:** the numbers it is compared with are its own, for the same checkpoints, not re-run here:
  - its held-out score of the checkpoint (`r14.score`);
  - its scorers' rollout records (`[single.*].record`, `[rollouts]`).
- **Unchanged:** the policy (weights, 708-dimensional observation, deterministic mean action) and the scoring.
- **What MJCF cannot state, and what carries it:**

  | DiffNeuSim | MuJoCo here |
  |---|---|
  | 37 exact couplings | soft equalities, residual about 2e-8 rad |
  | the reduced model's invweight0 | overwritten after loading |
  | hip range law | generalized force |
  | 18 knee-driven via points | massless carriers |

**Static check of the MuJoCo model against DiffNeuSim's float64 muscle law** on the run's 1,820 stored states
(`check/check_statics.py`, `results/statics.txt`):
- Tendon lengths agree to 1.6e-15 m.
- Compliant-muscle forces agree to 6.1e-8 of maximum isometric force.

## 1. Held-out evaluation (108 clips)

The run's held-out protocol: each of the 108 held-out KIT clips once from frame 0, deterministic action, the env's
terminations (deviation limits 1 m / 1 m / 1 rad), normalised return = sum r / ((T - 1) 1.21). Record:
`results/heldout_r14.json` (`run/held_out.py --clips all`).

| | DiffNeuSim | MuJoCo (mujoco-neumove 3.16) |
|---|---|---|
| Mean normalised return | 0.85955 | 0.85958 |
| Failed clips | 2 of 108 | 2 of 108, the same two (`KIT_3_walk_with_left_support06`, and its `_FrqONi5` variant) |
| Per-clip difference (MuJoCo minus DiffNeuSim) | | mean +0.00003, s.d. 0.00008, range -0.00016 to +0.00045; within 0.001 on all 108 clips |

The DiffNeuSim per-clip values come from its score file, which rounds to 4 digits.

## 2. The same rollout, state by state

DiffNeuSim's own rollouts of the same checkpoint, compared with MuJoCo's at every 10 ms step (`check/compare_rollouts.py`).

| Clip (length) | Root position apart, mean / max | Joint angles apart (25 hinges), mean / max | Activation apart, max | Fibre length apart, max relative | Record |
|---|---|---|---|---|---|
| KIT_348_walking_run02 (4.28 s) | 0.9 / 2.3 mm | 0.006 / 0.14 deg | 0.006 | not recorded by DiffNeuSim | `results/compare_KIT_348_walking_run02.json` |
| KIT_291_walking03 (7.4 s) | 1.4 / 2.6 mm | 0.006 / 0.07 deg | 0.012 | 0.09% | `results/compare_KIT_291_walking03.json` |
| KIT_8_WalkInClockwiseCircle03 (7.62 s) | 1.0 / 1.5 mm | 0.007 / 0.37 deg | 0.037 | 0.56% | `results/compare_KIT_8_WalkInClockwiseCircle03.json` |
| KIT_10_RightTurn05 (6.21 s) | 0.5 / 1.2 mm | 0.004 / 0.07 deg | 0.009 | 0.09% | `results/compare_KIT_10_RightTurn05.json` |

MuJoCo's return on the last three is 0.8896, 0.8678 and 0.8711, against DiffNeuSim's 0.8898, 0.8678 and 0.8710.

### Specialist policies (not R14): the clips in the paper video

These two are the paper's specialists, each fine-tuned from R14 on one clip. Each is scored as DiffNeuSim's quick scorer
scores it (section 3).

- **DiffNeuSim side:** DiffNeuSim's own records of the same rollouts (INPUTS.toml `[rollouts]`). Their q and activation are
  bit-identical to the scorer records in `[single.*].record`, and they add fibre length.
- **Script:** `check/compare_rollouts.py --policy`.

| Policy (clip, length) | Checkpoint sha256 | Return, code rule: MuJoCo / DiffNeuSim | Root position apart, mean / max | Joint angles apart (25 hinges), mean / max | Activation apart, max | Fibre length apart, max relative | Record |
|---|---|---|---|---|---|---|---|
| kick360_ep7620, 360 jumping kick (Transitions_mocap_mazen_c3d_airkick_jumpingtwist360, 7.01 s) | `7f9eaa4d...deafb0a3` | 0.8416 / 0.8409, both complete | 3.3 / 6.7 mm (max at 3.33 s) | 0.048 / 2.9 deg (max at 3.29 s) | 0.50 | 2.7% | `results/compare_kick360.json` |
| handstand_ep3528, handstand (KIT_200_Handstand01, 6.22 s) | `0751f916...b06e7d` | 0.8389 / 0.8289, both complete | 19.3 / 54.2 mm (max at 4.21 s) | 0.26 / 10.4 deg (max at 3.90 s) | 0.65 | 41% (one muscle; 99.9th percentile 5.6%) | `results/compare_handstand.json` |

- **Kick:** the largest gap is in the airborne twist at about 3.3 s. It settles back to 3.7 mm after landing.
- **Handstand, inverted part:** DiffNeuSim's pelvis is upside down from 2.11 to 3.83 s. There the bodies are 7.2 mm apart on
  average and 27 mm at most.
- **Handstand, descent:** the gap opens as the body comes down from the hands, from 3.5 to 4.5 s, to 54 mm at 4.21 s. It
  ends at 49 mm.
- **The 41% fibre-length gap:** it is one short abdominal muscle (IO4_l, fibre 7.2 mm in MuJoCo against 5.1 mm) at 3.81 s,
  where the descent begins.
- **The paper's video sentence:** for these clips, a bound of "2.6 mm and 0.4 deg" does not hold. That bound holds for the
  KIT clips above. For the kick the numbers are 6.7 mm and 2.9 deg; for the handstand, 54 mm and 10.4 deg.

## 3. Single-clip imitation policies (30 replays, 25 distinct checkpoints)

Each policy learned one clip on the same body and observation:
- **Specialists:** the paper's 5 specialists (dance into a jump, pick-up, KIT handstand, 360 jumping kick, R7 jump in place),
  fine-tuned from R14.
- **Fig. 2a:** the paper's 6 policies, one clip learned from scratch.
- **Benchmark:** the imitation-time benchmark's 19 runs, from scratch. Each uses its reported checkpoint (13 runs) or, for a
  clip that never passed, its last scored one (6 runs).
- **Shared checkpoints:** five Fig. 2a policies are benchmark checkpoints, so 25 checkpoints are distinct.

Each is replayed once, as DiffNeuSim's quick scorer scores it: one deterministic rollout from frame 0, the whole clip, no
height or upright end except for the jump. DiffNeuSim's own record of the same rollout is scored by the same accounting.
Record: `results/single_clip.json` (`run/single_clip.py`).

| Termination rule (site / root / angle) | Pass/fail agrees | Same fail step |
|---|---|---|
| code rule, 1 m / 1 m / 1 rad (the held-out rule) | 28 of 30 (24 of 25 distinct) | 28 of 30 |
| own rule, 1 m / 0.15 m / 1 rad | 30 of 30 | 25 of 30 |
| table rule, 0.5 m / 0.5 m / none | 30 of 30 | 23 of 30 |

- **Where pass/fail disagrees:** one policy, the from-scratch crouch-walk with a 180-degree turn (counted twice: Fig. 2a and
  benchmark run 15). It drifts from its reference by itself.
  - DiffNeuSim's root reaches 0.987 m from the reference, MuJoCo's 1.004 m, against the 1 m limit.
  - The two rollouts stay within 0.23 deg (mean) of each other.
  - Under the own rule both fail, at steps 137 and 138.
- **Clips that never passed:** in the 5 that fail under the code rule, MuJoCo fails at the same step as DiffNeuSim.
- **Returns where both complete:**
  - specialists within 0.010;
  - benchmark within 0.0011, except the dance with a 180-degree turn (+0.0065).
- **Joint angles** against DiffNeuSim's records: 0.005 to 0.26 deg on average per clip, up to 1.0 deg for policies that
  leave their reference.

## Sentences the numbers support

- "Replayed unchanged in MuJoCo 3.16 (mujoco-neumove, compliant-tendon muscles), R14 reached a mean normalised return of
  0.8596 on the 108 held-out clips, against 0.8595 in DiffNeuSim, with the same 2 clips failed."
- "Clip by clip the returns differed by at most 0.0005."
- "On four held-out KIT walking and turning clips, the two simulators' bodies stayed within 2.6 mm (root) and 0.4 deg (any
  joint) of each other over 4 to 8 s."
- "In the 360 jumping kick shown in the video, the bodies stayed within 6.7 mm (root) and 2.9 deg (any joint). In the
  handstand they stayed within 27 mm while inverted, then drifted apart by up to 5.4 cm as the body came down from its
  hands; both simulators completed both clips, with returns within 0.001 (kick) and 0.010 (handstand)."
- "Of the 25 single-clip policies, 24 completed or failed alike in both simulators. The exception sits at the 1 m deviation
  limit in both (0.987 m in DiffNeuSim, 1.004 m in MuJoCo)."
