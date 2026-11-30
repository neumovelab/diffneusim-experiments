# Unitree G1 sim2sim: DiffNeuSim's side-kick policies in MuJoCo

DiffNeuSim's R-G1 policies (SAPO seeds 42 and 43, and the PPO comparison) track the BeyondMimic side kick on the Unitree G1. Here they
run unchanged in stock MuJoCo 3.16.0 on mjlab's own G1 tracking scene, the scene the shipped G1 contact law was exported from, and are
scored by the same rule as in DiffNeuSim. The transfer check of the paper (Table S4, Supplementary Note 6).

## Layout

| | |
|---|---|
| `mujoco_scene.py` | the MuJoCo side: mjlab 8bb2bc9e's compiled G1 tracking scene (5 ms, implicitfast, Newton), foot friction 0.6, its PD servos asserted equal to the shipped G1 body's gains, pose and effort limits |
| `openloop_drift.py` | one policy's actions recorded on DiffNeuSim's float64 CPU law and replayed open loop in MuJoCo, against each simulator's divergence from itself under a tiny target shift; also the contact check (both simulators' contact rows at one state) |
| `transfer_table.py` | the table: every policy through the robust rule (32 worlds, N(0, 1e-6) starts, 296 steps, the mean action; pass = at least 29 of 32 and MPKPE at most 80.5 mm) on DiffNeuSim's float64 CPU law and on MuJoCo, and the open-loop drift of the crossing policies |
| `get_clip.sh` | makes the side-kick reference clip (see Inputs) |
| `results/` | `transfer_table.md` / `.jsonl`: the table from the commands below; `onestep_20ms.json`: one 20 ms control step from the same state and input in MuJoCo 3.16.0, DiffNeuSim's CPU float64 law and its GPU float32 engine, on 220 side-kick states with and without contact (max joint-position difference 1.3e-15 rad for the float64 law, 5.8e-7 rad for the float32 engine) |

## Inputs

- **The clip.** The side kick is CC BY-NC 4.0 data (PBHC's `Side_kick.pkl`), so it is not shipped. `get_clip.sh WORK OUT` makes it the
  way the paper's runs did: InstantMimic's `prepare_beyondmimic.py` at InstantMimic 947430ee, mjlab 15ebce88 and PBHC ffac5cde, the
  input checked by sha256 and the output compared with the paper's clip (`5e269b6d2d2a3b45ed2f30aa36aaddabcff34f63be90144939df04290a8aaeaa`).
  The conversion runs mujoco_warp kernels on the CPU, so the clip's bytes can depend on the CPU: on another x86-64 machine (an
  i9-13900K, WSL2) the output had sha256 `b971bfb0...` with the same layout (297 frames, 29 joints, 30 bodies). The script copies the
  clip either way and warns on a mismatch; a G1 run from a differing clip is not bitwise with the paper's.
- **The policies.** The run directories `sapo_s42`, `sapo_s43`, `ppo_s42` (each `meta.json`, `easy.jsonl` and its `policy_*.pt`) are
  not distributed with this release; `results/` holds the table they gave. The crossing EMA policy of seed 42 has sha256 `fe098706d2b847ce2955119b5e27cfb18951b6154ceb7351d2fe2d90a7a651f2`.
- **The 11-11 records** (`--records`, the table's earlier columns): the DiffNeuSim training runs' own sim2sim rows (MuJoCo 3.10.0),
  recorded with the run directories.

## Commands

MuJoCo 3.16.0 comes with mjlab 8bb2bc9e. Pin `mjviser<0.0.17`: later mjviser releases pull `mujoco-core 4.x`, which installs over
MuJoCo 3.16.0's files and breaks `import mujoco`.

```bash
uv run --no-project --python 3.12 --with "torch==2.15.0" \
  --with "mjlab @ git+https://github.com/mujocolab/mjlab@8bb2bc9e187797689ec82c78c35019afd2fd0376" --with "mjviser<0.0.17" \
  --with "diffneusim==1.1.0" \
  python sim2sim/g1/transfer_table.py --npz side_kick_motion.npz --records s2s_sapo.jsonl s2s_ppo.jsonl --out OUT \
  sapo_s42 sapo_s43 ppo_s42
```

`results/` was made this way on an x86-64 Linux CPU (WSL2) with torch 2.15.0+cpu, and the dependencies resolved as of 2026-11-16
(`--exclude-newer 2026-11-16T14:30:00Z --exclude-newer-package warp-lang=false`). It equals, byte for byte, the paper code's own run in
that environment.

## Results

On each machine DiffNeuSim's float64 law and MuJoCo 3.16.0 agree: every policy has the same success count and the same MPKPE to the
printed 0.01 mm on both (the last column, MuJoCo minus DiffNeuSim, is 0.0000), and the open-loop gap stays at roundoff (1e-16 to 1e-13 m
at steps 50 and 100) with no termination. The crossing EMA policies give 32 / 32 at 79.18 mm (seed 42) and 78.87 mm (seed 43): these are the
two rows the paper prints (Table S4), and they match it. The repository's full table (`results/transfer_table.md`) also lists the final
EMA and the raw actors; three of those rows differ from the same table made on an Apple arm64 machine by up to 0.13 mm (seed 42's final
EMA: 79.45 here, 79.32 there; seed 43's final EMA 66.96 / 66.95; seed 43's crossing raw 78.65 / 78.71), on both simulators together:
the rollouts are chaotic, and the two machines round differently. The ppo_s42 run feeds no row of the paper's Table S4. Pass and fail are the same everywhere.
