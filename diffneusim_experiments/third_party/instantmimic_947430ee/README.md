# InstantMimic 947430ee: four modules vendored unchanged

Source: https://github.com/Scripter36/InstantMimic at commit `947430eeb70df65eab0595585f357b198f510cc5`. The licence is Apache-2.0
(`LICENSE` and `NOTICE` in this folder, copied from that commit). Copyright 2026 Ikjun Choi, Geonho Leem. `THIRD_PARTY_NOTICES.md`,
also copied unchanged from that commit, holds the third-party notices its NOTICE points to: `quaternion.py`'s `copysign` and
`get_euler_xyz` derive from NVIDIA's IsaacGymEnvs (BSD 3-Clause), and the BeyondMimic tracking task follows BeyondMimic (MIT).

| file (path as in their repo, under `src/`) | sha256 |
| --- | --- |
| `instantmimic/motion/quaternion.py` | `ac16b1aad2e1f7ddadb7102387338eab48eeb78b9a724659aaa510003dd20896` |
| `instantmimic/envs/unitree_g1/tasks/beyondmimic_tracking/reference.py` | `8fdbc097b0fc7991b7c68a8b8a3fbcc9a66c4d02cbd2e3999d37c6a8dd33d34f` |
| `instantmimic/envs/unitree_g1/tasks/beyondmimic_tracking/metrics.py` | `25a473a85b96c9eeecc896ec26a2c7e7f0ffc30c3c393a178bbab857e9dac8a8` |
| `instantmimic/envs/unitree_g1/tasks/beyondmimic_tracking/benchmark_protocol.py` | `c5dcab1b61422b6b1fc61442dc6fb22f667586d6924cda7cb9b56d90f95f2673` |

All four files are byte-identical to that commit.

`metrics.py` (the benchmark accumulator: MPKPE, r_mpkpe, end-effector errors, joint velocity error, success) and
`benchmark_protocol.py` (1,024 episodes, 10 s, sampling "start", the quality thresholds; standard library only) are what their
`evaluate.py` imports. `diffneusim_experiments/rl/g1_bm_eval.py` runs that evaluate loop on our engine with them, unchanged.

**Why they are here.** `reference.py` is InstantMimic's readable, pure-torch form of the public mjlab BeyondMimic side-kick task. Its
own header calls it the differential oracle of its Warp kernels. The G1 benchmark's environment (`diffneusim_experiments/rl/g1_bm_env.py`)
calls these task functions on our engine's states, so the task side of the benchmark is their code: observations, action targets,
reward, terminations, the adaptive sampler and the reset perturbation.

**How it is imported.** The folder is put on `sys.path`, and `instantmimic` resolves as a namespace package; no `__init__.py` is
added. No other InstantMimic code is vendored.

**Data is NOT here.** The side-kick motion is PBHC's `example/motion_data/Side_kick.pkl` (https://github.com/TeleHuman/PBHC at
`ffac5cded61fe78b39b051f09ac2ed0f6a1ccea0`), CC BY-NC 4.0. It and every file converted from it stay out of the repository;
`sim2sim/g1/get_clip.sh` fetches it and makes the clip (`side_kick_motion.npz`, sha256
`5e269b6d2d2a3b45ed2f30aa36aaddabcff34f63be90144939df04290a8aaeaa` on the machine the paper's clip was made on).
