# Muscle-body sim2sim: DiffNeuSim's R14 policy in MuJoCo

DiffNeuSim's KIT generalist (R14, ep1320 EMA) and 30 single-clip imitation policies are replayed unchanged in MuJoCo, on
the same 356-muscle body. The MuJoCo side is mujoco-neumove 3.16.0+neumove1.0: MuJoCo 3.16.0 with compliant-tendon
`<millard2012>` muscles. Each rollout is scored as DiffNeuSim's own scorer scores it, and compared with DiffNeuSim's score and
records of the same policy. `RESULT.md` has the numbers.

The body is not rebuilt from the paper's text: `export/` reads the files the run loaded (INPUTS.toml `[body]`).

## Layout

| | |
|---|---|
| `INPUTS.toml` | every input by role and sha256: the R14 checkpoint and its score, the body files, the 108 held-out clips, the 30 single-clip policies with their clips and DiffNeuSim's records. No input is in git, and none is not distributed with this release; the comparison's results are in `results/` |
| `inputs.py` | resolves and verifies inputs (`python inputs.py check`; `python inputs.py link DIR...` fills the inputs root by sha256) |
| `export/` | DiffNeuSim body to MuJoCo. `extract_body.py` and `extract_muscles.py` read the law, the body file and the muscle case through `diffneusim.model` (the only engine import, `export/engine.py`) into `build/`; `build_mjcf.py` writes `build/r14_mjcf.xml` and `build/r14_meta.json` |
| `run/` | `held_out.py` (the 108 held-out clips), `single_clip.py` (the 30 policies), `write_records.py` (rollouts to DiffNeuSim records); `r14model.py` steps the MJCF as the engine stepped the body; `r14_policy.py` is the actor, the 708 observations, reset, reward and terminations, each citing the diffneusim code it follows (file:line); `check_citations.py` asserts that the installed diffneusim still has every cited line (`citations.json`) |
| `check/` | `check_statics.py` (tendon lengths and muscle forces against the case), `compare_rollouts.py` (MuJoCo vs DiffNeuSim state by state), `agreement.py` (the RESULT.md numbers from `results/`) |
| `results/` | the run records RESULT.md quotes |

## Run

```bash
pip install -e ".[sim2sim]"                      # mujoco-neumove 3.16.0+neumove1.0, numpy, torch (see below)
export DIFFNEUSIM_INPUTS=/path/to/inputs         # default: sim2sim/muscle/inputs/
python sim2sim/muscle/inputs.py check            # 192 files by sha256
python sim2sim/muscle/export/extract_body.py
python sim2sim/muscle/export/extract_muscles.py
python sim2sim/muscle/export/build_mjcf.py
python sim2sim/muscle/check/check_statics.py
python sim2sim/muscle/run/held_out.py --clips all --out sim2sim/muscle/results/heldout_r14.json
python sim2sim/muscle/run/single_clip.py --out sim2sim/muscle/results/single_clip.json
python sim2sim/muscle/check/agreement.py
```

Timings (Apple M-series, both scripts run side by side):
- `held_out.py --clips all`: about 22 minutes.
- `single_clip.py`: about 5 minutes.

For video, `--states DIR` on either run script saves each MuJoCo rollout's states (q, qd, fibre length, activation per 10 ms).
`run/write_records.py` then writes those states, and DiffNeuSim's rollouts of the same policy, as DiffNeuSim records. Both are
drawn by DiffNeuSim's renderer, nothing by MuJoCo's. `check/compare_rollouts.py` measures how far apart the two rollouts are.

## The `sim2sim` extra

The repository's `pyproject.toml` defines it:

```toml
sim2sim = [
    "mujoco @ https://github.com/neumovelab/mujoco-neumove/releases/download/v3.16.0%2Bneumove1.0/mujoco-3.16.0%2Bneumove1.0-cp311-cp311-linux_x86_64.whl ; python_version == '3.11' and platform_system == 'Linux' and platform_machine == 'x86_64'",
    "mujoco @ https://github.com/neumovelab/mujoco-neumove/releases/download/v3.16.0%2Bneumove1.0/mujoco-3.16.0%2Bneumove1.0-cp311-cp311-macosx_11_0_arm64.whl ; python_version == '3.11' and platform_system == 'Darwin' and platform_machine == 'arm64'",
    "mujoco @ https://github.com/neumovelab/mujoco-neumove/releases/download/v3.16.0%2Bneumove1.0/mujoco-3.16.0%2Bneumove1.0-cp311-cp311-win_amd64.whl ; python_version == '3.11' and platform_system == 'Windows'",
    "mujoco @ https://github.com/neumovelab/mujoco-neumove/releases/download/v3.16.0%2Bneumove1.0/mujoco-3.16.0%2Bneumove1.0-cp312-cp312-linux_x86_64.whl ; python_version == '3.12' and platform_system == 'Linux' and platform_machine == 'x86_64'",
    "mujoco @ https://github.com/neumovelab/mujoco-neumove/releases/download/v3.16.0%2Bneumove1.0/mujoco-3.16.0%2Bneumove1.0-cp312-cp312-macosx_11_0_arm64.whl ; python_version == '3.12' and platform_system == 'Darwin' and platform_machine == 'arm64'",
    "mujoco @ https://github.com/neumovelab/mujoco-neumove/releases/download/v3.16.0%2Bneumove1.0/mujoco-3.16.0%2Bneumove1.0-cp312-cp312-win_amd64.whl ; python_version == '3.12' and platform_system == 'Windows'",
    "numpy>=1.26",
    "torch>=2.2",
]
```

The wheels exist for cp311 and cp312 only. The G1 sim2sim runs on stock PyPI MuJoCo 3.16.0 through mjlab. If both parts
share this extra, the G1 runs on the neumove wheel, which has the same engine code outside the muscles but has not been
tried on the G1.

## What MJCF cannot state, and what carries it

| DiffNeuSim | Here |
|---|---|
| 37 exact linear couplings (lumbar, abdomen, shoulder girdle) | soft joint equalities (solref 0.004 1, solimp 0.9999); residual about 2e-8 rad |
| body and dof invweight0 of the reduced model | overwritten after loading (`run/r14model.R14`) |
| hip ball range law (exponential spring and gated damper on Z-X'-Y'' angles) | `qfrc_applied` before each 2 ms step |
| 18 quadriceps via points moving as quartics in the knee angle | carrier bodies (0.1 g) on two slide joints, coupled to the knee and re-projected onto the quartic after every step |
| activation with a smooth time-constant switch, fibre solved with the next activation | `<millard2012 tausmooth="0.1" actearly="true" minactivation="0">` |

The physics settings are read from the run's code, not the paper:
- Newton solver, 6 iterations, tolerance 1e-12.
- Euler integrator with explicit damping.
- Five 2 ms steps per 10 ms control step.

Load the model through `run/r14model.R14`, never bare: the MJCF alone has the uncoupled tree's invweight0, no hip range law
and no carrier projection.

## Sources of each side

- **DiffNeuSim side:** taken from its existing rollout records and scores (INPUTS.toml), not rerun here.
- **Record writer:** `run/write_records.py` writes `.dnrec` records through `diffneusim.viz.write_record` on M356C-SRC.
- **Export:** the MJCF and its sidecar are byte-identical to those built from the training tree's `fuse_fixed_bodies`.
