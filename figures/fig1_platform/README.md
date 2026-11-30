# Fig. 1: DiffNeuSim overview

Source: the authors' manuscript build, which runs the author's edited copies of these scripts over the paper's figure sources. Panels a and b come from a later build of the manuscript, which runs later versions of the scripts over the same figure sources with the newer render data named below: the body standing, seen from the front 40 degrees toward its right, with the top circle on a large left-hip muscle and the bottom one on the left heel's contact sphere (`src/data/renders/engine/standing_tiles/README.md`).

| Panel | Script (in `src/`) | Paper file (in `paper/`) |
|---|---|---|
| a, b | `make_fig_overview_unrolled.py` | `fig_overview_unrolled.pdf` |
| c | `make_fig_perf_laws.py` | `fig_perf_laws.pdf` |

## Check

From `figures/`, in the environment(s) the figure was made with:

```bash
uv run --no-project --python 3.13 --with matplotlib==3.10.0,numpy,pillow,scipy,pymupdf python -I check.py fig1_platform
```

`check.py` verifies every input by sha256, runs the scripts in `src/` (they write next to this README) and compares each output with `paper/`: identical bytes, or for a PDF every pixel of the page at 200 dpi. The scripts typeset with LaTeX (usetex; libertine and newtxmath). Checked on 2026-11-25 (panel c) and 2026-11-28 (panels a, b): every output equal to the paper's.

## Inputs (in `src/`)

| File | sha256 |
|---|---|
| `data/contact_law/heel_static.csv` | `a5a0d3b388070b516dea92664b255ec5e3f9c37d783c6319d3b692055d081a3b` |
| `data/muscle_curves/SHA256SUMS` | `5a6838dfa522d9bb0215d1a012032e821259cd78d4b739bcb6418858b0ba9396` |
| `data/muscle_curves/vaslat_r/curves.csv` | `6c7638276442c36480361ac93721db6d22136607158453d9a4d5b14e16c08e6a` |
| `data/perf/mujoco_warp_world_sweep.csv` | `e4d2e9870dbcd9bf71db52ea8b49952dd6abf6a0ecf09e4394c6299d9e7c449d` |
| `data/perf_laws/step_time_both_laws.csv` | `f9d3518f71a729a28ae3b7dd3a5d11c51fc4a29ea62f1d399d7396d3e1d535ba` |
| `data/renders/engine/SHA256SUMS` | `56fc1b7e76794944c4b3ac391c9795e7e73596b956afa979a4e94f6744aeb1d9` |
| `data/renders/engine/standing_tiles/m356csrc_stand_pickup_ep0488_t00.40s_front40.png` | `e042e658d27e2832009f4b673b55926f590490a546d5f4a8a14789ee8715fb33` |
| `data/renders/gallery_1121/SHA256SUMS` | `cfc691f542c818268cfa2b66a5bae50765005bbae3a9795cd70a4a5438d8173d` |

## What each script says about its data

The scripts' own docstrings, as they were when the figure was made:

### `make_fig_overview_unrolled.py`

```text
Fig. 1 (overview), redesigned (the author's choice of mockup C for b, the fibre drawing removed from a).

(a) the rendered body at full height with two callouts: from the pelvis to a card
    with the mechanical model of a Hill-type muscle with an elastic tendon (drawn as in make_fig_overview_loop.py) and,
    under it, the active and passive force-length and the force-velocity curves of the right vastus lateralis under
    both laws (the engine's own evaluations, data/muscle_curves/vaslat_r/curves.csv); from the foot to a card with the
    static heel force against heel travel on the paper's floor and on MuJoCo's default contact
    (data/contact_law/heel_static.csv), which shows the first touch and the static stiffness in one curve. That file is
    MuJoCo's closed-form static normal force of a soft pyramidal contact (v = 0; impedance from solimp, stiffness
    1 / (dmax^2 tc^2 dr^2), the body's translational inverse weight), summed over the foot's contact pairs at their
    onsets in five heel-strike postures (mean, min and max over the postures), with the paper floor's fitted pairs
    (walking capsule solref time constant 0.031693 s with solimp [0.01, 0.95, 0.004, 0.5, 2]; stop capsule 0.030156 s
    with [0.01, 0.990037, 0.014113, 0.998349, 1]; other pairs 0.0437 s) against solref [0.02, 1] and solimp
    [0.9, 0.95, 0.001, 0.5, 2] on every pair; travel from the posture's first heel contact; 1 BW = 827.2 N. The paper
    floor reaches 1 BW at 10.1 mm of travel and MuJoCo's default at 2.5 mm. The human point is Wearing et al. 2014
    (heel pad compressed 10.3 +- 1.9 mm at a peak heel force of 52 +- 4 % body weight, barefoot walking, fluoroscopy);
(b) the simulation unrolled in time: rendered states of the jump joined by the step function f (muscles, skeleton,
    contact), the policy feeding each step's excitation, forward arrows along the chain and, in the gradient colour, the
    derivative of the objective carried back through every step and up to the policy; the tape that the forward pass
    writes at every physics step and the backward pass reads in reverse runs above the backward arrows;
(c) the uses shown in the paper, each a strobe of three frames.
It is a diagram; the curves are data.

Inputs: data/renders/engine (the body), data/renders/strips_1121 and gallery_1121 (states and uses),
data/muscle_curves_millard, data/contact_law/heel_static.csv.
Run: uv run --no-project --with matplotlib,numpy,pillow,scipy python -I make_fig_overview_unrolled.py [--png PATH]
Output: paper/figures/fig_overview_unrolled.pdf
```

### `make_fig_perf_laws.py`

```text
Fig. perf (panel a of Fig. speed): environment steps per second against the number of parallel worlds on one RTX 4090,
for DiffNeuSim's forward step and its forward step with gradients with each muscle law (Millard et al. and Geyer and
Herr, the same source muscles, body, floor and states), against MuJoCo Warp's forward step of MuscleMimic's MyoFullBody.

Data:
  data/perf_laws/step_time_both_laws.csv   our time per environment step (10 ms, five 2 ms physics steps), medians of
                                           three processes, timed 2026-11-21 on one RTX 4090 at an SM clock of 2,820 MHz
  data/perf/mujoco_warp_world_sweep.csv    MuJoCo Warp's forward step, timed on a second RTX 4090 machine
The two machines differ slightly: the same control case (the earlier body) took 0.967 times as long forward and 0.968
times with gradients on ours, so our times are divided by these factors to put them on MuJoCo Warp's machine.
MuJoCo Warp has no timing at 8,192 worlds (CUDA graph creation fails with the 24 GB card full).

Main-text Fig. 1c: the law of every result only, named DiffNeuSim; --both writes the earlier
two-law version (Millard et al. and Geyer and Herr) for the supplement. Fonts 8 / 6 / 4 pt only.

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_perf_laws.py [--both] [--png PATH]
Output: paper/figures/fig_perf_laws.pdf (or fig_perf_laws_bothlaws.pdf with --both), and the ratios to MuJoCo Warp at
4,096 worlds, printed.
```
