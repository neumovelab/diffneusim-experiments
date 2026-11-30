# Walking: speed, cadence, stride length (elastic and rigid tendons)

Status: **reproduced** (CPU, Linux; `check.py`).

`read_walk.py` reads a walking policy's eight evaluation records (10 s each, sampled actions, epoch 2,000; `INPUTS.toml [walk]`) the
way the paper's two readers did:

- the cell's own read (`result.json`): per record the forward COM speed over the second half, the gait events, the strike-count
  cadence and every whole stride of the second half; the cadence from the mean whole-stride time over all records; the medians over
  the records of the speed and of each record's median stride length;
- the tendon-gait export (Fig. 4 and the predictive table): right heel strike to right heel strike from 2 s on, pooled: the mean
  speed, stride time, stride length, cadence (120 / stride time) and toe-off.

The gait events are the force-plate rule (20 N, cleaned runs, a stance above 0.25 body weight; `../common/fb_contact.py`) on each foot's
vertical ground reaction from the body's own contact law at every recorded state (`../common/d16_grf.py`: one substep of the engine's
CPU build from the recorded state). The COM comes from the package's forward kinematics.

The CPU engine is a Linux library built from the package for each body's build, with the Millard flag and without
`-ftrivial-auto-var-init` (as the paper's reads were built); `read_walk.py` builds it once per body into the package's build cache
(`diffneusim.engine.cpu_lib`), so any C++ compiler serves:

```bash
python eval/walk/check.py
```

`check.py` compares every event, count and rounded value exactly and every unrounded float to 1e-12 relative (the COM's arithmetic
differs in the last bit between torch builds; 1.4e-15 measured).

| walk | read | speed (m/s) | cadence (steps/min) | stride (m) |
|---|---|---|---|---|
| x016_1 (elastic) | export | 1.217 | 116.91 | 1.2491 |
| x016_1 (elastic) | cell | 1.2150 | 116.39 | 1.2571 |
| r8 (rigid) | export | 1.2294 | 102.62 | 1.4376 |
| a01_elastic (sprint) | export | 6.3029 | 261.83 | 2.8887 |
| a01_elastic (sprint) | cell | 6.3464 | 258.56 | 2.9208 |
| r17_s1_mean (sprint, Bolt's reward, elastic, seed 1) | cell: median over the 8 completed starts | 7.2236 | 277.24 | 3.1105 |
| r17rigid_s1_mean (rigid, seed 1) | cell: 8 completed | 5.6077 | 251.11 | 2.6882 |
| r17_s2_mean (elastic, seed 2) | cell: 6 completed | 7.2304 | 274.24 | 3.1816 |
| r17rigid_s2_mean (sprint, Bolt's reward, rigid, seed 2) | cell: median over the 5 completed starts | 5.786 | 263.10 | 2.6546 |
| gcot_v3p00_mean (running, effort-gated reward, 3.0 m/s command) | cell | 2.9194 | 248.81 | 1.4017 |
| gcot_v4p00_mean (running, effort-gated reward, 4.0 m/s command) | cell | 3.9710 | 220.28 | 2.1637 |
| gcot_v5p00_mean (running, effort-gated reward, 5.0 m/s command) | cell | 4.8635 | 239.30 | 2.4325 |

For the sprints the quoted speed is the median second-half speed over the starts that ran the whole 10 s (`v_median_completed`).
The predictive table's running rows print the A01 export (6.30 / 262 / 2.89; rigid 4.90 / 264 / 2.23). Both reads of these records
are the same with the stance hold at 0.10 s or at 0.03 s.

The knee angles of the predictive table (6.5 degrees at 40 % of the stride) come from the cell's kinematic curves, not ported here.

## Training clocks

- `expected/training_clocks.csv`: the training loop's clock (`train_wall_s` of each run's summary) of the walking and running policies
  the paper cites: the kept walk (`walk_x016p1_s4`) rerun on one RTX 4090, 1,047.3 s (17.5 min; the policy the paper shows is the
  original cluster run, 3,467.1 s), and the effort-gated runs at 3.0, 4.0 and 5.0 m/s (29.6, 50.8 and 64.3 min).
- `expected/window32_walk_clock.json`: the walk with the backpropagation window shortened from 64 to 32 control steps and the worlds
  doubled to 1,024 (Discussion, about 10 min): 579.5 s from the training command's launch to the evaluation's verdict on one RTX 4090
  (training 548.1 s, evaluation 30.4 s), 8 of 8 evaluation starts walking at 1.21-1.23 m/s. It ran on a development tree before this
  release, so it has no config here.
