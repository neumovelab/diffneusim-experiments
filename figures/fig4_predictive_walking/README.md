# Fig. 4: Predicted walking gait

Source: the authors' manuscript build, which runs the author's edited copies of these scripts over the paper's figure sources; its RMSE bars (all five models by Ton and Song's own method) are read from rmse_five_models.csv, which the build takes from the paper's working repository.

| Panel | Script (in `src/`) | Paper file (in `paper/`) |
|---|---|---|
| a, b | `make_fig_predwalk_ton.py` | `fig_predwalk_ton.pdf` |

## Check

From `figures/`, in the environment(s) the figure was made with:

```bash
uv run --no-project --python 3.13 --with matplotlib==3.10.0,numpy,pillow,scipy,pymupdf python -I check.py fig4_predictive_walking
```

`check.py` verifies every input by sha256, runs the scripts in `src/` (they write next to this README) and compares each output with `paper/`: identical bytes, or for a PDF every pixel of the page at 200 dpi. The scripts typeset with LaTeX (usetex; libertine and newtxmath). Checked on 2026-11-25: every output equal to the paper's, with the external data below in place; without it, check.py skips the panels that need it and names the source.

## Inputs (in `src/`)

| File | sha256 |
|---|---|
| `data/speeds/speeds_meta.csv` | `77684243bf53866fa7119374f20a25216c9c9e3a974a0f0451845267cfa18a29` |
| `data/speeds/walk_v0p67.csv` | `137e6276c2e4d9f4a27a5ce5640ab670a586c5a400bde2bcc47368d3b8a94962` |
| `data/speeds/walk_v0p76.csv` | `a1ba057fa189a290bad26f2bc871763f5be4c2cd29abdd06b8c40f6d0820bdc7` |
| `data/speeds/walk_v0p86.csv` | `76c6cb594b05df2c03c6804ee1154b12badb6a321febd29eabb91afc02df01e2` |
| `data/speeds/walk_v0p97.csv` | `daacd5ac3579c90323d65a3200765b6d0c4e4ef261aa1b3481317b5f022369a5` |
| `data/speeds/walk_v1p06.csv` | `524f8d6d85886df738c228d2063c68e43caabc11634feee292ff709dfef7c851` |
| `data/speeds/walk_v1p14.csv` | `6a0bcefcdd7eab549e317013ec908f26443fa1eb233efbb2acbee59c6b4e00e4` |
| `data/speeds/walk_v1p25.csv` | `38c9bbd774a62eb8999008f292cb10234273d767df87a261ee2fc08ccfada7a2` |
| `data/speeds/walk_v1p34.csv` | `389cb6850e43a409ecda95e9acc6c0204a0809aa82e143ba382688905f81d933` |
| `data/speeds/walk_v1p44.csv` | `b00e7babc950d69768b8ad3fd238d4a89a8ec08ba67842689aada365e8661b06` |
| `data/speeds/walk_v1p54.csv` | `068ac711eaaaa5f4022dc732c1378319ce1964bb1b74a7159d5bc01c73aed4c2` |
| `data/speeds/walk_v1p65.csv` | `0d72e3f9ff2712ca1a4257c32aaad918300bf45593c0ad7eba7975097015c5e5` |
| `data/tendon_1121/gait_meta.csv` | `cc30b4df157919e82266cf72030f59641b7277a4692dd8a4f61cb15712c74468` |
| `data/tendon_1121/walk_elastic.csv` | `8b72883089b0a839f599af800778fbdba9a0016dad29bedcbbe41095f0ca44e6` |

## External data (not included)

This repository includes no third-party data, except the items listed in NOTICE. The panels below draw data of Ton and Song (2026), which has to be obtained from its source and placed at the path given (checked by sha256) to redraw them:

- `src/data/predwalk_ton/human_ton2026.npz`: the human reference curves of Ton and Song's walking figure (their Fig. 2): kinematics from Rose and Gamble (2006), joint moments and ground forces from Camargo et al. (2021), muscle activity from Perry and Burnfield (2010), on a 0 to 100 % gait cycle. Source: Ton and Song (2026), bioRxiv 2026.06.09.731213; the human data files of Ton and Song's Fig. 2, from its authors, resampled to the gait cycle. Needed for panel(s) a, b. sha256 `a47a1892d0ce380d388e3b0e20f9086fbcc87d622b94103f4f4817aea872c04a`, 43284 bytes.
- `src/data/predwalk_ton/rmse_five_models.csv`: the RMSE per variable of Ton and Song's four controllers, from the first author's Fig. 2 code and simulation files, and DiffNeuSim's computed with the same code against the same human data. Source: Ton and Song (2026), bioRxiv 2026.06.09.731213; the first author's Fig. 2 code and data (Ton and Song's RMSE method applied to all five models). Needed for panel(s) a, b. sha256 `36482b2a24032d1038d9239bb18e940e28013d51db1f2a67160aa132b3d6b328`, 3256 bytes.

## What each script says about its data

The scripts' own docstrings, as they were when the figure was made:

### `make_fig_predwalk_ton.py`

```text
Fig. 5 (walking) and Fig. 6 (running) in the format of Ton and Song's comparison of spinal control architectures
(their Fig. 2: kinematics, kinetics and muscle activations over the gait cycle, with the RMSE to human data as stacked
bars), with the 1-R row left out.

Walking (default), all curves over the gait cycle from right heel strike, 101 points:
  human        data/predwalk_ton/human_ton2026.npz, the human references of their figure (made by convert_ton_human.py from
               the author's files): kinematics Rose and Gamble (mean and bounds), joint moments and ground forces Camargo
               et al. 2021 (mean and s.d.), muscle activity Perry and Burnfield 2010 (no spread)
  reflex       Ton and Song's reflex controller: its RMSE bar segments as measured from their Fig. 2
               (data/predwalk_ton/ton2026_fig2_reflex_rmse.csv and README.md); its curves are not available. With
               --reflex NPZ (keys as the model dict below, plus toe_off) its curves are drawn and its bars computed instead.
  DiffNeuSim   data/tendon_1121/walk_elastic.csv, the kept walking policy (53 strides, 1.22 m/s), mean over strides
Running (--run): the running policy of the effort-gated reward commanded to 5.0 m/s (curriculum, held at the final
epoch 6,300, seed 5; data/predrun/run_gated_v5p0.csv and run_meta.csv: 116 strides with mean actions, 4.86 m/s, flight
in every stride of all 8 starts), chosen as the existing running policy closest to the human data's speed
(summed hip, knee and ankle RMSE 44.6 degrees, against 69.8 for the earlier 6.30 m/s sprint policy,
data/tendon_1121/sprint_elastic.csv), against runners at 4.5 m/s (data/predrun/fukuchi2017_run_4p5_hka.npz, Fukuchi,
Fukuchi and Duarte 2017, hip, knee and ankle angles only). No RMSE bars: the human data cover three angles only.

Speeds: the same reward's policies at other speeds are drawn with the main one, light (slow) to dark
(fast), from data/speeds (speeds_meta.csv): walking, the speed sweep's kept seeds at commands 0.73, 1.03, 1.53 and
1.73 m/s (0.67, 0.97, 1.44 and 1.65 m/s; the sweep's evaluation). The RMSE bars and the numbers file stay with the main
policy.
Simulated curves are solid in stance and dotted in swing. Trunk lean is the sacrum-to-cervical line against vertical,
forward positive, relative to the standing pose. Moments are net internal moments in % body weight x leg length (hip and
knee extension and ankle plantarflexion positive), ground forces in % body weight (fore-aft positive forward).
Activations are F_max-weighted means of each group's right-leg muscles, compared unscaled with the 0 to 1 EMG.
RMSE: each bar stacks the root-mean-square difference to the human mean of every variable in its column (one segment
per variable, in the order plotted); the dashed line marks each controller's total.

Layout follows decisions S7: built at the printed width (6.5 in) and included unscaled; panel titles 8 pt, labels 6 pt,
tick numbers 5 pt.

Tendons (--tendon, Fig. 9): the walking policy with elastic tendons (data/tendon_1121/walk_elastic.csv)
and the same reward retrained with rigid tendons (walk_rigid.csv), both against the same human references and with RMSE
bars beside the reflex model's; no other speeds.

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_predwalk_ton.py [--run | --tendon] [--reflex NPZ]
Outputs: paper/figures/fig_predwalk_ton.pdf, fig_predrun_ton.pdf or fig_tendonwalk_ton.pdf, and its _numbers.txt beside
this script
```
