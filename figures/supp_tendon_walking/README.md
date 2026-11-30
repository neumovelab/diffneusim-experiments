# Supplementary Fig. S9: Walking with elastic and rigid tendons, every variable

Source: the paper's working repository, where this PDF was made (the script changed later).

| Panel | Script (in `src/`) | Paper file (in `paper/`) |
|---|---|---|
| whole figure | `make_fig_predwalk_ton.py --tendon` | `fig_tendonwalk_ton.pdf` |

## Check

From `figures/`, in the environment(s) the figure was made with:

```bash
uv run --no-project --python 3.12 --with matplotlib==3.11.2,numpy,pillow,scipy,pymupdf python -I check.py supp_tendon_walking
```

`check.py` verifies every input by sha256, runs the scripts in `src/` (they write next to this README) and compares each output with `paper/`: identical bytes, or for a PDF every pixel of the page at 200 dpi. The scripts typeset with LaTeX (usetex; libertine and newtxmath). Checked on 2026-11-25: every output equal to the paper's, with the external data below in place; without it, check.py skips the panels that need it and names the source.

## Inputs (in `src/`)

| File | sha256 |
|---|---|
| `data/speeds/speeds_meta.csv` | `77684243bf53866fa7119374f20a25216c9c9e3a974a0f0451845267cfa18a29` |
| `data/tendon_1121/gait_meta.csv` | `cc30b4df157919e82266cf72030f59641b7277a4692dd8a4f61cb15712c74468` |
| `data/tendon_1121/walk_elastic.csv` | `8b72883089b0a839f599af800778fbdba9a0016dad29bedcbbe41095f0ca44e6` |
| `data/tendon_1121/walk_rigid.csv` | `266c55e9eedd3373cf7fcd1541a50ab5f4f85d7c73ea4e7cb951ce33be9ecbe9` |

## External data (not included)

This repository includes no third-party data, except the items listed in NOTICE. The panels below draw data of Ton and Song (2026), which has to be obtained from its source and placed at the path given (checked by sha256) to redraw them:

- `src/data/predwalk_ton/human_ton2026.npz`: the human reference curves of Ton and Song's walking figure (their Fig. 2): kinematics from Rose and Gamble (2006), joint moments and ground forces from Camargo et al. (2021), muscle activity from Perry and Burnfield (2010), on a 0 to 100 % gait cycle. Source: Ton and Song (2026), bioRxiv 2026.06.09.731213; the human data files of Ton and Song's Fig. 2, from its authors, resampled to the gait cycle. Needed for panel(s) whole figure. sha256 `a47a1892d0ce380d388e3b0e20f9086fbcc87d622b94103f4f4817aea872c04a`, 43284 bytes.
- `src/data/predwalk_ton/ton2026_fig2_reflex_rmse.csv`: the RMSE bar segments of Ton and Song's reflex-based model, read from the raster of their Fig. 2. Source: Ton and Song (2026), bioRxiv 2026.06.09.731213; their Fig. 2 (bar segments read from the bottom of each bar, kinetics in %). Needed for panel(s) whole figure. sha256 `590221ca5339941630a1d9ab96accdb985a3b475f210b8cba5ddab3ab1d0725c`, 360 bytes.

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
