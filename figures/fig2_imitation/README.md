# Fig. 2: Individual-motion and generalist imitation learning

Source: the authors' manuscript build, which runs the author's edited copies of these scripts over the paper's figure sources. Panels a, b and d come from a later build of the manuscript, which runs later versions of the scripts over the same figure sources with the newer render data named below: panel a is set B3 (turn right and walk straight in place of the two jump-in-place clips, `src/data/renders/gallery_1121/onespace_1127/README.md`), panel b has the times under their markers and muscle-supermimic's diamond alone, and panel d's 360 jumping kick label is moved right.

| Panel | Script (in `src/`) | Paper file (in `paper/`) |
|---|---|---|
| a | `make_fig_imitation_scene_1127.py` | `fig_imitation_scene.pdf` |
| b | `make_fig_curves_1121.py --letter b` | `fig_curves_1121.pdf` |
| c | `make_fig_success.py --letter c` | `fig_success.pdf` |
| d | `make_fig_specialists_scene.py` | `fig_specialists_scene.pdf` |

## Check

From `figures/`, in the environment(s) the figure was made with:

```bash
uv run --no-project --python 3.13 --with matplotlib==3.10.0,numpy,pillow,scipy,pymupdf python -I check.py fig2_imitation
```

`check.py` verifies every input by sha256, runs the scripts in `src/` (they write next to this README) and compares each output with `paper/`: identical bytes, or for a PDF every pixel of the page at 200 dpi. The scripts typeset with LaTeX (usetex; libertine and newtxmath). Checked on 2026-11-25 (panel c) and 2026-11-28 (panels a, b, d): every output equal to the paper's.

## Inputs (in `src/`)

| File | sha256 |
|---|---|
| `data/curves_1121/heldout_return_geyer.csv` | `af371864bd9d732df359e498b64fffca6a676dfc805613b751a40ddd0ef2a116` |
| `data/curves_1121/heldout_return_vs_trainer_minutes.csv` | `0b157ced62795cbeec3308ba8858e00822bea5ed3097fde9a3058b6ed3a85e80` |
| `data/curves_1121/musclemimic_reported_success.csv` | `34ebde3ed1ebbe965581af20f40c8e5962ad3b7ca5617c4279749165b57888aa` |
| `data/curves_1121/success_rate_checkpoints.csv` | `3c8f181ffed1deb85ffa83fb1c2ea4e7dc1d458e40d725f8974879a982f46436` |
| `data/imitation_oneclip/oneclip_scratch_1123.csv` | `1c2205f02f4d7d721d4a6ae38d029d936fe524aec1168a86a82a62b5826f2592` |
| `data/renders/gallery_1121/onespace_1124/SHA256SUMS` | `9d5daf5f159237bf8891e3c8239eb30c79bb176ebbfd9c6ce788867501f803d9` |
| `data/renders/gallery_1121/onespace_1124/fig2b_label_anchors_dyn2.csv` | `5dbbb4b3a10a50beca78049fc2404de76308dd3fe83955f72e8152630878a69e` |
| `data/renders/gallery_1121/onespace_1124/fig2b_specialists_dyn2.png` | `c669c19e718bcf5c1903db9cc591c35b6838bfc2044de4a2408800e812a1baa5` |
| `data/renders/gallery_1121/onespace_1127/SHA256SUMS` | `12839049173b1df0bc4affe7e2839ee5906aa864f8388a3d13914c491652b80e` |
| `data/renders/gallery_1121/onespace_1127/fig2a_imitation_dyn.png` | `8cd50ce6aa097ed0d38e1bfb82ca2626e9994d17460b2027569c43a851dcbfa6` |
| `data/renders/gallery_1121/onespace_1127/fig2a_label_anchors_dyn.csv` | `be1ece059b3c25fdc4b868ed6f9af75f7dbe7e89eb0cfb23602ccc1ce212b160` |

## What each script says about its data

The scripts' own docstrings, as they were when the figure was made:

### `make_fig_imitation_scene_1127.py`

```text
Fig. 2a (a copy of make_fig_imitation_scene.py): the authors' note that "jump in place, push" and "punch, jump in
place" do not represent their motions (the policies pass without leaving the ground); those two groups are
replaced by turn right and walk straight (the one-clip benchmark's KIT_348_turn_right09 and KIT_8_WalkingStraightForwards09; set B,
the authors' choice, with turn right's snapshots 16% closer together and moved 0.95 m left at constant depth, so its
rightmost body clears the "walk sideways, run" label; set B3), re-rendered in the same pipeline
(the render's README, data/renders/gallery_1121/onespace_1127/README.md, "Set B3").

One-clip imitation from scratch, six policies in ONE perspective scene (one render, the
camera style of Fig. 2b; data/renders/gallery_1121/onespace_1127/fig2a_imitation_dyn.png, 2800 x 880, no text), strobes
faint (older) to opaque (newest), no overlap within a motion (two groups at the back partly hidden). Each group gets its
label in the empty box the render left for it (fig2a_label_anchors_dyn.csv): the motion's name and the time the policy
took to learn the clip from scratch on one RTX 4090 (the one-clip benchmark, Supplementary Table S8;
data/imitation_oneclip/oneclip_scratch_1123.csv, checked against the anchors here).

Run: uv run --no-project --with matplotlib,numpy,pillow python -I make_fig_imitation_scene_1127.py [--png PATH]
Output: fig_imitation_scene.pdf (next to this folder's README; paper/fig_imitation_scene.pdf is the paper's file)
```

### `make_fig_curves_1121.py`

```text
Fig. speed, panel b: held-out return of the generalist imitation policy against training time on one RTX 4090.

Data: data/curves_1121/heldout_return_vs_trainer_minutes.csv, one row per evaluation (every 60 epochs) of five runs of
MuscleMimic's tracking task with the fast recipe (4,096 worlds, 32-step windows), Millard muscles with the source
parameters and the paper floor, 2026-11-21:
  elastic_s2/s3/s4   elastic tendons, seeds 2-4, to epoch 1,080 (the recipe's stop)
  elastic_long_s2    elastic tendons, seed 2 trained on to epoch 1,500; it repeats elastic_s2 up to epoch 1,080
  rigid_s2           rigid tendons, seed 2, to epoch 1,080
and data/curves_1121/heldout_return_geyer.csv: three seeds (2-4) with Geyer and Herr's law, same body, floor, recipe,
GPU and clock (2026-11-22). Line style marks the muscle law as in panel a (Geyer and Herr solid, Millard et al. dashed).
Return is muscle-supermimic's normalized return of the averaged policy on the 108 held-out KIT clips. Time is the
trainer's clock, without compilation and warm-up. The run trained on first passes MuscleMimic's 92.62 % success
(MuscleMimic's own scoring, not drawn) at epoch 1,320; that point is marked. muscle-supermimic's time to 0.83 is our run
on the same GPU (17.8 min, numbers.tex).

Main version (Fig. 2c): only the elastic Millard body, named "DiffNeuSim" (three thin seeds and
their mean); no Geyer-Herr, rigid-tendon or extended-seed lines, no star and no 92.62 % marker; muscle-supermimic is its preprint's
reported time to the return of 0.83 (8.9-9.0 min, MS-Human-700 on an RTX 5090; numbers.tex tMsmFastA/B, Supplementary Note 9), a
different body and GPU. --complete draws the earlier full version (both laws, rigid tendons, the extended seed, the star
and our muscle-supermimic run) for the supplement. Fonts 4, 6 and 8 pt only.

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_curves_1121.py [--complete] [--png PATH]
Output: paper/figures/fig_curves_1121.pdf (main) or fig_curves_complete.pdf (--complete)
```

### `make_fig_success.py`

```text
Fig. 2d: MuscleMimic's success rate on the 108 held-out KIT clips against training time, for DiffNeuSim and as
MuscleMimic reports it.

Data:
  data/curves_1121/success_rate_checkpoints.csv: DiffNeuSim checkpoints scored with MuscleMimic's code (three evaluation
    seeds, averaged), at the 0.83 crossing and at the recipe's last epoch (1,080) for three seeds of each muscle law, and
    for the Millard seed-2 run continued to epoch 1,500; time is the trainer's clock on one RTX 4090.
  data/curves_1121/musclemimic_reported_success.csv: MuscleMimic's reported success rates (arXiv 2603.25544: Table 3,
    two retargetings at 2 billion steps; Table 6, the ablation baseline at 2 billion steps; Table 2, the final model at
    15.87 billion steps), converted to time with its reported 20 h per billion environment steps on one H100.

Main version (Fig. 2d): DiffNeuSim only (the elastic Millard body, three seeds, at the 0.83 crossing
and the last epoch); no Geyer-Herr law, no continued run and no star. --complete draws the full version (both laws,
Geyer and Herr solid, Millard et al. dashed, the continued seed and the first checkpoint above 92.62 %) for the
supplement. Fonts 4, 6 and 8 pt only.

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_success.py [--complete] [--png PATH]
Output: paper/figures/fig_success.pdf (main) or fig_success_complete.pdf (--complete)
```

### `make_fig_specialists_scene.py`

```text
Fig. 2b: the four specialists in ONE perspective scene (one render, camera 30.5 degrees down;
pick-up back left, 360 jumping kick back right, dance jump on the middle diagonal, handstand kick-up in front), strobes
faint (older) to opaque (newest), no overlap (data/renders/gallery_1121/onespace_1124/fig2b_specialists.png, 2298 x 1500,
no text). Each group gets its label in the empty box the render left for it (fig2b_label_anchors.csv): the motion's name
and its fine-tuning time from the generalist (Supplementary Table S12; two of the four do not learn from scratch within
600 s, so the fine-tuning times are the ones that apply).

Dynamic version: one perspective camera 17 degrees down with a 55-degree vertical field of
view, the handstand kick-up large in front, the 360 jumping kick in the mid-ground, the dance jump behind and the
pick-up small far back (fig2b_specialists_dyn2.png, 2800 x 1220, and fig2b_label_anchors_dyn2.csv). The earlier
static render stays in the folder.

Run: uv run --no-project --with matplotlib,numpy,pillow python -I make_fig_specialists_scene.py [--png PATH]
Output: paper/figures/fig_specialists_scene.pdf
```

muscle-supermimic's time in Fig. 2b (17.8 min, `MSM_TO_TARGET` in `make_fig_curves_1121.py`) comes from our runs of its
released code (db50e16, the fast BlinkMimic recipe at 100 Hz control) on MyoFullBody without muscle observations: one RTX 4090 at 450 W,
three seeds of 20 minutes, warm compile caches, each checkpoint scored with its own evaluation (the 108 held-out KIT clips, frame 0,
deterministic). `src/data/curves_1121/musclesupermimic_heldout_return.csv` holds every checkpoint's normalised return against its
runner's training clock; the first crossings of 0.83, interpolated linearly, are 19.24, 16.27 and 16.49 min for seeds 0, 1 and 2
(`MSM_RANGE`), and the three seeds' mean curve (the checkpoints every seed shares) crosses at 17.82 min.

The specialists' fine-tuning times in Fig. 2b (6.0, 9.5 and 68.4 min and 2.4 h, `FT` in `make_fig_specialists_scene.py`) were
read from the training host's clock. `src/data/specialist_checkpoint_times.csv` holds what survives of it: each saved checkpoint's
modification time, in seconds after its run directory was created, on one H200 (the quoted epoch marked). The run directory is
created before the process starts up and compiles, so these times include that start-up (about 9 to 11 minutes); the training's own
start time was not kept. Each run's rate between its first saved checkpoint and the quoted one, times the quoted epoch, gives 5.89,
9.39 and 68.26 min and 2.40 h (8,629 s; the kick's run log recorded 8,641 s), within about 0.1 min of the quoted values.
