# Fig. 5: Effects of tendon elasticity on predicted movement

Source: the authors' manuscript build, which runs the author's edited copies of these scripts over the paper's figure sources. Panel c is the manuscript's current Fig. 5c: run 2 of each arm of the jump for height, the highest jumps (elastic rise 0.536 m, rigid 0.413 m), drawn by `make_fig_jump_vertical_run2.py` from the render `data/renders/r18_run2_1126`, at the width of a later build of the manuscript, which runs later versions of the scripts over the same figure sources with the newer render data named below (`--width 1.692`, so that its image bottom meets panel b's).

| Panel | Script (in `src/`) | Paper file (in `paper/`) |
|---|---|---|
| a | `make_fig_tendonwalk_compact.py` | `fig_tendonwalk_compact.pdf` |
| b | `make_fig_sprint_strobe.py` | `fig_sprint_strobe.pdf` |
| c | `make_fig_jump_vertical_run2.py --width 1.692` | `fig_jump_vertical.pdf` |

## Check

From `figures/`, in the environment(s) the figure was made with:

```bash
uv run --no-project --python 3.13 --with matplotlib==3.10.0,numpy,pillow,scipy,pymupdf python -I check.py fig5_tendon
```

`check.py` verifies every input by sha256, runs the scripts in `src/` (they write next to this README) and compares each output with `paper/`: identical bytes, or for a PDF every pixel of the page at 200 dpi. The scripts typeset with LaTeX (usetex; libertine and newtxmath). Checked on 2026-11-25 (panels a, b) and 2026-11-28 (panel c): every output equal to the paper's, with the external data below in place; without it, check.py skips the panels that need it and names the source.

## Inputs (in `src/`)

| File | sha256 |
|---|---|
| `data/renders/r17_scene_1124/SHA256SUMS` | `731ae4178dbb578e733c1fe85ec7edd9a8df86e92fbe28b056466ba8caacd4ee` |
| `data/renders/r17_scene_1124/fig9b_FINAL_d_ortho_gap2p0_pitch35_rigidtint_blue.csv` | `362043f4d132967b627b0e8e10694d341e4cf982e46a36000826f54beffb9e6c` |
| `data/renders/r17_scene_1124/fig9b_FINAL_d_ortho_gap2p0_pitch35_rigidtint_blue.png` | `3d02aa508bf51e1d4f797634be05fb7ea7cf01375a5555683be7e8a92e17e989` |
| `data/renders/r18_run2_1126/SHA256SUMS` | `7fb0b7178bd718d2861fe6bc55ef58a3ffb606d6e02278af202cbec5e1b154a6` |
| `data/renders/r18_run2_1126/r18_vertical_v3_best.csv` | `71f8a29bcfd7c9b113bad2ecce6f75f3bce99ebbbad18ba957560c1ddb1ebbf2` |
| `data/renders/r18_run2_1126/r18_vertical_v3_best_lines.json` | `606ebe82a796593109b830064b3c98ebda0583c9d404b005465a4802b771eec4` |
| `data/renders/r18_run2_1126/r18_vertical_v3_best_lines.png` | `1c492727fcd74d5b61342cc8a5467850b6fbd5cef81927130546935e2107fda5` |
| `data/tendon_1121/gait_meta.csv` | `cc30b4df157919e82266cf72030f59641b7277a4692dd8a4f61cb15712c74468` |
| `data/tendon_1121/walk_elastic.csv` | `8b72883089b0a839f599af800778fbdba9a0016dad29bedcbbe41095f0ca44e6` |
| `data/tendon_1121/walk_rigid.csv` | `266c55e9eedd3373cf7fcd1541a50ab5f4f85d7c73ea4e7cb951ce33be9ecbe9` |

## External data (not included)

This repository includes no third-party data, except the items listed in NOTICE. The panels below draw data of Ton and Song (2026), which has to be obtained from its source and placed at the path given (checked by sha256) to redraw them:

- `src/data/predwalk_ton/human_ton2026.npz`: the human reference curves of Ton and Song's walking figure (their Fig. 2): kinematics from Rose and Gamble (2006), joint moments and ground forces from Camargo et al. (2021), muscle activity from Perry and Burnfield (2010), on a 0 to 100 % gait cycle. Source: Ton and Song (2026), bioRxiv 2026.06.09.731213; the human data files of Ton and Song's Fig. 2, from its authors, resampled to the gait cycle. Needed for panel(s) a. sha256 `a47a1892d0ce380d388e3b0e20f9086fbcc87d622b94103f4f4817aea872c04a`, 43284 bytes.
- `src/data/predwalk_ton/ton2026_fig2_reflex_rmse.csv`: the RMSE bar segments of Ton and Song's reflex-based model, read from the raster of their Fig. 2. Source: Ton and Song (2026), bioRxiv 2026.06.09.731213; their Fig. 2 (bar segments read from the bottom of each bar, kinetics in %). Needed for panel(s) a. sha256 `590221ca5339941630a1d9ab96accdb985a3b475f210b8cba5ddab3ab1d0725c`, 360 bytes.

## What each script says about its data

The scripts' own docstrings, as they were when the figure was made:

### `make_fig_tendonwalk_compact.py`

```text
Fig. 9a, compact (Fig. 9 = a walking plots, with c the jump apex pair to its right and b the
sprint strobe below): walking with elastic and with rigid tendons against Ton and Song's human references, three
kinematic, three kinetic and three activation panels, and beside them the RMSE totals of each group for the reflex
model (read from Ton and Song's Fig. 2), the elastic and the rigid walk. The totals are computed over the same variables
as the full figure (make_fig_predwalk_ton.py --tendon): kinematics trunk, hip, knee, ankle; kinetics both ground forces
and three moments; all nine activations, so they equal that figure's bars.

Data: data/tendon_1121/walk_elastic.csv, walk_rigid.csv, gait_meta.csv; data/predwalk_ton/human_ton2026.npz and
ton2026_fig2_reflex_rmse.csv. Colours: SIG elastic, RIGID_C rigid (the tint of the rigid renders), grey human.

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_tendonwalk_compact.py [--png PATH]
Output: paper/figures/fig_tendonwalk_compact.pdf
```

### `make_fig_sprint_strobe.py`

```text
Fig. 9b: the sprint of the elastic-tendon and the rigid-tendon body with the speed reward of Bolt reconstructed as
exactly as possible (R17 and its rigid twin, seed 1, epoch 2,000, mean actions, start 0), as strobes in ONE scene:
one orthographic camera 35 degrees above, the elastic body in the back lane (upper in the image),
the rigid body in the front lane (lower), tinted blue (#3A5FC8 at 48 %, the rigid colour of every figure), 2.0 m
apart, from one start line, at the same instants every 0.25 s from 1.50 to 4.00 s and at their TRUE positions
(data/renders/r17_scene_1124, README there). The arrow above the image belongs to the elastic lane and the one below
to the rigid lane, each from the pelvis at the first ghost to the pelvis at the last; at the right of each arrow, in large type, each
policy's steady speed (median over the 8 evaluation starts of each start's second-half forward speed, logged by
the training repository: 7.22 and 5.61 m/s); a
dotted line carries the rigid body's last position up to the elastic lane, where a bracket marks the elastic lead.

Cropped (panel b too elongated beside c): the image keeps x >= CROP_X0 px and fades to white
lane by lane just behind the trailing foot of each lane's 3.00 s ghost (FADE_E for the elastic lane above LANE_Y px,
FADE_R for the rigid lane below), so the ghosts from 3.00 to 4.00 s stay whole and earlier ghosts show only as faint
remains. The arrows start at the 3.00 s ghost of each lane.

Run: uv run --no-project --with matplotlib,numpy,pillow python -I make_fig_sprint_strobe.py [--png PATH]
Output: paper/figures/fig_sprint_strobe.pdf
```

### `make_fig_jump_vertical_run2.py`

```text
Fig. 5c, vertical strobe of the jump for height, from run 2 of each arm: the best of the three runs per arm (R18, the
highest jumps). Elastic: the s4 row's fullbody_sapo_ep0452_ema (actor epoch 352), COM
apex rise 0.5357 m, re-scored with the scoring env's 1.4 m pelvis ceiling lifted (the original scoring
cut that rollout mid-rise at 0.5109 m). Rigid: fullbody_sapo_ep0302_ema (actor epoch 202), 0.4126 m. Elastic left, rigid right
(tinted blue), each arm as two ghosts at one spot: the deepest crouch, faint, and the apex, opaque; horizontal drift removed; the arms
as close as no overlap allows (0.025 m clearance); one orthographic side camera. The render is the v2 pipeline unchanged
(the renderer's strobe tool, not shipped: VEV=bottom,apex ALPHA0=0.25 TINTF=0.85 GAPM=0.025), which reproduces the v2 render
byte for byte: data/renders/r18_run2_1126/r18_vertical_v3_best_lines.png and .json. Solid lines: each arm's apex centre-of-mass
height; dashed: standing; the rise above standing is written under each body.

Run: uv run --no-project --with matplotlib,numpy,pillow python -I make_fig_jump_vertical_run2.py [--png PATH]
Output: fig_jump_vertical.pdf (next to this folder's README; paper/fig_jump_vertical.pdf is the paper's file)
```
