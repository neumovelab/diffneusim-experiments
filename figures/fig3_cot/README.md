# Fig. 3: Task-driven predictive walking and running

Source: the authors' manuscript build, which runs the author's edited copies of these scripts over the paper's figure sources; the two strobe images are crops of renders, made by make_fig_strobe_scene.py (it also writes fig_strobe_walk_sprint.png, not used).

| Panel | Script (in `src/`) | Paper file (in `paper/`) |
|---|---|---|
| a | `make_fig_cot_main.py` | `fig_cot.pdf` |
| b (walking, running) | `make_fig_strobe_scene.py` | `fig_strobe_walk.png, fig_strobe_run.png` |

## Check

From `figures/`, in the environment(s) the figure was made with:

```bash
uv run --no-project --python 3.13 --with matplotlib==3.10.0,numpy,pillow,scipy,pymupdf python -I check.py fig3_cot
```

`check.py` verifies every input by sha256, runs the scripts in `src/` (they write next to this README) and compares each output with `paper/`: identical bytes, or for a PDF every pixel of the page at 200 dpi. The scripts typeset with LaTeX (usetex; libertine and newtxmath). Checked on 2026-11-25: every output equal to the paper's.

## Inputs (in `src/`)

| File | sha256 |
|---|---|
| `data/cot/cot_all_points.csv` | `2503f2b56219d0fb44f05cbd4fbec1674957fcb4617bee09993430da556cc668` |
| `data/renders/strobe_scene_v2_1124/SHA256SUMS` | `73689225d2f5315107ed27354e5a9034a8b86f13aa7294cbc8f4df3a4ebb67cf` |
| `data/renders/strobe_scene_v2_1124/fig4_alt_walk_sprint.csv` | `e97b98d82b983405b2a2376b5d2b3337b79e7d0c1554a61dd1ef4496d0453228` |
| `data/renders/strobe_scene_v2_1124/fig4_alt_walk_sprint.png` | `e2aa260f604bc08f339286a31ddd57319c5f2c0f56812e2fc83cdda827741456` |
| `data/renders/strobe_scene_v2_1124/run6_extra0p50_notext.csv` | `68f46cc4e93e4c3b72f8f002ee292e2f125a593d6c663d8922e1761b260467ca` |
| `data/renders/strobe_scene_v2_1124/run6_extra0p50_notext.png` | `5c82a19fb774042ef3f9e560f6ec36d2a776ac8d690ccb25925fbba3e0feb9c5` |
| `data/renders/strobe_scene_v2_1124/walk6_extra0p55_notext.csv` | `a3f3c46db734489cec05742678952b3eafddd467f907ec7baec6ac0e84fbb9b5` |
| `data/renders/strobe_scene_v2_1124/walk6_extra0p55_notext.png` | `6223711cedcdd52f52eb2c308e4dbf141c15cff93e8bb9ca49dec6bf35577402` |

## What each script says about its data

The scripts' own docstrings, as they were when the figure was made:

### `make_fig_cot_main.py`

```text
Cost of transport against speed, the single-panel main-text figure (the three-panel version
with the energy terms and the stride frequency is make_fig_cot_sweep.py -> fig_cot_threepanel.pdf).

Every policy of the walking reward (data/cot/cot_all_points.csv): filled circles walk, open circles have in-phase
potential and forward kinetic energy (running by the criterion of Falisse et al.), crosses mark the commands at which a
continued run collapsed (no run). Lines: a quadratic over the lowest-cost walking policy at each commanded speed and a
line over every running policy (the fits of the earlier figure), not in the legend.

Human curve on the right axis, affinely fitted to the walking fit: gross metabolic cost of human walking from Ralston
(1958), E = 29 + 0.0053 v^2 cal kg^-1 min^-1 with v in m/min, as COT = E / v (x 4.184 J/cal), and of human running from
the mean curvilinear fit of Batliner et al. (2018, sub-elite runners, treadmill, gross energy),
P = 0.5929 v^2 + 0.1186 v + 5.6986 W/kg, as COT = P / v, drawn over the speeds each study covers (walking 0.6 to 2.0,
running 1.78 to 5.14 m/s). The right axis maps the human scale onto ours by the least-squares affine map
ours = a * human + b between Ralston's curve and our walking quadratic over our walking speeds; the running curve uses
the same map. The map's coefficients are printed.

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_cot_main.py [--png PATH]
Output: paper/figures/fig_cot.pdf
```

### `make_fig_strobe_scene.py`

```text
Fig. 4 alternative (2): the walking and the running policy as
strobes in one perspective scene each, the camera 24 degrees off the side view and slightly above so the body comes
toward the viewer, six ghosts at equal 10 % steps over 0 to 50 % of the gait cycle (from the contact events), older
ghosts at alpha 0.45 rising to 1, and the ghosts spaced further apart than their true advance by the smallest extra
offset that keeps body overlap below 0.5 % (logged per ghost in the CSV; data/renders/strobe_scene_v2_1124, README
there). The renders carry no text; each is cropped to its content.

Run: uv run --no-project --with numpy,pillow python -I make_fig_strobe_scene.py
Output: fig_strobe_walk.png (the walking policy alone) and fig_strobe_run.png (running), the two the paper uses
(figure.json); it also writes fig_strobe_walk_sprint.png (the walking policy and the elastic sprint with Bolt's reward
in one scene, 4.5 m apart), which the paper does not use
```
