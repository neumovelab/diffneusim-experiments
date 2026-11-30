# Supplementary Fig. S4: The muscle-driven body simulated by DiffNeuSim and by MuJoCo

Source: renders by the paper video's render engine from DiffNeuSim's and MuJoCo's records (`src/README.md` says how; not rerun here), reduced to 2,400 px wide as in the authors' manuscript build.

| Panel | Script (in `src/`) | Paper file (in `paper/`) |
|---|---|---|
| a | `reduce_strips.py` (from the render `data/renders_full/kick_strip.png`) | `kick_strip.png` |
| b | `reduce_strips.py` (from the render `data/renders_full/hand_strip.png`) | `hand_strip.png` |
| c | `reduce_strips.py` (from the render `data/renders_full/walk_strip.png`) | `walk_strip.png` |

## Check

From `figures/`:

```bash
uv run --no-project --python 3.13 --with matplotlib==3.10.0,numpy,pillow,scipy,pymupdf python -I check.py supp_sim2sim_muscle
```

`check.py` verifies the three full renders by sha256, runs `reduce_strips.py` (Lanczos resampling to 2,400 px wide) and compares each output with `paper/`: identical bytes or every decoded pixel. Checked on 2026-11-28 (Pillow 13.0.0): every pixel equal to the paper's.

## Render

The full renders (`src/data/renders_full/`, 7,500 and 10,000 px wide) are shipped as made; they are not rendered again here. How they were made is in `make_stills.py` (below) and `src/README.md`.

## Inputs (in `src/`)

| File | sha256 |
|---|---|
| `data/renders_full/hand_strip.png` | `ad1fbe1e14563a31c2e08df2c6db64f0df81883c8d68b835d7ab175dff2fd44f` |
| `data/renders_full/kick_strip.png` | `29b6c3dbf6903692075726a37043bc877922f9f593a286d446c6724d37ff1cfc` |
| `data/renders_full/walk_strip.png` | `72a6bd11968bd1bdde6f427aa3e65f38b0bb0e18eb64f51e026e1d5dc4eb6576` |

## What each script says about its data

The scripts' own docstrings, as they were when the figure was made:

### `make_stills.py`

```text
Paper stills of the muscle-body sim2sim: DiffNeuSim's body solid, MuJoCo's as the red translucent ghost laid over it, drawn
by DiffNeuSim's own renderer through the paper video's render engine (the video's look; its folder in PROMO_RENDER),
which is imported, not changed.

  cd <DiffNeuSim's renderer tree>   # the tree the engine drives; PROMO_RENDER, PROMO_RECORDS set
  uv run --no-project --with "moderngl,numpy,pillow,imageio[ffmpeg],scipy,fast-simplification" python make_stills.py OUT_DIR [JOB...]

Jobs: kick_strip, kick_big, hand_strip, hand_big, walk_strip, kick_pair, hand_pair. Each still is one record frame (exact
10 ms rows, no motion blur). A strip is 5 frames from one fixed camera, also joined into one image.
```
