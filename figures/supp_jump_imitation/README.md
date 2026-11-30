# Supplementary Fig. S10: Jump imitation with elastic and rigid tendons

Source: the jump panel of make_fig_tendon_1121.py in the paper's working repository (see the script's docstring for the one changed line); the paper file is byte-identical to the one the author's manuscript uses.

| Panel | Script (in `src/`) | Paper file (in `paper/`) |
|---|---|---|
| whole figure | `make_fig_jumppair.py` | `fig_jumppair.pdf` |

## Check

From `figures/`, in the environment the figure was made with:

```bash
uv run --no-project --python 3.12 --with matplotlib==3.11.2,numpy,pillow,scipy,pymupdf python -I check.py supp_jump_imitation
```

`check.py` verifies every input by sha256, runs the scripts in `src/` (they write next to this README) and compares each output with `paper/`: identical bytes, or for a PDF every pixel of the page at 200 dpi. The scripts typeset with LaTeX (usetex; libertine and newtxmath). Checked on 2026-11-29: every output equal to the paper's, with the external data below in place; without it, check.py skips the figure and names the source.

## Inputs (in `src/`)

| File | sha256 |
|---|---|
| `data/tendon_1121/jump_elastic.csv` | `895aaab459e20171f2ec1584e4c2ae301dbceb8e65a83c669c4d2fbec149483d` |
| `data/tendon_1121/jump_rigid.csv` | `ca7aa62dde72ca2a22f1a7dcd2b7b46c3a8d52c9a5f115e2556f2512550cb40a` |

## External data (not included)

This repository includes no third-party data, except the items listed in NOTICE. The figure draws the data below, which has to be obtained from its source and placed at the path given (checked by sha256) to redraw it:

- `src/data/tendon_1121/jump_clip_pelvis_z.csv` (sha256 `b642c7c78ec668a7e57f91795a7458b5bde349e6e54f6a6c20af92de9f733b7b`): the reference clip's pelvis height at each 10 ms control step of the tracked jump (columns t_s, pelvis_z_clip_m). Source: the reference clip of the tracked jump (AMASS motion capture), which the repository does not redistribute. It is not distributed: it derives from AMASS motion capture, whose licence does not allow redistribution.

## What each script says about its data

The scripts' own docstrings, as they were when the figure was made:

### `make_fig_jumppair.py`

```text
Supplementary Fig. S10: the tracked jump of each tendon version, pelvis height, triceps surae activation and tendon energy
(fig_jumppair.pdf). The jump panel of the paper's make_fig_tendon_1121.py (the paper's figure source) as its own script,
code unchanged but for one line: the reference clip's pelvis height is read from its own file (data/tendon_1121/jump_clip_pelvis_z.csv,
external: the clip is AMASS data, which this repository does not redistribute) instead of a column of jump_elastic.csv. The script's
other figure (fig_tendongait.pdf) and the human data it loads are not part of this figure.

Data: data/tendon_1121/jump_elastic.csv, jump_rigid.csv: the tracked jump at the final checkpoint, one row per 10 ms control step:
pelvis height, the six triceps surae activations and tendon elastic energy (whole body, triceps surae, knee extensors; zero for rigid
tendons by construction); data/tendon_1121/jump_clip_pelvis_z.csv (external): the reference clip's pelvis height at the same steps.

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_jumppair.py [--png DIR]
Output: fig_jumppair.pdf (next to this folder's README; paper/fig_jumppair.pdf is the paper's file)
```
