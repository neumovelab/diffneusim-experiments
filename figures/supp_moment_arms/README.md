# Supplementary Fig. S1: Moment arms of selected right-side muscles

Source: the paper's working repository, where the author's manuscript takes this file from, byte-identical.

| Panel | Script (in `src/`) | Paper file (in `paper/`) |
|---|---|---|
| whole figure | `make_fig_moment.py` | `fig_moment.pdf` |

## Check

From `figures/`, in the environment the figure was made with:

```bash
uv run --no-project --python 3.12 --with matplotlib==3.11.2,numpy,pillow,scipy,pymupdf python -I check.py supp_moment_arms
```

`check.py` verifies every input by sha256, runs the scripts in `src/` (they write next to this README) and compares each output with `paper/`: identical bytes, or for a PDF every pixel of the page at 200 dpi. The scripts typeset with LaTeX (usetex; libertine and newtxmath). Checked on 2026-11-29: every output equal to the paper's, with the external data below in place; without it, check.py skips the figure and names the source.

## Inputs (in `src/`)

| File | sha256 |
|---|---|
| `data/moment_arms/curves_main.npz` | `7bc7ec97af1937e221034223fd9956d35d64868bb7f68e8ddf50dec50618822a` |
| `data/moment_arms/curves_spineC.npz` | `0c93b1d85ae4b5a97ce7e99e6a1b82c982c2c4386f0a57d0db31d2201d185157` |
| `data/moment_arms/moment_arms.csv` | `72909edb49eec727ab69e19b20e5b3d40c86cf4c453ac53cee3a3f0d96696926` |
| `data/moment_arms/moment_arms_spine_ourkin.csv` | `d010c02fe852ae5b1b4b377d984d12642324be77a01b89bd10cd0c2d62664903` |

## External data (not included)

This repository includes no third-party data, except the items listed in NOTICE (for this figure, the moment arms of MyoFullBody's muscle paths in `src/data/moment_arms/curves_*.npz`, computed on that Apache-2.0 model). The figure draws the data below, which has to be obtained from its source and placed at the path given (checked by sha256) to redraw it:

- `src/data/moment_arms/ref_pose_ranges.csv` (sha256 `69e1fbf34c8788e213fe3c574010af13cc2f5e9c60f8a0b58cfa760f21f53d63`): per-clip maximum and minimum joint angles of the KIT reference clips (summary statistics of the clips). Source: the KIT motion-capture clips (AMASS), which the repository does not redistribute. It is not distributed: it derives from AMASS motion capture, whose licence does not allow redistribution.

## What each script says about its data

The scripts' own docstrings, as they were when the figure was made:

### `make_fig_moment.py`

```text
Appendix figure: moment arms of selected muscles, our via-point paths against MyoFullBody's wrapped paths.

Data: data/moment_arms/
  moment_arms.csv, moment_arms_spine_ourkin.csv   one row per muscle and joint coordinate (convention r = -dl/dx)
  curves_main.npz, curves_spineC.npz              the swept curves the tables were computed from
  ref_pose_ranges.csv                             joint ranges of the 972 training and 108 held-out reference clips
Before drawing, every one of the 1,002 rows of moment_arms.csv is recomputed from the curves and must match to the
table's printed precision. In the main table x is the total lumbar rotation; in the second, MyoFullBody's paths are
driven by our spine kinematics.

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_moment.py
Output: paper/figures/fig_moment.pdf
Text is set by LaTeX in the paper's fonts, so a TeX installation with the libertine and newtx packages is needed.
```
