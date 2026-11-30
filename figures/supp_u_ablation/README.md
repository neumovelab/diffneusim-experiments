# Supplementary Fig. S8: A tenfold smaller activation penalty raises activation but not the cost of walking

Source: the paper's working repository, where this PDF was made.

| Panel | Script (in `src/`) | Paper file (in `paper/`) |
|---|---|---|
| whole figure | `make_fig_u_ablation.py` | `fig_u_ablation.pdf` |

## Check

From `figures/`, in the environment(s) the figure was made with:

```bash
uv run --no-project --python 3.12 --with matplotlib==3.11.2,numpy,pillow,scipy,pymupdf python -I check.py supp_u_ablation
```

`check.py` verifies every input by sha256, runs the scripts in `src/` (they write next to this README) and compares each output with `paper/`: identical bytes, or for a PDF every pixel of the page at 200 dpi. The scripts typeset with LaTeX (usetex; libertine and newtxmath). Checked on 2026-11-25: every output equal to the paper's.

## Inputs (in `src/`)

| File | sha256 |
|---|---|
| `data/cot/u_ablation.csv` | `6bfd6f00465a1b75633d3c187a7ff260cbd40119126ef4cc2d3fd20207ee54dc` |

## What each script says about its data

The scripts' own docstrings, as they were when the figure was made:

### `make_fig_u_ablation.py`

```text
Supplementary figure: walking policies retrained with the activation weight of the walking reward cut from 10 to 1,
everything else unchanged, at commands 0.73, 1.23 and 1.73 m/s, seeds 3 and 4. Each is paired with the speed sweep's
policy of the same command and seed (weight 10).

Data: data/cot/u_ablation.csv, one row per pair.
  speed_*: measured speed over whole right strides; cot_F_*: gross cost of transport in the convention of
    fig_cot.pdf (Falisse et al.'s code of the Bhargava et al. model, 1.2 W/kg basal, whole strides).
  F_AM_W_*: activation plus maintenance heat of that model (W).
  mean_act_*: median over starts of the mean muscle activation in the analysis window, to three decimals as reported;
    panel c's changes from these rounded values differ from the unrounded ones by up to 2 points (58 against 56 %).
  gait_*: walk or run by the phase criterion of fig_cot.pdf.

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_u_ablation.py [--png PATH]
Output: paper/figures/fig_u_ablation.pdf
```
