# Supplementary Fig. S3: Open-loop replay on the Unitree G1

Source: the paper's working repository (the PDF was made on 2026-11-16 and is unchanged since).

| Panel | Script (in `src/`) | Paper file (in `paper/`) |
|---|---|---|
| whole figure | `make_fig_simsim.py` | `fig_simsim.pdf` |

## Check

From `figures/`, in the environment(s) the figure was made with:

```bash
uv run --no-project --python 3.12 --with matplotlib==3.11.2,numpy,pillow,scipy,pymupdf python -I check.py supp_g1_openloop
```

`check.py` verifies every input by sha256, runs the scripts in `src/` (they write next to this README) and compares each output with `paper/`: identical bytes, or for a PDF every pixel of the page at 200 dpi. The scripts typeset with LaTeX (usetex; libertine and newtxmath). Checked on 2026-11-25: every output equal to the paper's.

## Inputs (in `src/`)

| File | sha256 |
|---|---|
| `data/g1_openloop/series_b.npz` | `536006da8db30b933ee2b6d956d72464222a9dae6467ac24764d221b14f8fe7b` |

## What each script says about its data

The scripts' own docstrings, as they were when the figure was made:

### `make_fig_simsim.py`

```text
Fig. simsim: open-loop difference between the GPU engine and MuJoCo on the Unitree G1.

Data: data/g1_openloop/series_b.npz: the GPU single-precision engine's recorded controls of one side-kick policy,
replayed without feedback from 8 start frames for 150 control steps of 20 ms. Pair "B" is the GPU engine against
MuJoCo 3.16.0; the other pairs are named in the file.
Run: uv run --no-project --with matplotlib,numpy python -I make_fig_simsim.py
Outputs: paper/figures/fig_simsim.pdf, and fig_simsim_numbers.txt beside this script
```
