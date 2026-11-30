# Supplementary Fig. S7: Muscle cost of transport without a basal rate

Source: the paper's working repository, where this PDF was made.

| Panel | Script (in `src/`) | Paper file (in `paper/`) |
|---|---|---|
| whole figure | `make_fig_cot_net.py` | `fig_cot_net.pdf` |

## Check

From `figures/`, in the environment(s) the figure was made with:

```bash
uv run --no-project --python 3.12 --with matplotlib==3.11.2,numpy,pillow,scipy,pymupdf python -I check.py supp_cot_net
```

`check.py` verifies every input by sha256, runs the scripts in `src/` (they write next to this README) and compares each output with `paper/`: identical bytes, or for a PDF every pixel of the page at 200 dpi. The scripts typeset with LaTeX (usetex; libertine and newtxmath). Checked on 2026-11-25: every output equal to the paper's.

## Inputs (in `src/`)

| File | sha256 |
|---|---|
| `data/cot/cot_all_025MPa.csv` | `741c91f58da4673a8a942773434ed305b9e656e23e0cf35c19ff76a2278f9edc` |
| `data/cot/cot_all_06MPa.csv` | `a77e52fbeadb9703f079c5a9cfd6fb2ccbdf12e2bc8c8d577fd95a352a10023e` |
| `data/cot/cot_more_025MPa.csv` | `0ba90966ea186c42ccef2be0c435fcfdb2422cfcdf03ea6174435f31e3b36386` |
| `data/cot/cot_more_06MPa.csv` | `0ba90966ea186c42ccef2be0c435fcfdb2422cfcdf03ea6174435f31e3b36386` |
| `data/cot/cot_speed_sweep.csv` | `635535c693d6cc7c7bd0942c5712ceab7af1159fc08f4f0d306b96505e490f77` |

## What each script says about its data

The scripts' own docstrings, as they were when the figure was made:

### `make_fig_cot_net.py`

```text
Supplementary Fig. S7 (fig_cot_net.pdf): cost of transport against speed for the predictive walking and running policies, in the format of Bramble and
Lieberman (2004), Fig. 2b: walking as a curve over its speeds, running as a line over its speeds, on one axis.

Data: data/cot/cot_all_06MPa.csv and data/cot/cot_all_025MPa.csv, one row per policy, from the energy records of its
averaged policy (eight starts, control steps 500-999, 2 ms physics steps). Metabolic energy is computed after training
with the models of Bhargava et al. (2004) and Umberger et al. (2003), summed over all muscles, net of negative work as in
the papers, without a basal rate, per kilogram of body mass (84.3 kg) and metre travelled. Both models scale heat with
muscle mass: 0.6 MPa is the specific tension of the model's own force data (Rajagopal et al. 2016), 0.25 MPa the
convention of Umberger et al. and of the walking reward's metabolic term (leg muscles 2.4 times heavier).
Walking: data/cot/cot_speed_sweep.csv, the speed sweep of main-text Fig. 6 (0.70 m/s and 21 commanded speeds from 0.73
to 2.73 m/s, seeds 3 to 5; the selected seed per speed, the highest return, joined: filled circles walk, open squares
have in-phase potential and forward kinetic energy, running by the energy-phase criterion of Falisse et al. with a
flight phase only from about 2.5 m/s; the other seeds small open circles). Its net columns follow from each policy's energy components: the heat terms of both models scale
with muscle mass and the work term does not, so both mass conventions follow from one record.
Running: the running reward (main-text Eq. 5) with its forward push capped at the command (2.5, 3.75, 5.0 m/s); the
open diamond is the running policy whose speed was rewarded without a target.

Rows: muscle-mass convention; columns: energy model. Each panel has its own y-axis.

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_cot_net.py [--png PATH]
Output: paper/figures/fig_cot_net.pdf (Supplementary Note 10)
```
