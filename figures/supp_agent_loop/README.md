# Supplementary Fig. S5: LLM-assisted exploration of the walking reward

Source: the paper's working repository, where the author's manuscript takes this file from, byte-identical.

| Panel | Script (in `src/`) | Paper file (in `paper/`) |
|---|---|---|
| whole figure | `make_fig_agentloop.py` | `fig_agentloop.pdf` |

## Check

From `figures/`, in the environment the figure was made with:

```bash
uv run --no-project --python 3.12 --with matplotlib==3.11.2,numpy,pillow,scipy,pymupdf python -I check.py supp_agent_loop
```

`check.py` verifies every input by sha256, runs the scripts in `src/` (they write next to this README) and compares each output with `paper/`: identical bytes, or for a PDF every pixel of the page at 200 dpi. The scripts typeset with LaTeX (usetex; libertine and newtxmath). Checked on 2026-11-29: every output equal to the paper's.

## Inputs (in `src/`)

| File | sha256 |
|---|---|
| `data/agentloop/walk_loop_runs.csv` | `0ebbaec890529376e0d19356bb98fbd4c26bc2bc02cf5237832c2caeaae22ea6` |

## What each script says about its data

The scripts' own docstrings, as they were when the figure was made:

### `make_fig_agentloop.py`

```text
Fig. agentloop: the agent-assisted tuning loop of the walking reward weights.

Data: data/agentloop/walk_loop_runs.csv, one row per evaluated run of the two walking loops (loop1 and loop2, run in
parallel, 2026-11-20 17:21 to 2026-11-21 04:17 EST), extracted from the loops' history files. Each run trains one
policy from scratch (512 environments, 64-step windows, 2,000 epochs) and scores its averaged policy from eight starts.
score_J4 is the loop's score: the mean over knee flexion at 40 % of the stride, ankle angle at 40 %, peak push-off and
knee flexion at heel strike of |model - human mean| / human SD, against treadmill walking at 1.3 m/s (Fukuchi 2018).
A run passes the walking check when all eight starts walk 10 s within 1.2 to 1.4 m/s.

(a) Score of every candidate against its loop round (each loop's rounds numbered in the order they were scored), with
the range of the seven baseline seeds. (b) Cadence against the root mean square difference of the hip, knee and ankle
angles from the human means (joint_rms_deg).

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_agentloop.py
Output: paper/figures/fig_agentloop.pdf
```
