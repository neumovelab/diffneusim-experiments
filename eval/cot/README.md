# Cost of transport across speeds (the predictive walking and running policies)

Status: **reproduced from the policies' reads** for all 108 points, and **from the records** for two of them (CPU; `check.py`).

`cot_points.py` rebuilds every plotted point from its policy's two reads (`INPUTS.toml [cot.points]`, 82 cold-started and 26
warm-started policies; the warm chains' verdicts in `[cot.chains]`):

- speed and cost of transport: the medians over the starts of the COT read (each re-derived from the starts and asserted equal to the
  stored median);
- gait class: the majority of the pooled potential / kinetic energy votes; duty and flight: medians over the starts that ran the
  whole record;
- for a chain link, fail (its rule said stop) and flag (its mean-action evaluation fell or stalled).

It is the paper's point loader (`x016_points.load`) with the arithmetic unchanged. The fits are the figure's
(`figures/fig3_cot/src/make_fig_cot_main.py`): over the unflagged points, a quadratic through the cheapest walking policy per command
(17 points) and a line through every running policy (43).

| | value |
|---|---|
| points | 108, equal to `figures/fig3_cot/src/data/cot/cot_all_points.csv` row for row |
| walking minimum | 1.6104 m/s (Results: 1.61) |
| walking-running crossing | 2.1502 m/s (Results: 2.15) |

Record level, two policies (`cot_records.py`, `INPUTS.toml [cot.records]`): for the 1.33 m/s walking policy and a 1.73 m/s running
policy, every start's read is rebuilt from its per-substep energy record (`energy_read.py`, the paper's read on the package's Millard
curves: all arrays bitwise equal to the recorded read) and its COT, speed and class from that read (`cot_existing.one_start` with
`falisse_energy.py`, `cot_runs.py`, `energy_models.py`, `gait_class.py`, all copied unchanged): the whole-stride speed and COT bitwise
equal to the policy's `cot_cell.json`, every other value within 1e-12. The Bhargava energy takes the muscles' masses from Rajagopal et
al. 2016's OpenSim model, which is third-party: `INPUTS.toml [external.rajagopal2016]` says where to get it.

```bash
python eval/cot/check.py
```
