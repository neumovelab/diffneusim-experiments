# The jump for height (R18): the abstract's heights and Supplementary Note 11's table

Status: **reproduced from the scorer's apex curves** (CPU, seconds; `check.py`).

`table.py` reads, for each of the three runs per arm, the scorer's apex curve (`INPUTS.toml [jump_r18]`: one deterministic rollout of
every saved Polyak checkpoint, the centre-of-mass apex rise above standing over the first flight) and takes the run's best; then the
mean, the sample s.d. and the maximum over the runs, as the paper's table read did.

The pelvis ceiling. The scoring environment ends an episode when the pelvis rises above 1.4 m (the env's `HIGH_Z`; training runs with
that termination off, and the training code keeps it at 1.4 m). Of the 51 scored rollouts, one reached it: run 2's elastic best,
cut mid-rise at 0.511 m. Run 2 of each arm was scored again with the ceiling lifted to 10 m, and those are the paper's values.
`--ceiling` (1.4 or 10, default 1.4) picks run 2's scoring and is written into the result; runs 1 and 3 never reached 1.4 m and have
one scoring each.

| | ceiling 10 m (the paper) | ceiling 1.4 m |
|---|---|---|
| elastic, runs 1 / 2 / 3 | 0.482 / 0.536 / 0.495 m (mean 0.504, s.d. 0.028) | 0.482 / 0.511 / 0.495 m |
| rigid, runs 1 / 2 / 3 | 0.396 / 0.413 / 0.404 m (mean 0.404, s.d. 0.008) | the same (no rigid rollout reached the ceiling) |

The abstract's and Results' heights are the maxima: 0.536 m elastic, 0.413 m rigid (Fig. 5c draws those two policies). Each run's
best policy is named in `INPUTS.toml` (`checkpoint`, `checkpoint_sha256`); the checkpoints are not distributed with this release. The scorer's
rollouts themselves (one per saved checkpoint) were made with a development tool that is not shipped, so a new rollout is not
reproducible from this repository; the curves are its recorded output.

```bash
python eval/jump_r18/check.py                       # both ceilings against expected/
python eval/jump_r18/table.py OUT.json --ceiling 10 # the paper's table
```
