# One-clip imitation from scratch: training time to completion

Status: **reproduced from the runs' records** (CPU; `check.py`). Scoring the checkpoints again needs a GPU and the clips and is not
part of this check.

Each of the 20 clips trained one policy from scratch on one RTX 4090 under a time cap. The run scored every saved checkpoint with one
deterministic rollout of the EMA actor from frame 0 (`jump_scores.json`), and the trainer logged its clock at every epoch
(`fullbody_sapo_partial.json`); both are in `INPUTS.toml [oneclip_time]`. `read_times.py` (the paper's `read_clip.py`, arithmetic
unchanged) takes from them the trainer clock of the first of three successive checkpoints that complete the clip under the paper's
rule (1 m / 1 m / 1 rad), at or before the cap, and then the paper's summary over the clips that pass.

`check.py` compares each run's read with the run's own recorded read (19 of 20 runs have one), each clip's time and epoch with the
paper's data (`figures/fig2_imitation/src/data/imitation_oneclip/oneclip_scratch_1123.csv`, copied in `expected/`), and the summary.

| | value |
|---|---|
| clips passing | 14 of 20 |
| mean (s.d.) over the 14 | 77.02 s (28.78) |
| median | 74.8 s |
| the six walking and turning clips | 79.85 s (59.8 to 104.8) |

Completion of each quoted checkpoint is also re-scored from its rollout record in `../tracking/` (completed under the paper's rule).

```bash
python eval/oneclip_time/check.py
```
