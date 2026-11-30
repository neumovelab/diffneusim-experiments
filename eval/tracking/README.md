# Supplementary Tables S8 and S12: tracking accuracy

Status: **reproduced** (CPU; `check.py` gives every value of the table exactly).

| script | what it scores | inputs (`INPUTS.toml`) | output |
|---|---|---|---|
| `score_records.py` | the 14 one-clip policies and the 4 specialists: one deterministic rollout each, from frame 0 on the policy's own clip | `[tracking.oneclip]`, `[tracking.specialists]` (the runs' own scoring records) | `records.csv` |
| `score_generalist.py` | the generalist at epoch 1,080, training seeds 2 to 4, on the 108 held-out KIT clips (sampled actions, evaluation seeds 0 to 2) | `[tracking.generalist]` (the Table 2 output, its re-score with the scored poses, per-clip errors) | `generalist.csv`, `generalist_by_sampling_seed.csv`, `generalist_gates.txt` |
| `check.py` | runs both and compares with `expected/` value by value | | |

The metrics, as in the table's caption:

| column | definition |
|---|---|
| `site_err_cm` | MuscleMimic's relative site error: per step, RMS over the 16 non-pelvis sites and xyz of the pelvis-relative site position error (world axes); mean over the counted steps |
| `mpkpe_mm` | per step, the mean over all 17 sites of the Euclidean site error; mean over steps |
| `root_err_cm` | the Euclidean pelvis position error (`root_err_mm_code_cm`: the same / sqrt 3, the form MuscleMimic's code reports) |
| `joint_rmse_deg` | per step, RMS over the joint coordinates without the root (the two hip balls as rotation vectors); mean over steps |
| `completed` | under `code` (the paper's rule: site and root error 1 m, root angle 1 rad) and `table2` (MuscleMimic's: 0.5 m and 0.5 m) |

Individual motions and specialists are printed under the `code` rule; the generalist row is MuscleMimic's `table2` rule, mean and s.d.
over the three training seeds (`generalist.csv`, `seed` = `mean` and `sd_ddof1`), its "Completed" being the success rate.

The site positions come from the body's own forward kinematics and the imitation task's site placement (`../common/sites.py`); each
scorer stops unless they give the record's own pelvis-relative site distance at every step (within 1e-5 m). `score_generalist.py` also
stops unless the re-score reproduces the paper's Table 2 output exactly (every summary and all 324 per-clip rows) and the captured
poses are the ones that were scored. Both scripts are ports of the scorers that made the table, with the arithmetic unchanged.

```bash
python eval/inputs.py check
python eval/tracking/check.py
```
