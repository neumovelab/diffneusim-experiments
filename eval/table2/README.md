# MuscleMimic's Table 2 protocol: the generalist's success and errors on held-out KIT clips

Status: **reproduced from the scorer's records** (CPU; `check.py`). Rolling the policies out again needs a GPU and the KIT clips and
is not part of this check.

The scorer ran each checkpoint on the 108 held-out KIT clips, each from its first frame, with actions sampled from the policy and
evaluation seeds 0 to 2, under MuscleMimic's termination rule (`table2`: mean relative site deviation 0.5 m, root position 0.5 m, no
orientation check). It wrote a JSON (per-clip rows, per-seed summaries, the mean over evaluation seeds) and per evaluation seed an npz
with every clip's per-step errors. `repool.py` takes it from there:

1. per clip and rule, the first step at which the rule fires is recomputed from the recorded deviations and must equal the JSON's;
2. the scorer's own `summarize()`, fed the per-clip rows and the npz errors, must give every seed's summary exactly;
3. the mean and s.d. over evaluation seeds must equal the JSON's `across_seeds` exactly.

| entry (`INPUTS.toml [table2]`) | checkpoint | quoted |
|---|---|---|
| `generalist_s2`, `_s3`, `_s4` | the generalist, training seeds 2 to 4, epoch 1,080 (EMA) | success per seed and its mean and s.d. over the three seeds (Table 1, Results), site error (Table 1) |
| `r14_ep1320` | the seed-2 generalist run on to epoch 1,500 (R14, the KIT training clips), epoch 1,320 | its success when it passed MuscleMimic's (abstract, Results) |
| `r14_ep1500` | the same run at its end, epoch 1,500 | Table 1 |
| `r14_ep1080`, `_ep1200`, `_ep1260`, `_ep1440` | the same run's other scored checkpoints | Fig. 2b (its success curve) |
| `millard_s2_ep0900`, `_s3_ep0900`, `_s4_ep0840` | the generalist's seeds at their crossing | Fig. 2b |
| `geyer_s2_ep0840`, `_ep1080`, `geyer_s3_ep0840`, `_ep1080`, `geyer_s4_ep0780`, `_ep0960`, `_ep1020`, `_ep1080` | the Geyer-muscle generalist (G356-SRC) | Fig. 2b, Supplementary |

Each entry's success also equals its point in Fig. 2b's data (`curves_1121/success_rate_checkpoints.csv`, two decimals): all 20.

The equalities are bitwise with the scorer's numpy, 2.2.6; a newer numpy changes the last bit of the pooled means (summation order),
so `check.py` asks for that version:

```bash
uv run --with numpy==2.2.6 python eval/table2/check.py
```
