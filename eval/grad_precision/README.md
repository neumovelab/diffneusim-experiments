# Gradient precision (Supplementary Table S2)

Status: **recomputed from the recorded run** (CPU; `check.py`). The run itself used the development tree's gate stack, which does
not ship, so the table cannot be re-run from this repository; its recorded outputs can be re-read.

What the run measured: the engine's float32 production gradient over 1, 4 and 16 control steps against float64 central finite
differences of the CPU float64 law over the same rollout, on the M356C-SRC body, from 32 states with foot contact and the same
states lifted 0.5 m with no floor contact. Per state, 4 random directional pairs; finite-difference steps 1e-4 to 1e-7; a pair whose
perturbed rollout changes a contact decision or a muscle branch is kinked at that step and left out. The float64 reference ran the
body's law at its production contact-solver settings, with the fibre equilibrium solved by 40 Newton iterations at tolerance 0.

`table.py` is the run's report step, its arithmetic unchanged. It reads two recorded files (`INPUTS.toml [grad_precision]`):

| input | holds |
|---|---|
| `gpu.npz` | the production directional derivatives <J' w, delta> per cell and N, and their finiteness |
| `fd_law.npz` | the float64 central differences per step size, cell and N, and which pairs are kinked |
| `prep.npz` | the start states (q, v, warm start, l_ce, a, u per cell) and the directions; not read by the table, shipped as the run's input record |

```bash
python eval/grad_precision/check.py
```

| cell | N | median relative error (e = 1e-6) | clean pairs of 128 |
|---|---|---|---|
| contact | 1 | 1.383e-5 | 126 |
| contact | 4 | 2.500e-5 | 118 |
| contact | 16 | 6.632e-5 | 97 |
| air | 1 | 5.769e-6 | 128 |
| air | 4 | 7.818e-6 | 128 |
| air | 16 | 1.678e-5 | 128 |

No production derivative was non-finite. `expected/a1_multistep.csv` is the run's own report, with the 90th percentile, the
maximum, the best step size per pair and the finite-difference floor beside the median.
