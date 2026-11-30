# Step-time benchmark (Fig. 1c)

Status: **re-timed on the released engine** (GPU; `check.py`).

Fig. 1c's DiffNeuSim curves are the time per 10 ms control step (five 2 ms physics steps) of the 356-muscle body, forward and with
gradients, for each muscle law, at 512 to 8,192 parallel worlds (`figures/fig1_platform/src/data/perf_laws/step_time_both_laws.csv`).
They were timed on 2026-11-21 on one RTX 4090 at an SM clock of 2,820 MHz with the development tree's benchmark driver. `bench.py`
is that driver's muscle arm on `diffneusim.engine`, with the same calls, start states and timing protocol (`bench_core.py` is the
development timing core, verbatim but for its provenance record):

| arm | what one call is |
|---|---|
| forward (`fwd_untaped`) | one control step, untaped, as a CUDA graph replay |
| with gradients (`step_grad_a`) | one control step through `step14.Step14` and the backward of a fixed random linear functional of (q, v, l_ce, a) (seed 0), eager, as training calls it |

`fwd_taped` (the forward a gradient window records) is timed beside them, as in the recorded run. The bodies are M356C-SRC (Millard
et al.) and G356-SRC (Geyer and Herr), both on the ramped floor build `a944653edd64_mmfloor_rampsb3l_n6t12`, so the two differ in the
muscle law only. Every call starts from the same states: the first n states of the held-out corpus (`INPUTS.toml [benchmark]`), the
fibre lengths equilibrated once on each law's case. The protocol: a 1.5 s clock warm-up; per arm at least 5 calls and 1 s of warm-up;
then 6 rounds of n back-to-back calls (n sized to about 0.25 s, at most 200), round 0 dropped, the arms taking turns per round; per arm
the median over the kept rounds; per table row the median over 3 processes.

```bash
python eval/benchmark/check.py OUT_DIR
```

The check asserts that every process did the recorded run's work (the per-step contact, constraint-row and solver-iteration counters
equal `expected/work_counters.json`), then prints each row's time against the recorded one and passes when none is more than 3 %
slower. On another GPU or clock the ratio measures the hardware as well.

MuJoCo Warp's curve in Fig. 1c is its forward step of MuscleMimic's MyoFullBody, timed on a second RTX 4090 with the development tree;
it is not re-timed here.

## Re-timed on the released engine (2026-11-27)

The same RTX 4090 as the recorded run (SM clock medians 2,805 to 2,835 MHz), diffneusim 1.1.0 (wheel bc3e7f36), torch 2.11.0+cu128,
3 processes per cell: every process did the recorded work, and every row is within 1 % of Fig. 1c's data (the slowest 1.009, Geyer
with gradients at 8,192 worlds). `results/table_rtx4090_2026-11-27.csv` holds the table.

| worlds | Millard forward ms (recorded) | Millard with gradients ms (recorded) | Geyer forward ms (recorded) | Geyer with gradients ms (recorded) |
|---|---|---|---|---|
| 512 | 1.632 (1.628) | 3.106 (3.103) | 1.210 (1.204) | 2.560 (2.555) |
| 1,024 | 1.803 (1.808) | 3.628 (3.653) | 1.330 (1.332) | 3.030 (3.046) |
| 2,048 | 2.423 (2.426) | 5.789 (5.798) | 1.774 (1.769) | 4.898 (4.887) |
| 4,096 | 4.641 (4.672) | 10.945 (10.914) | 3.381 (3.383) | 9.172 (9.142) |
| 8,192 | 9.306 (9.310) | 21.578 (21.555) | 6.756 (6.722) | 18.055 (17.891) |

## The Unitree G1's step times (Results)

`expected/g1_step_times.csv` holds the G1 rows the Results quote (1.21 ms forward and 1.86 ms with gradients, against NablaEngine's
1.29 and 1.95 ms): ms per 20 ms control step (4 substeps), 4,096 worlds, one RTX 4090 at 450 W, the same 4,096 held-out states for both
engines, float32, the median over 3 processes, from the final benchmark of 2026-11-04 (DiffNeuSim timed by CUDA events, NablaEngine
0.1.0 by its own benchmark kit). A repeat on 2026-11-08 with NablaEngine 0.2.0, whose G1 build is byte-identical, on a raw monotonic
clock read NablaEngine 1.310 ms forward and 1.998 ms with gradients and DiffNeuSim 1.202 / 1.866 ms: the 11-04 kit rows read about 2 to
3 % low on that host, so the quoted ratios understate DiffNeuSim's lead slightly. These rows are records of those runs; the G1 timing
is not re-run by `check.py`.
