run | policy | actor | it | ours GPU f32 (11-11 run row) | ours CPU f64 (11-11) | ours CPU f64 (now) | MuJoCo 3.10.0 (11-11, mj_law rebuild) | MuJoCo 3.16.0 (now, source scene) | 3.16.0 MPKPE - CPU f64 (mm)
--- | --- | --- | --- | --- | --- | --- | --- | --- | ---
sapo_s42 | policy_checkpoint_iter_1500 | ema | 1500 | - | 32/32, 79.32 mm, PASS | 32/32, 79.45 mm, PASS | 32/32, 81.85 mm, fail | 32/32, 79.45 mm, PASS | +0.0000
sapo_s42 | policy_checkpoint_iter_1500 | raw | 1500 | - | 32/32, 86.63 mm, fail | 32/32, 86.63 mm, fail | 32/32, 86.63 mm, fail | 32/32, 86.63 mm, fail | +0.0000
sapo_s42 | policy_crossing_ema | ema | 690 | 32/32, 78.82 mm, PASS | 32/32, 79.18 mm, PASS | 32/32, 79.18 mm, PASS | 32/32, 76.27 mm, PASS | 32/32, 79.18 mm, PASS | +0.0000
sapo_s42 | policy_crossing_raw | raw | 720 | 32/32, 69.78 mm, PASS | 32/32, 73.99 mm, PASS | 32/32, 73.99 mm, PASS | 32/32, 68.43 mm, PASS | 32/32, 73.99 mm, PASS | +0.0000
sapo_s43 | policy_checkpoint_iter_1500 | ema | 1500 | - | 32/32, 66.95 mm, PASS | 32/32, 66.96 mm, PASS | 32/32, 66.96 mm, PASS | 32/32, 66.96 mm, PASS | -0.0000
sapo_s43 | policy_checkpoint_iter_1500 | raw | 1500 | - | 32/32, 155.20 mm, fail | 32/32, 155.20 mm, fail | 32/32, 155.20 mm, fail | 32/32, 155.20 mm, fail | +0.0000
sapo_s43 | policy_crossing_ema | ema | 810 | 32/32, 78.86 mm, PASS | 32/32, 78.87 mm, PASS | 32/32, 78.87 mm, PASS | 32/32, 78.87 mm, PASS | 32/32, 78.87 mm, PASS | +0.0000
sapo_s43 | policy_crossing_raw | raw | 650 | 32/32, 78.51 mm, PASS | 32/32, 78.71 mm, PASS | 32/32, 78.65 mm, PASS | 32/32, 78.83 mm, PASS | 32/32, 78.65 mm, PASS | +0.0000
ppo_s42 | policy_checkpoint_iter_3000 | current | 3000 | 32/32, 441.40 mm, fail | 32/32, 474.35 mm, fail | 32/32, 474.35 mm, fail | 32/32, 469.10 mm, fail | 32/32, 474.35 mm, fail | +0.0000

open loop (frame 0, crossing policies): run | policy | actor | MuJoCo end step 3.10.0 (11-11) / 3.16.0 | root m at step 50 3.10.0 / 3.16.0 | root m at step 100 3.10.0 / 3.16.0
sapo_s42 | policy_crossing_ema | ema | 134 / None | 4.05e-03 / 3.54e-15 | 6.44e-02 / 1.02e-13
sapo_s42 | policy_crossing_raw | raw | 115 / None | 1.19e-02 / 4.97e-16 | 1.52e-01 / 1.40e-15
sapo_s43 | policy_crossing_ema | ema | 245 / None | 5.78e-07 / 7.71e-16 | 1.61e-05 / 2.11e-14
sapo_s43 | policy_crossing_raw | raw | 255 / None | 6.55e-07 / 5.37e-16 | 1.92e-05 / 3.27e-15
