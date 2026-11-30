# Training configs

One training config per paper run. Each is a typed config (schema diffneusim-experiments/1, every key in
diffneusim_experiments/config/CONFIG_REFERENCE.md): the settings the run set (from its recorded environment, in the package's names), its
trainer and the trainer's arguments (from the run's own cell spec or job line). Run one with

    python -m diffneusim_experiments.run training_configs/<family>/<run>.toml --out RUN_DIR [--refs CLIP_LIST] [--init CHECKPOINT] [--case CASE_DIR] [--set KEY=VALUE ...]

`--set` replaces or adds one setting (recorded in the run's task.toml); every config sets `path = "paper"`, and `--set DN_PATH=fused`
runs the fused path instead (README: Paths, short runs and bitwise reproduction).

Placeholders: {root} the diffneusim package directory, {out} the run directory, {case} the body's muscle case (default: the body's
shipped case, diffneusim/models/cases), {refs} the reference clip list (imitation), {init} the starting checkpoint (fine-tunes). Each file's first lines name the run it reproduces.

Families: walk, walk_ablation (the walking reward's ablations), cot (the cost-of-transport sweep, cold
starts), cot_chain (its warm-chain links, each started from its parent's checkpoint with --init), sprint (sprinting and capped or
effort-gated running), contact_study (the foot-floor contact study, Supplementary Note 13: the kept walk on four floors, seeds 3 to 6, and a running retrain), imitation_kit (the KIT generalists), oneclip, specialists, jump, g1 (the Unitree G1 benchmark).

## Run codes in the config headers

The first line of each config describes its run in words; the codes it also uses are the run's names in the paper's records:

| code | meaning |
|---|---|
| x016.1 | the kept reference-free walking reward (Fig. 4, the predictive table's walks) |
| R8 | the same walking reward on the rigid-tendon body |
| A01 | running with the speed rewarded without a target (Fig. S7's open diamond) |
| R5B | running with a capped speed reward (Fig. S7) |
| R5E1, R5E | R5B with the activation weight 1.0 (R5E1) or 4.9 (R5E) instead of 0.1 (Fig. S7, Supplementary Note 10) |
| R17 | the sprint with Bolt's speed reward reconstructed (abstract, Fig. 5b) |
| GCOT | running with the effort-gated speed reward (TASKWALK_EFFORT_SPEED_GATE_K), commanded to 3.0, 4.0 or 5.0 m/s |
| PCOT | a cold-started point of the cost-of-transport sweep (Fig. 3a) |
| X16W | a warm-chain link of that sweep, started from its parent's checkpoint (`cot_chain/`) |
| UA | an ablation of the walking reward (Fig. S8) |
| v9b, v9g | the KIT locomotion generalist with Millard muscles (v9b) and with Geyer and Herr's (v9g) |
| R14 | the seed-2 KIT generalist run on to epoch 1,500 (the KIT training clips; Table 2's protocol) |
| R6 | the rigid-tendon KIT generalist (the parent of R7 rigid) |
| R7 | the tracked jump-in-place fine-tune |
| R18 | the jump for height (the apex reward) |
| k356 | the 360-degree kick specialist on the 356-muscle body |
| TW1 stack | the walking trainer's speed settings: the captured window (CUDA graphs) with the reset pool |
| e5 | the critic's update on a side stream during the actor's backward (`critic_overlap`) |
| m1c | the critic compiled in place |
| a1tf32 | the imitation critic arm A1 (4 critic iterations) with TF32 |
| A1c, A1all | the G1 PPO runs: captured (A1c), captured with every speed-up (A1all) |
