# Figures of the paper

One folder per figure of the paper (main text and Supplementary Information). Each holds `src/` (the scripts as they were when the figure was made, `paper_style.py`, and the input data at the paths the scripts read), `paper/` (the paper's figure files), `figure.json` (the jobs, the Python environment each was made with, every input with its sha256, and the external data a panel needs) and a README naming the panels and the records.

The figure scripts come from the authors' manuscript build. They are the versions that made the figures, unchanged except comments and docstrings (in the scripts and as the figures' READMEs quote them), from which the names of the manuscript's revisions, the dates and times of the authors' instructions and the commits and paths of the authors' private repositories were removed.

`check.py FIGURE` regenerates a figure and compares it with the paper's (see a figure's README for the command).

| Figure | Content | Status |
|---|---|---|
| [Fig. 1](fig1_platform/) | DiffNeuSim overview | reproduced |
| [Fig. 2](fig2_imitation/) | Individual-motion and generalist imitation learning | reproduced |
| [Fig. 3](fig3_cot/) | Task-driven predictive walking and running | reproduced |
| [Fig. 4](fig4_predictive_walking/) | Predicted walking gait | reproduced; panel(s) a, b need external data (not included) |
| [Fig. 5](fig5_tendon/) | Effects of tendon elasticity on predicted movement | reproduced; panel(s) a need external data (not included) |
| [Supplementary Fig. S1](supp_moment_arms/) | Moment arms of selected right-side muscles | reproduced; needs external data (not included) |
| [Supplementary Fig. S2](supp_g1_overlay/) | The same side-kick policy simulated by DiffNeuSim and by MuJoCo | render (image as used) |
| [Supplementary Fig. S3](supp_g1_openloop/) | Open-loop replay on the Unitree G1 | reproduced |
| [Supplementary Fig. S4](supp_sim2sim_muscle/) | The muscle-driven body simulated by DiffNeuSim and by MuJoCo | reproduced from the renders (render, image as used) |
| [Supplementary Fig. S5](supp_agent_loop/) | LLM-assisted exploration of the walking reward | reproduced |
| [Supplementary Fig. S6](supp_predictive_running/) | Task-driven predictive running | reproduced; needs external data (not included) |
| [Supplementary Fig. S7](supp_cot_net/) | Muscle cost of transport without a basal rate | reproduced |
| [Supplementary Fig. S8](supp_u_ablation/) | A tenfold smaller activation penalty raises activation but not the cost of walking | reproduced |
| [Supplementary Fig. S9](supp_tendon_walking/) | Walking with elastic and rigid tendons, every variable | reproduced; panel(s) whole figure need external data (not included) |
| [Supplementary Fig. S10](supp_jump_imitation/) | Jump imitation with elastic and rigid tendons | reproduced; needs external data (not included) |
| [Supplementary Fig. S11](supp_geyer_herr/) | Learning and simulation speed with the two muscle formulations | reproduced |
| [Supplementary Fig. S12](supp_contact_study/) | Gait on four foot-floor contacts | reproduced; needs external data (not included) |

Reproduced: every output equal to the paper's file (identical bytes, or the same page at 200 dpi). Render: body images from DiffNeuSim's or MuJoCo's renderer, shipped as used with how they were made. Supplementary Fig. S4's paper files are its full renders reduced to 2,400 px wide, which its check regenerates pixel for pixel.

The Supplementary numbers are those of the manuscript's latest supplement. The Supplementary folders are named by content, so a renumbering changes only this table and the citations.

Licences: the figure images are CC BY 4.0 (the repository's NOTICE). The body renders show the musculoskeletal models, which are under the body licences (diffneusim's NOTICE, section 2: non-commercial), and the G1 renders show the Unitree G1 (BSD 3-Clause). Fig. S2's series are trajectories of a policy tracking PBHC's side-kick, a CC BY-NC 4.0 reference motion.

External data, not included: this repository holds no third-party data, except the items listed in NOTICE, among them the four success rates that MuscleMimic's paper reports (arXiv 2603.25544, Tables 2, 3 and 6), which Fig. 2c draws and the manuscript quotes, kept with their citation (`fig2_imitation/src/data/curves_1121/musclemimic_reported_success.csv`), and the moment arms of MyoFullBody's muscle paths that Supplementary Fig. S1 compares with ours (`supp_moment_arms/src/data/moment_arms/curves_*.npz`). Figs. 4, S9 and S12 and panel 5a draw the human reference curves and the controllers' RMSE of Ton and Song (2026, bioRxiv 2026.06.09.731213); Supplementary Fig. S6 draws Fukuchi et al.'s (2017) running data; Supplementary Figs. S1 and S10 read data derived from the AMASS motion-capture clips (per-clip joint-angle ranges, a reference clip's pelvis height), which are not distributed (the AMASS licence does not allow redistribution); to redraw them, derive those files from your own copy of the clips and place them as those READMEs say (sha256 given); check.py otherwise skips those panels with a message naming the source. Fig. S2's G1 scene (mjlab's G1 tracking scene and the Unitree meshes) is needed only to render that image again. The KIT motion clips and the policy checkpoints behind the records are not needed to redraw any figure here.
