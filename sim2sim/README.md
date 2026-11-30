# sim2sim: DiffNeuSim policies replayed in MuJoCo

Policies trained in DiffNeuSim are run unchanged in MuJoCo, and each MuJoCo rollout is scored and recorded as DiffNeuSim
scores and records its own. Rendering goes through DiffNeuSim's own viewer for both simulators.

| part | what | paper |
|---|---|---|
| `muscle/` | the 356-muscle body (M356C-SRC): the KIT generalist R14 on 108 held-out clips and 30 single-clip policies, in mujoco-neumove 3.16.0+neumove1.0 (compliant-tendon Millard muscles) | text and video |
| `g1/` | the Unitree G1 side kick (R-G1): DiffNeuSim's policies in MuJoCo 3.16, closed and open loop | Table S4, Supplementary Note 6 |

Each part has its own README with its inputs (by role and sha256), its commands and its results.
