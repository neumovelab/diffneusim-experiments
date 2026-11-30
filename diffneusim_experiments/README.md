# diffneusim_experiments

The tasks, rewards and learning of the paper's experiments on the [diffneusim](https://github.com/neumovelab/diffneusim) engine: the
environments (reference-free walking and sprinting, motion imitation, the Unitree G1 tracking benchmark), their rewards, the SAPO and
PPO trainers and the evaluation protocols. The engine (models, the step, its gradients, the viewer) is the `diffneusim` package; this
package depends on it and never the reverse. It is a folder of this repository, installed with it (no release of its own):

```bash
pip install -e .                       # from the repository root: this package and diffneusim at the matching release
python -m diffneusim_experiments.run training_configs/walk/walk_x016p1_s4.toml --out runs/walk_x016p1_s4
```

A training config is one TOML file (`schema = "diffneusim-experiments/1"`); every key is listed in [config/CONFIG_REFERENCE.md](config/CONFIG_REFERENCE.md).
The C++ / CUDA of the fused reward node (bindings/rew14_ext.cu) builds against the engine's extension interface only
(`diffneusim.get_include()`). Licences: this folder's [LICENSE](LICENSE), [NOTICE](NOTICE) and [LICENSES/](LICENSES).
