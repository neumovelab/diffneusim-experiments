"""What export/ takes from DiffNeuSim: its public body-model API, nothing else.

  fuse_fixed_bodies(model_dict) -> (fused body tree, body map)   fixed bodies merged into their parents, as the engine does
  read_model(path) -> dict                                        the body file
  read_case(case_dir) -> dict of named arrays                     the muscle case (case.json + case.bin)
  read_law(path) -> dict                                          the rigid-body law the run loaded
"""
from diffneusim.model import fuse_fixed_bodies, read_case, read_law, read_model  # noqa: F401
