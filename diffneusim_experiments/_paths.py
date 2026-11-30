"""The paper package's directory: its reference data (data/), the vendored code (third_party/) and its CUDA source (bindings/) ship
inside it. The engine's files (models/, core/) are under diffneusim._paths.ROOT."""
import pathlib

LEARN_ROOT = pathlib.Path(__file__).resolve().parent
