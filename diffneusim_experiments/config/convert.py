"""Convert a legacy task file ([settings] + args) to the typed config, keeping its header comment.

    python -m diffneusim_experiments.config.convert OLD.toml NEW.toml

The translator refuses a value the code's own parser would refuse (it never carries one over), so a file it refuses names the setting
and the reason. The written file loads back to the same config (asserted).
"""
import pathlib
import sys

from diffneusim_experiments.config.legacy import from_legacy, tomllib
from diffneusim_experiments.config.load import dump, load


def convert(src, dst):
    text = pathlib.Path(src).read_text(encoding="utf-8")
    header = []
    for line in text.splitlines():
        if not line.startswith("#"):
            break
        header.append(line)
    cfg = from_legacy(tomllib.loads(text), quiet=True)
    body = "\n".join(header + ["# Typed config (diffneusim-experiments/1), translated from the legacy task file by diffneusim_experiments.config.convert.", ""])
    dst = pathlib.Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes((body + dump(cfg)).encode("utf-8"))
    assert load(dst) == cfg, dst
    return cfg


if __name__ == "__main__":
    assert len(sys.argv) == 3, __doc__
    convert(sys.argv[1], sys.argv[2])
