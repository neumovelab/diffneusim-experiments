"""Write rollouts as DiffNeuSim records through DiffNeuSim's own record writer, so both simulators' rollouts are drawn by
DiffNeuSim's renderer and viewer (no MuJoCo rendering anywhere).

Each input is MuJoCo's states (run/held_out.py or run/single_clip.py --states), a DiffNeuSim scorer record (q, a and where
recorded qd, lce, with its per-step rewards `rew`; its last row is the env's auto-reset state and is dropped), or any npz of
states with q and a / activation and no `rew` (every row kept). Both are reduced to the writer's states: q (T, 40,
DiffNeuSim's fullbody layout), qd (T, 37, stored as given), lce (metres) and activation (action order), dt 0.01, and written by
diffneusim.viz.write_record on M356C-SRC, the body R14 trained on (INPUTS.toml body.body_file has the same bytes). The writer needs
qd and lce: an input without them is refused.

  python run/write_records.py OUT_DIR STATES_OR_RECORD.npz [...]     -> OUT_DIR/<input stem>.dnrec
"""
import pathlib
import sys

import numpy as np
from diffneusim.viz import write_record

BODY = "M356C-SRC"


def states_of(npz):
    z = np.load(npz)
    raw = "rew" in z.files                           # a DiffNeuSim scorer record: its last row is the auto-reset state
    n = len(z["q"]) - 1 if raw else len(z["q"])      # otherwise every row is a state after k steps
    act = z["activation"] if "activation" in z.files else z["a"]
    assert "qd" in z.files and "lce" in z.files, f"{npz}: the record writer needs qd and lce (this input has {sorted(z.files)})"
    return dict(q=z["q"][:n], qd=z["qd"][:n], lce=z["lce"][:n], activation=act[:n], dt=np.float64(0.01))


def main():
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for f in sys.argv[2:]:
        p = out / (pathlib.Path(f).stem + ".dnrec")
        write_record(BODY, states_of(f), p)
        print("wrote", p)


if __name__ == "__main__":
    main()
