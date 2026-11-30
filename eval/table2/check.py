"""Check the Table 2 numbers: re-pool every [table2] entry (repool.py) and compare the quoted values with expected.json.

repool.py itself stops unless every seed's summary and the across-seeds block equal the scorer's JSON exactly. That equality holds
bit for bit with the scorer's numpy (2.2.6): a newer numpy sums the pooled means in another order and changes their last bit, so this
check asks for that version.
  pip install numpy==2.2.6   (or: uv run --with numpy==2.2.6 python eval/table2/check.py)
  python eval/table2/check.py
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
assert np.__version__ == "2.2.6", f"numpy {np.__version__}: the scorer's pooled means are bitwise with numpy 2.2.6 (see the docstring)"
sys.path.insert(0, str(HERE))
import repool  # noqa: E402

EXP = json.loads((HERE / "expected.json").read_text())
n = 0
for name, want in EXP.items():
    a = repool.repool(name, repool.inputs.TOML["table2"][name])
    for key, fields in want.items():
        if key == "figure_success_pct":   # Fig. 2b's data (curves_1121/success_rate_checkpoints.csv), two decimals
            assert round(100 * a["table2_success"]["mean"], 2) == fields, f"{name}: {a['table2_success']['mean']} vs the figure's {fields}"
            n += 1
            continue
        for f, v in fields.items():
            assert a[key][f] == v, f"{name} {key} {f}: {a[key][f]} (expected {v})"
            n += 1 if f == "mean" else len(v)
print(f"Table 2: {n} quoted values equal to the paper's")
