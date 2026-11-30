"""Check the cost-of-transport figure's points and the quoted fits: run cot_points.py and compare.

1. The 108 points rebuilt from the policies' reads must equal the figure's data (expected/cot_all_points.csv, a copy of
   figures/fig3_cot/src/data/cot/cot_all_points.csv) row for row (as a set of rows; every field as written).
2. The fits: the walking quadratic's minimum 1.61 m/s and its crossing with the running line 2.15 m/s (Results), to the printed digits.
3. Record level, two policies (1.33 m/s walking, 1.73 m/s running): cot_records.py rebuilds every start's read from its energy record
   and its COT, speed and class, all equal to the recorded ones (needs the Rajagopal 2016 model, external).
CPU, seconds.
  python eval/cot/check.py
"""
import csv
import json
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
KEYS = ("training", "seed", "cmd", "v", "cot", "cls", "duty", "flight", "fail", "flag")
rows = lambda p: sorted(tuple(r[k] for k in KEYS) for r in csv.DictReader(open(p, encoding="utf8")))  # noqa: E731
with tempfile.TemporaryDirectory() as t:
    t = pathlib.Path(t)
    subprocess.run([sys.executable, str(HERE / "cot_points.py"), str(t)], check=True, stdout=subprocess.DEVNULL)
    got, exp = rows(t / "cot_points.csv"), rows(HERE / "expected" / "cot_all_points.csv")
    assert got == exp, f"{len(set(got) ^ set(exp))} rows differ from the figure's data"
    fits = json.loads((t / "fits.json").read_text())
assert (round(fits["walk_min_cot_speed"], 2), round(fits["crossing_speed"], 2)) == (1.61, 2.15), fits
print(f"{len(got)} points equal to the figure's data; fits: minimum {fits['walk_min_cot_speed']:.4f} m/s, crossing {fits['crossing_speed']:.4f} m/s "
      f"({fits['n_walk_fit']} walking, {fits['n_run_fit']} running points)")
# 3. record level, two policies (INPUTS.toml [cot.records]; needs the external Rajagopal 2016 model, [external.rajagopal2016])
with tempfile.TemporaryDirectory() as t:
    subprocess.run([sys.executable, str(HERE / "cot_records.py"), str(t)], check=True)
print("cost of transport: every value equal to the paper's")
