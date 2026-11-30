"""Record-level check of the cost-of-transport read for the policies in INPUTS.toml [cot.records]: from each start's per-substep muscle
record to the per-start COT and speed that the policy's point (cot_points.py) takes its median over.

Per start: energy_read.py (the paper's read, on the package's Millard curves) rebuilds the window's per-substep fibre force, length and
velocity from the energy record; its arrays must equal the recorded read's (the `_read.npz` beside the record). Then cot_existing.one_start
(unchanged) gives the start's COT variants, speed and gait class, with the whole-stride integration over the record's right-foot strikes
(pcot_read.npz). Every value must equal the start's row in the policy's cot_cell.json: the whole-stride speed and COT (the
plotted pair) bitwise, the other floats within 1e-12 relative (a few differ in the last bit between platforms' libm), the class exactly.
The Bhargava energy uses the muscle masses of Rajagopal et al. 2016's OpenSim model, which is third-party and not shipped: INPUTS.toml
[external.rajagopal2016] gives where to get it and its sha256.
  python eval/cot/cot_records.py OUT_DIR
"""
import json
import pathlib
import subprocess
import sys
if sys.version_info >= (3, 11):
    import tomllib
else:                                   # Python 3.10: the same parser, as a package (a dependency there)
    import tomli as tomllib

import numpy as np
from diffneusim import _paths
from diffneusim.model import body_path

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import inputs  # noqa: E402
import cot_existing as CE  # noqa: E402

OUT = pathlib.Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
BODIES = tomllib.loads((_paths.ROOT / "models" / "BODIES.toml").read_text())
osim = inputs.path(inputs.TOML["external"]["rajagopal2016"])
report = {}
for cell, e in inputs.TOML["cot"]["records"].items():
    if not isinstance(e, dict):
        continue
    body = e["body"]
    src = body_path(body)
    case = str(_paths.ROOT / "models" / BODIES[body]["case"])
    model, r16 = CE.load_model_tables(str(src), str(osim))
    table_csv, table_json = inputs.path(e["muscles_csv"]), inputs.path(e["muscles_json"])
    import csv
    table = {r["muscle"]: r for r in csv.DictReader(open(table_csv, encoding="utf8"))}
    body_mass = float(json.load(open(table_json))["body_mass_kg"])
    strides = np.load(inputs.path(e["strides"]))
    recorded = {s["start"]: s for s in json.loads(inputs.path(inputs.TOML["cot"]["points"][cell]["cot_cell"]).read_text())["starts"]}
    rows = []
    for k in sorted(x for x in e if x.startswith("start")):
        S = e[k]
        en, rd = inputs.path(S["energy"]), inputs.path(S["read"])
        stem = pathlib.Path(S["read"]["path"]).name[:-len("_read.npz")]
        if True:   # the read's files stay in OUT_DIR/work/ (one_start keeps them open; a temporary folder could not be removed on Windows)
            (OUT / "work" / cell).mkdir(parents=True, exist_ok=True)
            mine = OUT / "work" / cell / stem
            subprocess.run([sys.executable, str(HERE / "energy_read.py"), str(en), str(src), case, str(mine)], check=True, stdout=subprocess.DEVNULL)
            a, b = np.load(str(mine) + ".npz"), np.load(rd)
            assert sorted(a.files) == sorted(b.files), (cell, k, sorted(set(a.files) ^ set(b.files)))
            diff = {f: float(np.nanmax(np.abs(a[f].astype(np.float64) - b[f].astype(np.float64)))) if a[f].dtype.kind == "f" and a[f].size else
                    (0.0 if np.array_equal(a[f], b[f]) else float("inf")) for f in a.files}
            assert all(v == 0.0 for v in diff.values()), f"{cell} {k}: the read differs from the recorded read: {diff}"
            hs = strides[f"{stem}__hs_r"]
            r = CE.one_start(str(mine) + ".npz", str(en), model, r16, table, body_mass, strikes=hs)
        r["start"] = pathlib.Path(S["read"]["path"]).name
        want = recorded[r["start"]]
        r = json.loads(json.dumps(r, default=float))
        bad, nbit, nfl = {}, 0, 0
        for f in want:   # floats within 1e-12 relative (a few differ in the last bit between platforms' libm), the rest exactly
            x, y = r.get(f), want[f]
            if isinstance(y, float) and isinstance(x, float):
                nfl += 1
                nbit += x == y
                if abs(x - y) > 1e-12 * abs(y):
                    bad[f] = (x, y)
            elif x != y:
                bad[f] = (x, y)
        assert not bad, f"{cell} {k}: differs from cot_cell.json: {bad}"
        assert (r["speed_strides"], r["cot_F_strides"]) == (want["speed_strides"], want["cot_F_strides"]), (cell, k)   # the plotted pair: bitwise
        rows.append(dict(start=r["start"], speed_strides=r["speed_strides"], cot_F_strides=r["cot_F_strides"], cls=r["cls"]))
        print(f"{cell} {r['start']}: read equal; {nbit} of {nfl} floats bitwise, the rest within 1e-12; speed {r['speed_strides']:.4f} m/s, COT_F {r['cot_F_strides']:.4f}, class {r['cls']}", flush=True)
    report[cell] = rows
(OUT / "cot_records.json").write_text(json.dumps(report, indent=1) + "\n")
print("cost of transport, record level: every start's read and COT equal to the recorded ones")
