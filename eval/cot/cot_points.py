"""The cost-of-transport figure: every plotted policy's point (speed, COT, gait class, duty, flight, fail / flag) from its reads, and the
two fits the Results quote.

Per policy (INPUTS.toml [cot.points.<cell>]): its COT read (cot_cell.json: per start the speed and Falisse's gross COT over whole
strides; the point is the median over the starts, re-derived here from the starts and asserted equal to the stored median) and its
gait-class read (pcot_read.json: the class is the majority of the pooled E_p / E_fk votes; duty and flight the medians over the starts that
ran the whole record). Warm-started chain links also carry chain_report.py's verdicts ([cot.chains]): a link whose rule says STOP is a
fail point, a link whose mean-action evaluation fell or stalled is flagged. This is x016_points.load() of the paper's COT analysis
(2026-11-23), arithmetic unchanged, restricted to the plotted policies.
The fits are the figure's (make_fig_cot_main.py): over the unflagged points, a quadratic through the cheapest walking policy per command
and a line through every running policy; the quadratic's minimum and the first crossing of the two above it.
  python eval/cot/cot_points.py OUT_DIR
"""
import csv
import json
import pathlib
import statistics as st
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
import inputs  # noqa: E402

OUT = pathlib.Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)


def _contact(rd):
    full = [x for x in rd["records"] if x["survived"]]
    if not full:
        return None, None
    return st.median([(x["duty"]["r"] + x["duty"]["l"]) / 2 for x in full]), st.median([x["flight"] for x in full])


T = inputs.TOML["cot"]
links, reports = {}, {}
for k, e in T["chains"].items():
    if isinstance(e, dict):
        d = json.loads(inputs.path(e).read_text())
        for x in d:
            (links if k.startswith("links") else reports)[x["name"] if k.startswith("links") else x["cell"]] = x
P = []
for name, e in T["points"].items():
    c = json.loads(inputs.path(e["cot_cell"]).read_text())
    m = c["median"]
    for k in ("speed_strides", "cot_F_strides"):                              # the stored median is the median over the starts
        assert st.median([s[k] for s in c["starts"] if isinstance(s.get(k), (int, float))]) == m[k], (name, k)
    rd = json.loads(inputs.path(e["pcot_read"]).read_text())
    ev = rd["pooled"]["epefk_votes"]
    duty, flight = _contact(rd)
    p = dict(training=e["training"], seed=int(name.rsplit("_s", 1)[1]), v=m["speed_strides"], cot=m["cot_F_strides"],
             cls="run" if ev["run"] > ev["walk"] else "walk", duty=duty, flight=flight)
    if e["kind"] == "pcot":
        p.update(cmd=float(name.split("_v")[1].split("_")[0].replace("p", ".")), fail=False, flag=False)
    else:
        r = reports[name]
        p.update(cmd=links[name]["child_v"], fail="STOP" in (r["rule1"], r["rule2"]), flag=r["figure"] != "filled")
    P.append(p)
keys = ["training", "seed", "cmd", "v", "cot", "cls", "duty", "flight", "fail", "flag"]
with open(OUT / "cot_points.csv", "w", newline="", encoding="utf8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(keys)
    for p in sorted(P, key=lambda p: (p["training"], p["seed"], p["cmd"])):
        w.writerow([round(p[k], 4) if isinstance(p[k], float) else p[k] for k in keys])

# the fits, as make_fig_cot_main.py takes them from the table
ALLP = list(csv.DictReader(open(OUT / "cot_points.csv", encoding="utf8")))
ok = [r for r in ALLP if r["fail"] == "False"]
GRP = {}
for r in ok:
    if r["flag"] == "False":
        k = (r["cmd"], r["cls"])
        if k not in GRP or float(r["cot"]) < float(GRP[k]["cot"]):
            GRP[k] = r
MW = sorted((r for r in GRP.values() if r["cls"] == "walk"), key=lambda r: float(r["v"]))
MR = [r for r in ok if r["flag"] == "False" and r["cls"] == "run"]
mwv, mwc = np.array([float(r["v"]) for r in MW]), np.array([float(r["cot"]) for r in MW])
mrv, mrc = np.array([float(r["v"]) for r in MR]), np.array([float(r["cot"]) for r in MR])
qm, lm = np.polyfit(mwv, mwc, 2), np.polyfit(mrv, mrc, 1)
vmin = float(-qm[1] / (2 * qm[0]))
roots = np.roots(qm - np.r_[0.0, lm])
cross = float(min(x.real for x in roots if abs(x.imag) < 1e-12 and x.real > vmin))
fits = dict(n_points=len(ALLP), n_walk_fit=len(MW), n_run_fit=len(MR), quadratic=qm.tolist(), line=lm.tolist(), walk_min_cot_speed=vmin,
            crossing_speed=cross)
(OUT / "fits.json").write_text(json.dumps(fits, indent=1) + "\n")
print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in fits.items() if k not in ("quadratic", "line")}))
