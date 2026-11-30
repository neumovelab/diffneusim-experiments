"""Check the step-time benchmark against Fig. 1c's data: the sweep of the recorded run (both laws, 512 to 8,192 worlds, 3 processes
per cell, the two laws interleaved per world count and process, each in its own process), then the table against
figures/fig1_platform/src/data/perf_laws/step_time_both_laws.csv. A throughput check, not a bitwise one:
  - the work: every process's per-step counters (contacts, constraint rows, solver iterations) equal expected/work_counters.json,
    the recorded run's, so both timed the same work;
  - the time: per row the ratio new / recorded, printed; the check passes when every ratio is at most 1.03. The recorded run was on
    one RTX 4090 at an SM clock of 2,820 MHz; on another GPU or clock the ratios measure the hardware too.
Needs an NVIDIA GPU; about 30 minutes on an RTX 4090.
  python eval/benchmark/check.py OUT_DIR [--worlds 512,1024,2048,4096,8192] [--processes 3]
"""
import argparse
import csv
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
REC = HERE.parents[1] / "figures" / "fig1_platform" / "src" / "data" / "perf_laws" / "step_time_both_laws.csv"

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("out")
ap.add_argument("--worlds", default="512,1024,2048,4096,8192")
ap.add_argument("--processes", type=int, default=3)
a = ap.parse_args()
out = pathlib.Path(a.out)
(out / "runs").mkdir(parents=True, exist_ok=True)
worlds = [int(x) for x in a.worlds.split(",")]
for n in worlds:
    for p in range(1, a.processes + 1):
        for law in ("millard", "geyer"):
            r = out / "runs" / f"{law}_n{n}_p{p}.json"
            if not r.exists():
                subprocess.run([sys.executable, str(HERE / "bench.py"), "run", "--law", law, "--n", str(n), "--process", str(p), "--out", str(r)],
                               check=True)
subprocess.run([sys.executable, str(HERE / "bench.py"), "collect", "--runs", str(out / "runs"), "--out", str(out / "table.csv")], check=True)

work = json.loads((HERE / "expected" / "work_counters.json").read_text())
for r in sorted((out / "runs").glob("*.json")):
    x = json.loads(r.read_text())
    assert x["info"]["work"] == work[f"{x['law']}_{x['n']}"], f"{r.name}: the per-step work differs from the recorded run's"
print(f"work: every process's counters equal the recorded run's ({len(list((out / 'runs').glob('*.json')))} processes)")

rec = {(r["law"], int(r["worlds"]), r["arm"]): float(r["ms_per_env_step"]) for r in csv.DictReader(open(REC))}
worst = 0.0
print("law      arm       worlds  recorded ms  new ms  new / recorded  SM clock medians")
for r in csv.DictReader(open(out / "table.csv")):
    k = (r["law"], int(r["worlds"]), r["arm"])
    ratio = float(r["ms_per_env_step"]) / rec[k]
    worst = max(worst, ratio)
    print(f"{k[0]:8s} {k[2]:9s} {k[1]:6d}  {rec[k]:11.3f}  {float(r['ms_per_env_step']):6.3f}  {ratio:14.3f}  {r['sm_clock_medians']}")
print(f"slowest row: {worst:.3f} of the recorded time")
assert worst <= 1.03, f"a row is {100 * (worst - 1):.1f} % slower than the recorded run: a throughput regression to find"
print("step-time benchmark: every row within 3 % of Fig. 1c's data")
