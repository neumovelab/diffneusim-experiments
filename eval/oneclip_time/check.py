"""Check the one-clip training times: run read_times.py and compare with the paper's.

1. Each run's read must equal the run's own recorded read (INPUTS.toml `read`, where the run has one), key by key.
2. Each clip's time, epoch and pass / not-crossed must equal the paper's data (expected/oneclip_scratch_1123.csv, the figure data
   figures/fig2_imitation/src/data/imitation_oneclip/oneclip_scratch_1123.csv): 20 clips, 14 pass.
3. The summary must equal expected/summary.json: mean 77.02 s and s.d. 28.78 s over the 14 (printed 77.0 and 28.8), the six walking
   and turning clips 79.85 s from 59.8 to 104.8 s (printed 79.9, 59.8 to 104.8).
CPU, seconds.
  python eval/oneclip_time/check.py
"""
import csv
import json
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import inputs  # noqa: E402

paper = {r["clip"]: r for r in csv.DictReader(open(HERE / "expected" / "oneclip_scratch_1123.csv"))}
with tempfile.TemporaryDirectory() as t:
    t = pathlib.Path(t)
    subprocess.run([sys.executable, str(HERE / "read_times.py"), str(t)], check=True, stdout=subprocess.DEVNULL)
    n_read = 0
    for row, e in inputs.TOML["oneclip_time"].items():
        if isinstance(e, dict) and "read" in e:
            rec = json.loads(inputs.path(e["read"]).read_text())
            rec.pop("run")
            assert json.loads((t / f"{row}.json").read_text()) == rec, f"{row}: differs from the run's recorded read"
            n_read += 1
    rows = list(csv.DictReader(open(t / "times.csv")))
    assert len(rows) == len(paper) == 20
    for r in rows:
        p = paper[r["clip"]]
        assert (r["seconds"], str(r["epoch"]), r["passed"] == "1") == (p["seconds"], p["epoch"], p["result"] == "pass"), (r, p)
    summ = json.loads((t / "summary.json").read_text())
assert summ == json.loads((HERE / "expected" / "summary.json").read_text()), summ
print(f"{n_read} runs' reads equal to their recorded reads; 20 clips' times equal to the paper's data")
print(f"{summ['n_passed']} of {summ['n_clips']} pass; mean {summ['mean_s']} s (s.d. {summ['sd_s']}), median {summ['median_s']} s; "
      f"walking and turning {summ['locomotion_mean_s']} s ({summ['locomotion_min_s']} to {summ['locomotion_max_s']})")
print("one-clip times: every value equal to the paper's")
