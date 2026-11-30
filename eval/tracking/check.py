"""Check Supplementary Tables S8 and S12: re-score every record and compare with the paper's values (expected/), cell by cell.

Runs score_records.py (individual motions and specialists) and score_generalist.py (the generalist row) into a temporary folder and
compares each output with expected/: every value must be equal as written (the paper's table rounds these). The geometry gates'
residuals (fk_gate_max_m, g2_fk_max_m, g3_site_fk_minus_json_m) and the gate log are printed, not compared: they are differences at
the 1e-7 m level that depend on the platform's floating point, and the scorers stop if a gate fails.
CPU only; about 3 minutes (the generalist: 9 x 108 clips).
  python eval/tracking/check.py
"""
import csv
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
DIAG = {"fk_gate_max_m", "g2_fk_max_m", "g3_site_fk_minus_json_m"}


def rows(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def same(name, new, ref):
    a, b = rows(new), rows(ref)
    assert len(a) == len(b) and list(a[0]) == list(b[0]), f"{name}: rows or columns differ"
    n = 0
    for ra, rb in zip(a, b):
        for k in rb:
            if k in DIAG:
                continue
            assert ra[k] == rb[k], f"{name}: {dict((c, rb[c]) for c in list(rb)[:4])} {k}: {ra[k]} (expected {rb[k]})"
            n += 1
    print(f"{name}: {len(a)} rows, {n} values equal to the paper's")


with tempfile.TemporaryDirectory() as t:
    t = pathlib.Path(t)
    subprocess.run([sys.executable, str(HERE / "score_records.py"), str(t / "records.csv")], check=True, stdout=subprocess.DEVNULL)
    same("records.csv (individual motions, specialists)", t / "records.csv", HERE / "expected" / "records.csv")
    subprocess.run([sys.executable, str(HERE / "score_generalist.py"), str(t)], check=True, stdout=subprocess.DEVNULL)
    same("generalist_by_sampling_seed.csv", t / "generalist_by_sampling_seed.csv", HERE / "expected" / "generalist_by_sampling_seed.csv")
    same("generalist.csv (the table row)", t / "generalist.csv", HERE / "expected" / "generalist.csv")
    print((t / "generalist_gates.txt").read_text())
print("Supplementary Tables S8 and S12: every value reproduced")
