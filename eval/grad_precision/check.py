"""Check Supplementary Table S2: table.py on the recorded run against expected/a1_multistep.csv (the run's own report), every count
equal and every value within 1e-12 relative. The table's entries (strict rule, e = 1e-6): contact 1.383e-5 / 126, 2.500e-5 / 118,
6.632e-5 / 97 clean pairs of 128 at N = 1, 4, 16; air 5.769e-6, 7.818e-6, 1.678e-5, all 128 clean; no non-finite production value.
CPU, seconds.
  python eval/grad_precision/check.py
"""
import csv
import math
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent


def read(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


with tempfile.TemporaryDirectory() as t:
    out = pathlib.Path(t) / "table.csv"
    subprocess.run([sys.executable, str(HERE / "table.py"), str(out)], check=True, stdout=subprocess.DEVNULL)
    got, exp = read(out), read(HERE / "expected" / "a1_multistep.csv")
assert len(got) == len(exp), (len(got), len(exp))
for g, e in zip(got, exp):
    assert list(g) == list(e), (list(g), list(e))
    for k in e:
        a, b = g[k], e[k]
        try:
            x, y = float(a), float(b)
        except ValueError:
            assert a == b, (k, a, b)
            continue
        if "." in b or "e" in b.lower():
            assert (math.isnan(x) and math.isnan(y)) or abs(x - y) <= 1e-12 * abs(y), (g["cell"], g["N"], g["rule"], k, a, b)
        else:
            assert a == b, (g["cell"], g["N"], g["rule"], k, a, b)
for r in got:
    if r["rule"] == "strict":
        print(f"{r['cell']:7s} N = {int(r['N']):2d}: median {float(r['rel_1e6_median']):.3e}, clean {r['clean_1e6']} of {r['pairs']}, "
              f"non-finite {r['gpu_nonfinite']}")
print("Supplementary Table S2: every value equal to the recorded run's")
