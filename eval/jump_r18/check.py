"""Check the jump for height (R18): table.py at both ceilings against expected/table_ceiling10.json (the paper's: Supplementary
Note 11's table and the abstract's 0.536 / 0.413 m) and expected/table_ceiling1p4.json (run 2 at the scoring env's 1.4 m ceiling,
elastic 0.511 m), exactly. CPU, seconds.
  python eval/jump_r18/check.py
"""
import json
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as t:
    for c, name in ((10.0, "table_ceiling10.json"), (1.4, "table_ceiling1p4.json")):
        out = pathlib.Path(t) / name
        subprocess.run([sys.executable, str(HERE / "table.py"), str(out), "--ceiling", str(c)], check=True, stdout=subprocess.DEVNULL)
        got, exp = json.loads(out.read_text()), json.loads((HERE / "expected" / name).read_text())
        assert got == exp, f"ceiling {c}: {json.dumps(got)} differs from expected/{name}"
        print(f"ceiling {c} m: elastic max {got['elastic']['max']:.3f}, mean {got['elastic']['mean']:.3f} +- {got['elastic']['sd']:.3f}; "
              f"rigid max {got['rigid']['max']:.3f}, mean {got['rigid']['mean']:.3f} +- {got['rigid']['sd']:.3f}: as expected")
print("jump for height: every value equal")
