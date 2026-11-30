"""Check the tracked jump's numbers (R7). CPU only; about a minute.

1. score_jump.py: the pelvis rise and flight time of both policies and of the reference must equal expected/rise_flight.json.
2. tendon_energy.py: every per-step value (tendon energy of the whole body, the triceps surae and the knee extensors; triceps surae
   activation) must equal expected/r7_*_energy_per_step.csv, which are the columns of the paper's figure data
   (jump_*.csv of the paper's figure sources, not shipped; copied as expected/).
3. The quoted energies: the elastic body's largest stored energy before take-off (steps before the policy's first flight, from step 1),
   whole body and triceps surae, and the triceps surae's energy left at take-off (Supplementary Note 11: stored and returned).
4. The calf fibres' peak shortening velocity from the lowest pelvis to take-off (calf_velocity.py; Supplementary Note 11): under half
   of v_max with elastic tendons, 0.78 with rigid ones.
  python eval/jump_r7/check.py
"""
import json
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
X = HERE / "expected"
with tempfile.TemporaryDirectory() as t:
    t = pathlib.Path(t)
    subprocess.run([sys.executable, str(HERE / "score_jump.py"), str(t / "jump.json")], check=True, stdout=subprocess.DEVNULL)
    got = json.loads((t / "jump.json").read_text())
    assert got == json.loads((X / "rise_flight.json").read_text()), f"rise / flight differ from the paper's: {json.dumps(got)}"
    for name, d in got.items():
        print(f"{name}: rise {d['policy']['rise_m']} m, flight {d['policy']['flight_total_s']} s; "
              f"reference rise {d['reference']['rise_m']} m, flight {d['reference']['flight_total_s']} s")
    subprocess.run([sys.executable, str(HERE / "tendon_energy.py"), str(t / "en")], check=True, stdout=subprocess.DEVNULL)
    for b in ("elastic", "rigid"):
        f = f"r7_{b}_energy_per_step.csv"
        assert (t / "en" / f).read_bytes() == (X / f).read_bytes(), f"{f}: differs from the paper's figure data"
        print(f"{f}: every value equal to the paper's figure data")
    rows = [line.split(",") for line in (t / "en" / "r7_elastic_energy_per_step.csv").read_text().splitlines()]
head, rows = rows[0], rows[1:]
takeoff = got["r7_elastic"]["policy"]["flights"][0][0]
pre = [r for r in rows if float(r[0]) < takeoff]
peak = {}
for c in ("U_whole_body_J", "U_triceps_surae_J"):
    i = head.index(c)
    r = max(pre, key=lambda r: float(r[i]))
    peak[c] = (r[i], r[0])
assert peak == {"U_whole_body_J": ("170.6976", "1.13"), "U_triceps_surae_J": ("63.0242", "1.15")}, peak
i = head.index("U_triceps_surae_J")
at_takeoff = next(r[i] for r in rows if abs(float(r[0]) - takeoff) < 1e-9)
assert at_takeoff == "1.4092", at_takeoff
print(f"elastic, before take-off at {takeoff} s: whole body {peak['U_whole_body_J'][0]} J at {peak['U_whole_body_J'][1]} s, "
      f"triceps surae {peak['U_triceps_surae_J'][0]} J at {peak['U_triceps_surae_J'][1]} s and {at_takeoff} J left at take-off "
      f"(the calf's about 63 J stored and returned)")
with tempfile.TemporaryDirectory() as t:
    out = pathlib.Path(t) / "calf.json"
    subprocess.run([sys.executable, str(HERE / "calf_velocity.py"), str(out)], check=True, stdout=subprocess.DEVNULL)
    calf = json.loads(out.read_text())
assert calf == json.loads((X / "calf_velocity.json").read_text()), calf
ve, vr = calf["r7_elastic_energy"]["peak_shortening_over_vmax_substep"], calf["r7_rigid_energy"]["peak_shortening_over_vmax_substep"]
assert ve < 0.5 and round(vr, 2) == 0.78, (ve, vr)   # Supplementary Note 11: "less than half" (elastic) and 0.78 (rigid)
print(f"calf fibres, lowest pelvis to take-off: peak shortening {ve:.3f} of v_max (elastic, less than half), {vr:.3f} (rigid)")
print("tracked jump: every value equal to the paper's")
