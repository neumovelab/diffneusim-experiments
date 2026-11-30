"""Check Supplementary Note 11's static-force reads: static_force.py on every comparison against expected.json (absolute tolerance 1e-9 on
reads of order 0.01-1; counts and names exactly; every input's sha256 through INPUTS.toml). Linux / WSL (the CPU engine is a library built
once into the package's cache); the walking and sprint comparisons read 44,280 frames, several minutes on the CPU.
  python eval/static_force/check.py [comparison ...]
The quoted numbers: the jump for height (run 2, Fig. 5c's policies) F_max-weighted mean 0.06 and triceps surae mean 0.18 (jump_r18_run2).
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOL = 1e-9


def quoted(r):
    out = {k: r[k] for k in ("n_frames", "status0_pairs", "status1_pairs", "status2_pairs", "zero_length_pairs", "dF_rms_fw", "dF_mean_fw")}
    for g in ("triceps_surae", "medial_gastrocnemius"):
        out[f"{g}.dF_rms_fw"], out[f"{g}.dF_mean_fw"] = r[g]["dF_rms_fw"], r[g]["dF_mean_fw"]
    out["worst.name"], out["worst.rms"], out["worst.mean"] = r["worst"]["name"], r["worst"]["rms"], r["worst"]["mean"]
    out["weaker.n"], out["weaker.of"] = r["weaker"]["n"], r["weaker"]["of"]
    return out


def main():
    exp = json.loads((HERE / "expected.json").read_text())["reads"]
    only = sys.argv[1:] or list(exp)
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([sys.executable, str(HERE / "static_force.py"), d, *only], check=True)
        got = json.loads((Path(d) / "static_force.json").read_text())["results"]
    bad, n = [], 0
    for key in only:
        g = quoted(got[key])
        for k, v in exp[key].items():
            n += 1
            ok = (g[k] == v) if isinstance(v, (str, int)) and not isinstance(v, (bool, float)) else abs(g[k] - v) <= TOL
            if not ok:
                bad.append(f"{key}.{k}: expected {v}, got {g[k]}")
    assert not bad, "\n".join(bad)
    print(f"{n} reads in {len(only)} comparisons equal expected.json")


if __name__ == "__main__":
    main()
