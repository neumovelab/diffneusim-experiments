"""Check the walking numbers: run read_walk.py on each [walk.*] entry and compare with expected/<walk>.json, value by value.

x016_1 (the kept walk): every per-record value of the cell's own read (read_w), the pooled whole strides, the cell's summary
(result.json: the speed 1.2150 m/s, cadence 116.39 steps/min, stride 1.2571 m) and the tendon-gait export's right strides (1.217 m/s,
116.91 steps/min, 1.2491 m, toe-off). r8 (the rigid-tendon walk): the export's right strides (1.2294 m/s, 102.62 steps/min, 1.4376 m).
a01_elastic (the sprint with the speed rewarded without a target, mean actions): the export's right strides (6.3029 m/s,
261.83 steps/min, 2.8887 m) and the cell's read (6.346 m/s, Fig. S7's open diamond).
Every event, count and printed (rounded) value must be equal; an unrounded float within 1e-12 of its value relative (the COM's
arithmetic differs in the last bit between torch builds: 1.4e-15 at most, measured). CPU only, but the CPU engine is a Linux library:
run in Linux (WSL on Windows) with a C++ compiler; a few minutes per walk. The CPU engine is built once per body into the package's
build cache (diffneusim.engine.cpu_lib).
  python eval/walk/check.py
"""
import json
import pathlib
import subprocess
import sys
import tempfile
if sys.version_info >= (3, 11):
    import tomllib
else:                                   # Python 3.10: the same parser, as a package (a dependency there)
    import tomli as tomllib

from diffneusim import _paths

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import inputs  # noqa: E402

BODIES = tomllib.loads((_paths.ROOT / "models" / "BODIES.toml").read_text())


def same(path, a, b):
    if isinstance(b, dict):
        assert isinstance(a, dict), path
        for k in b:
            same(f"{path}.{k}", a[k], b[k])
        return
    if isinstance(b, list):
        assert isinstance(a, list) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            same(f"{path}[{i}]", x, y)
        return
    if isinstance(b, float) and not isinstance(b, bool):
        assert isinstance(a, float) and abs(a - b) <= 1e-12 * abs(b), f"{path}: {a!r} (expected {b!r})"
        return
    assert a == b, f"{path}: {a!r} (expected {b!r})"


with tempfile.TemporaryDirectory() as t:
    for name, W in inputs.TOML["walk"].items():
        if not isinstance(W, dict):
            continue
        out = pathlib.Path(t) / f"{name}.json"
        subprocess.run([sys.executable, str(HERE / "read_walk.py"), name, str(out)], check=True, stdout=subprocess.DEVNULL)
        got, exp = json.loads(out.read_text()), json.loads((HERE / "expected" / f"{name}.json").read_text())
        if "records" in exp:
            got["records"] = [{k: r[k] for k in exp["records"][0]} for r in got["records"]]
        for k, (v, d) in exp.get("cell_printed", {}).items():   # a value the paper prints from this read (no recorded read beside it)
            assert round(got["cell"][k], d) == v, f"{name} cell {k}: {got['cell'][k]} does not print as {v}"
        same(name, {k: got[k] for k in exp if k not in ("walk", "cell_printed")}, {k: v for k, v in exp.items() if k not in ("walk", "cell_printed")})
        r9 = got["r9"]
        print(f"{name}: equal to the paper's reads; export: {r9['speed_mps_mean']} m/s, {r9['cadence_steps_per_min']} steps/min, "
              f"{r9['stride_length_m_mean']} m, toe-off {r9['toe_off_pct_mean']} %"
              + (f"; cell: {got['cell']['v_fwd_second_half']:.4f} m/s, {got['cell']['cadence_strides_spm']:.2f} steps/min, "
                 f"{got['cell']['stride_m']:.4f} m" if "cell" in exp else ""))
print("walking: every value equal to the paper's")
