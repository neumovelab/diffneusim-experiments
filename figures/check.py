"""Regenerate one figure of the paper from its folder and compare it with the paper's file.

For FIGURE (a folder here): check every input in figure.json by sha256, run each script in FIGURE/src (outputs are
written to FIGURE/), and compare each output with FIGURE/paper/: identical bytes, or for a PDF the same page drawn
(rendered at 200 dpi, every pixel equal). Render jobs (body images) are not rerun; their images are the paper's, and
the folder's README says how they were made.

External data: a few panels draw third-party data that this repository does not include (figure.json "external", with
its source; the figure's README says how to get it). A job that needs it runs only if the files are present at the
paths given and match their sha256; otherwise it is skipped with one message naming the source (exit code 3).

Each job names the matplotlib (and Python) it was made with in FIGURE/figure.json; only the jobs whose matplotlib is
the one installed are run, and the others are listed (exit code 2). The two environments:
  uv run --no-project --python 3.13 --with matplotlib==3.10.0,numpy,pillow,scipy,pymupdf python -I check.py FIGURE
  uv run --no-project --python 3.12 --with matplotlib==3.11.2,numpy,pillow,scipy,pymupdf python -I check.py FIGURE
The scripts typeset text with LaTeX (usetex): a TeX installation with latex, dvipng and the packages libertine, newtxmath, type1cm,
cm-super, underscore and oberdiek (newtxmath loads its centernot.sty) is needed; the check stops first if latex or a package is missing.
A PNG output passes when its bytes or its decoded pixels equal the paper's (encoders differ across Pillow releases). Every job runs;
the mismatches are listed at the end (exit code 1). figure.json records each job's Python and matplotlib (and, under checked_with,
the numpy and Pillow a release check passed with); the check prints its numpy and Pillow too, since a raster can differ in its last level across them or across platforms (fig5_tendon's sprint strobe by 1/255 on arm64).
"""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import importlib.metadata

import matplotlib
import numpy as np
import pymupdf

HERE = Path(__file__).resolve().parent
assert shutil.which("latex") and shutil.which("dvipng"), "the figures typeset with LaTeX: install latex and dvipng (see this docstring)"
_tex = ("libertine.sty", "newtxmath.sty", "type1cm.sty", "underscore.sty", "centernot.sty")
_found = subprocess.run(["kpsewhich", *_tex], capture_output=True, text=True).stdout.split()
assert len(_found) == len(_tex), f"TeX packages missing (found {_found}): install libertine, newtxmath, type1cm, underscore, oberdiek"
fig = HERE / sys.argv[1]
meta = json.loads((fig / "figure.json").read_text(encoding="utf8"))
external = meta.get("external", {})


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


for rel, h in meta["inputs"].items():
    assert sha(fig / "src" / rel) == h, f"input changed: {rel}"
print(f"{len(meta['inputs'])} inputs match their sha256")


def present(rel):
    p = fig / "src" / rel
    if not p.exists():
        return False
    assert sha(p) == external[rel]["sha256"], f"external file differs from the one the figure was made with: {rel}"
    return True


def same(new, ref):
    """(equal, how): identical bytes, else the decoded pixels (PNG) or the page drawn at 200 dpi (PDF)"""
    if sha(new) == sha(ref):
        return True, "identical bytes"
    if new.suffix == ".png":   # a PNG's bytes depend on the encoder's release; the image is its decoded pixels
        a, b = pymupdf.Pixmap(str(new)), pymupdf.Pixmap(str(ref))
        if (a.width, a.height, a.n) == (b.width, b.height, b.n) and a.samples == b.samples:
            return True, "same image (every decoded pixel)"
        return False, "pixels differ"
    if new.suffix != ".pdf":
        return False, "bytes differ"
    a, b = pymupdf.open(new), pymupdf.open(ref)
    assert len(a) == len(b) == 1
    ia = np.frombuffer(a[0].get_pixmap(dpi=200).samples, np.uint8)
    ib = np.frombuffer(b[0].get_pixmap(dpi=200).samples, np.uint8)
    if ia.shape == ib.shape and (ia == ib).all():
        return True, "same drawing (every pixel at 200 dpi)"
    if ia.shape != ib.shape:
        return False, "drawing differs (page size)"
    d = np.abs(ia.astype(np.int16) - ib.astype(np.int16))
    return False, f"drawing differs ({int((d > 0).sum())} pixel channels, at most {int(d.max())}/255)"


print(f"check env: Python {sys.version.split()[0]}, matplotlib {matplotlib.__version__}, numpy {np.__version__}, "
      f"Pillow {importlib.metadata.version('pillow')}")
other, missing, bad = [], [], []
for job in meta["jobs"]:
    if job.get("render"):
        for out in job["outputs"]:
            print(f"{out}: render, not rerun (sha256 {sha(fig / 'paper' / out)[:16]})")
        continue
    if job["env"]["matplotlib"] != matplotlib.__version__:
        other.append(job)
        continue
    need = [r for r in job.get("external", []) if not present(r)]
    if need:
        missing.append(job)
        srcs = sorted({external[r]["source"] for r in need})
        print(f"{', '.join(job['outputs'])}: NOT RUN; needs external data not included in this repository: "
              f"{', '.join(need)} (source: {'; '.join(srcs)}; see README.md)")
        continue
    subprocess.run([sys.executable, "-I", job["script"], *job["args"]], cwd=fig / "src", check=True,
                   stdout=subprocess.DEVNULL)
    for out in job["outputs"]:
        ok, how = same(fig / out, fig / 'paper' / out)
        print(f"{out}: {how}")
        if not ok:
            bad.append(f"{out}: {how}")
for job in other:
    print(f"{', '.join(job['outputs'])}: NOT RUN here; it was made with matplotlib {job['env']['matplotlib']} "
          f"(Python {job['env']['python']}), run check.py again in that environment")
if bad:
    print(f"DIFFERS ({len(bad)}): " + "; ".join(bad))
sys.exit(1 if bad else (3 if missing else (2 if other else 0)))
