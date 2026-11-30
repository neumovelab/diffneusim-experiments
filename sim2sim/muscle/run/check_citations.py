"""Check r14_policy.py's citations of the diffneusim_experiments package: every cited place must still hold the cited code.

citations.json lists each citation of r14_policy.py (its source line there, the package file, the first and last cited line) with the
code text of those two lines as read when the citations were written. This script asserts, for the INSTALLED diffneusim_experiments, that each cited
first and last line has that text (stripped), and that r14_policy.py still states that line or range on its source line. A failure
means the package's lines moved (re-cite) or the code changed (re-read the formula).
  python sim2sim/muscle/run/check_citations.py
"""
import json
import pathlib
import re

import diffneusim_experiments

HERE = pathlib.Path(__file__).resolve().parent
ROOT = pathlib.Path(diffneusim_experiments.__file__).resolve().parent.parent  # the folder holding the diffneusim_experiments/ package
cites = json.loads((HERE / "citations.json").read_text(encoding="utf8"))
src = (HERE / "r14_policy.py").read_text(encoding="utf8").splitlines()
files = {}
bad = []
for c in cites:
    P = files.setdefault(c["file"], (ROOT / c["file"]).read_text(encoding="utf8").splitlines())
    for n, want in ((c["start"], c["start_text"]), (c["end"], c["end_text"])):
        got = P[n - 1].strip() if n <= len(P) else None
        if got != want:
            bad.append(f"{c['file']}:{n} (r14_policy.py:{c['source_line']}): expected {want!r}, found {got!r}")
    ref = str(c["start"]) if c["start"] == c["end"] else f"{c['start']}-{c['end']}"
    if not re.search(rf":{ref}(?!\d)", src[c["source_line"] - 1]):
        bad.append(f"r14_policy.py:{c['source_line']} no longer cites :{ref}")
assert not bad, f"{len(bad)} of {len(cites)} citations do not hold in {ROOT}:\n" + "\n".join(bad)
print(f"{len(cites)} citations of r14_policy.py hold in the installed diffneusim_experiments ({ROOT})")
