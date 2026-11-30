"""One-clip imitation from scratch: each clip's training time to completion, from the run's own records, and the paper's summary.

Per run (INPUTS.toml [oneclip_time.<row>]): the scorer's rows (jump_scores.json: one deterministic rollout of the Polyak (EMA) actor
from frame 0 per saved checkpoint) and the trainer's clock (fullbody_sapo_partial.json: wall_s per logged epoch, time since training
began, checkpoint saves included). A checkpoint COMPLETES the clip when the paper's rule (1 m mean site / 1 m root / 1 rad root angle,
MuscleMimic's termination) never fires and no physical end occurs before the clip's end (code_failed false). The time T is the trainer
clock of the FIRST of three successive scored checkpoints that all complete, among the checkpoints at or before the clip's cap; none =
not crossed by the cap. Also: the first single completion and the final checkpoint.

The per-run read is read_clip.py of the paper's one-clip study (2026-11-23), with the arithmetic unchanged; the summary is the paper's
(qa_20261123.py, section oneclip): the passing clips' mean, s.d. (ddof 1), median and range, and the locomotion clips'.
  python eval/oneclip_time/read_times.py OUT_DIR
"""
import csv
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
import inputs  # noqa: E402

OUT = pathlib.Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)


def read_clip(scores, clock, cap):
    """read_clip.py's read, from the two JSON files"""
    part = json.loads(clock.read_text())
    wall = {int(r["epoch"]): float(r["wall_s"]) for r in part["log"]}
    rows = json.loads(scores.read_text())
    assert rows, scores
    eps = [int(r["epoch"]) for r in rows]
    assert eps == sorted(eps) and len(set(eps)) == len(eps), f"checkpoints not in epoch order: {eps}"
    tab = []
    for r in rows:
        e = int(r["epoch"])
        done = not r["code_failed"]
        tab.append(dict(epoch=e, wall_s=round(wall[e], 3) if e in wall else None, complete=done, code_norm_return=r["code_norm_return"],
                        code_fail_step=r["code_fail_step"], steps_run=r["steps_run"], frames=r["frames"],
                        own_failed=r["own_failed"], table2_failed=r["table2_failed"], table2_norm_return=r["table2_norm_return"]))
    unlogged = [t["epoch"] for t in tab if t["wall_s"] is None]
    # a checkpoint without a logged trainer clock can only be the trainer's STOP save after the cap; any other is an error
    assert all(e == tab[-1]["epoch"] for e in unlogged), f"unlogged checkpoints other than the last: {unlogged}"
    inside = [t for t in tab if t["wall_s"] is not None and t["wall_s"] <= cap]
    first3 = next((inside[i] for i in range(len(inside) - 2) if all(inside[i + j]["complete"] for j in range(3))), None)
    first1 = next((t for t in inside if t["complete"]), None)
    return dict(cap_s=cap, n_scored=len(tab), n_inside_cap=len(inside), unlogged_epochs=unlogged,
                T_primary_s=first3["wall_s"] if first3 else None, T_primary_epoch=first3["epoch"] if first3 else None,
                first_single_s=first1["wall_s"] if first1 else None, final=tab[-1], rows=tab)


summary = []
for row, e in inputs.TOML["oneclip_time"].items():
    if not isinstance(e, dict):
        continue
    r = read_clip(inputs.path(e["scores"]), inputs.path(e["clock"]), e["cap_s"])
    (OUT / f"{row}.json").write_text(json.dumps(r, indent=1) + "\n")
    summary.append(dict(row=row, clip=e["clip"], category=e["category"], cap_s=e["cap_s"],
                        seconds="" if r["T_primary_s"] is None else f"{r['T_primary_s']:.1f}",
                        epoch="" if r["T_primary_epoch"] is None else r["T_primary_epoch"], passed=int(r["T_primary_s"] is not None)))
    print(f"{row}: {'T %.1f s (ep %d)' % (r['T_primary_s'], r['T_primary_epoch']) if r['T_primary_s'] else 'not crossed'}", flush=True)
with open(OUT / "times.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(summary[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(summary)
ok = [s for s in summary if s["passed"]]
t = np.array([float(s["seconds"]) for s in ok])
loc = np.array([float(s["seconds"]) for s in ok if s["category"] == "locomotion"])
agg = dict(n_clips=len(summary), n_passed=len(ok), mean_s=round(float(t.mean()), 2), sd_s=round(float(t.std(ddof=1)), 2),
           median_s=round(float(np.median(t)), 2), min_s=float(t.min()), max_s=float(t.max()), locomotion_n=len(loc),
           locomotion_mean_s=round(float(loc.mean()), 2), locomotion_min_s=float(loc.min()), locomotion_max_s=float(loc.max()))
(OUT / "summary.json").write_text(json.dumps(agg, indent=1) + "\n")
print(json.dumps(agg))
