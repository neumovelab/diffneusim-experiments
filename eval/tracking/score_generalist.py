"""Supplementary Table S12, generalist row: MPKPE and root error (and the site and joint errors) on the CPU, from the Table 2 re-score.

Inputs per training seed (2 / 3 / 4, epoch 1,080 EMA; INPUTS.toml [tracking.generalist]):
  table2_json      the paper's Table 2 output (MuscleMimic's Table 2 scorer, sampled actions, evaluation seeds 0 to 2)
  rescore_json     the re-score of the same checkpoint by the same scorer with one addition: it saves the q / q_ref it read
  errors_s{0,1,2}  per clip: per-step jp_* and rpos errors, mm (T, 3), nv_table2 / nv_ours
  qcap_s{0,1,2}    per clip: the q / q_ref the reward read at every recorded step
Gates (fail closed, in this order):
  G0  table2_json == rescore_json on across_seeds, every run's summary AND every seed's per-clip rows: the re-score reproduces the
      paper's Table 2 output exactly.
  G1  the capture is what was scored: mm_metrics.err_joint_pos(q, q_ref, rotvec) equals the npz's jp_rotvec within 1e-12 rad at every
      step of every clip (not bitwise across platforms: the rotation-vector step's libm differs in the last bit on a few steps).
  G2  the CPU site geometry is the scorer's: mean over 16 sites of ||rpos_sim - rpos_ref|| from the CPU FK equals the npz's mm[:, 0]
      within 1e-5 m at every valid step.
  G3  the pooled site error from the CPU FK equals the JSON's err_rpos_mean within 1e-6 m (table2 and ours), and the pooled joint
      error recomputed from the capture equals the JSON's err_jp_rotvec_mean within 1e-12 rad.
Metrics (pooled as Table 2's "mean": the mean of per-step values over all valid steps of all 108 clips):
  mpkpe_mm      mean over all 17 sites of ||p_sim - p_ref|| (MuscleMimic's absolute site error; episodes start on the reference pose,
                so their initial XY offset is 0), x 1000
  root_err_cm   the npz's mm[:, 1] = ||pelvis_sim - pelvis_ref||; root_err_mm_code_cm = the same / sqrt(3), the form their code reports
  rel_mpkpe_mm  the npz's mm[:, 0]; site_err_cm and joint_rmse_deg are repeated from the JSON (and re-derived for G3)
Valid steps: the scorer's own nv per rule (the failing step included; a non-finite final step dropped). Per training seed = the mean
over its 3 evaluation seeds; the table = mean and s.d. (ddof 1) over the 3 training seeds (rule table2).

Ported from the paper's scorer (group2_metrics.py of 2026-11-25) to package imports; the arithmetic is unchanged.
  python eval/tracking/score_generalist.py OUT_DIR [2,3,4]
"""
import csv
import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "common")]
import inputs  # noqa: E402
import mm_metrics as MM  # noqa: E402
from sites import sites  # noqa: E402

OUT = pathlib.Path(sys.argv[1]).resolve()
SEEDS = (("s2", "001c33eb3e573e9d"), ("s3", "82e171b061b18c1e"), ("s4", "5e8c5d452bb5bb02"))
if len(sys.argv) > 2:                                       # optional: a subset of the training seeds (a partial check; no table)
    SEEDS = tuple(x for x in SEEDS if x[0][1:] in sys.argv[2].split(","))
for tag, sha16 in SEEDS:
    assert inputs.TOML["tracking"]["generalist"][tag]["checkpoint_sha256"].startswith(sha16), tag
SAMPLING = (0, 1, 2)
RULES = ("table2", "ours")
LAYOUT = MM.layout_root_excluded(40, 0, ((3, 4), (24, 4), (32, 4)))


def pool(per):
    return float(np.concatenate(per).mean())


rows, gates = [], []
for tag, sha16 in SEEDS:
    G = inputs.TOML["tracking"]["generalist"][tag]
    new = json.loads(inputs.path(G["rescore_json"]).read_text())
    old = json.loads(inputs.path(G["table2_json"]).read_text())
    assert new["across_seeds"] == old["across_seeds"], f"{tag} G0 across_seeds"
    assert len(new["runs"]) == len(old["runs"]) == 3, f"{tag} G0 run count"
    for ra, rb in zip(old["runs"], new["runs"]):
        assert ra["seed"] == rb["seed"] and ra["summary"] == rb["summary"], f"{tag} G0 seed {ra['seed']} summary"
    assert new["per_clip_by_seed"] == old["per_clip_by_seed"], f"{tag} G0 per-clip rows"
    gates.append(f"{tag} G0 PASS: across_seeds, 3 summaries, {sum(len(v) for v in new['per_clip_by_seed'].values())} per-clip rows equal")
    for run_j in new["runs"]:
        seed = run_j["seed"]
        assert seed in SAMPLING
        npz = np.load(inputs.path(G[f"errors_s{seed}"]))
        cap = np.load(inputs.path(G[f"qcap_s{seed}"]))
        clips = [str(c) for c in npz["clips"]]
        assert len(clips) == 108 and set(clips) == set(new["per_clip_by_seed"][str(seed)]), f"{tag} s{seed} clip set"
        acc = {r: dict(abs=[], rpos=[], jp=[], m0=[], m1=[]) for r in RULES}
        g2max, g1n, g1ulp, g1steps, g1max = 0.0, 0, 0, 0, 0.0
        for c in clips:
            q, qr = cap[f"{c}__q"], cap[f"{c}__q_ref"]
            mm = npz[f"{c}__mm"].astype(np.float64)
            L = q.shape[0]
            assert qr.shape == q.shape == (L, 40) and mm.shape == (L, 3) and npz[f"{c}__jp_rotvec"].shape == (L,), (tag, seed, c)
            jp = MM.err_joint_pos(q, qr, LAYOUT, "rotvec")
            ref_jp = npz[f"{c}__jp_rotvec"]
            assert np.array_equal(np.isnan(jp), np.isnan(ref_jp)), f"{tag} s{seed} {c}: G1 NaN pattern"
            d1 = np.abs(jp - ref_jp)[~np.isnan(jp)]
            assert d1.size == 0 or float(d1.max()) <= 1e-12, f"{tag} s{seed} {c}: G1 the capture is not the scored q ({d1.max():.3g} rad)"
            g1n += 1
            g1ulp += int((d1 > 0).sum())
            g1steps += jp.size
            g1max = max(g1max, float(d1.max()) if d1.size else 0.0)
            nvmax = max(int(npz[f"{c}__nv_{r}"]) for r in RULES)
            P, R = sites(q[:nvmax]), sites(qr[:nvmax])
            rs, rr = MM.rel_site_pos(P), MM.rel_site_pos(R)
            g = np.abs(np.linalg.norm(rs - rr, axis=-1).mean(-1) - mm[:nvmax, 0])
            assert np.isfinite(g).all(), f"{tag} s{seed} {c}: non-finite FK inside the valid steps"
            g2max = max(g2max, float(g.max()))
            assert g2max <= 1e-5, f"{tag} s{seed} {c}: G2 the CPU site geometry is not the scorer's (max |d| {g2max:.3g} m)"
            e_rpos = MM.err_rpos(rs, rr)
            e_abs = np.linalg.norm(P - R, axis=-1).mean(-1)
            for r in RULES:
                nv = int(npz[f"{c}__nv_{r}"])
                acc[r]["abs"].append(e_abs[:nv])
                acc[r]["rpos"].append(e_rpos[:nv])
                acc[r]["jp"].append(jp[:nv])
                acc[r]["m0"].append(mm[:nv, 0])
                acc[r]["m1"].append(mm[:nv, 1])
        for r in RULES:
            S = run_j["summary"][r]
            a = acc[r]
            d_jp = abs(pool(a["jp"]) - S["err_jp_rotvec_mean"])
            assert d_jp <= 1e-12, f"{tag} s{seed} {r}: G3 joint {pool(a['jp'])!r} vs {S['err_jp_rotvec_mean']!r}"
            d_rpos = abs(pool(a["rpos"]) - S["err_rpos_mean"])
            assert d_rpos <= 1e-6, f"{tag} s{seed} {r}: G3 site error FK {pool(a['rpos'])} vs JSON {S['err_rpos_mean']}"
            assert sum(len(x) for x in a["jp"]) == S["mm_valid_steps"], f"{tag} s{seed} {r}: valid steps"
            root = pool(a["m1"])
            rows.append(dict(seed=tag, ckpt_sha256_16=sha16, sampling_seed=seed, rule=r, n_clips=S["n_clips"],
                             success=S["success"], frame_coverage=S["frame_coverage"],                 # unrounded; rounded in the table
                             site_err_cm=S["err_rpos_cm"], mpkpe_mm=1000 * pool(a["abs"]),
                             rel_mpkpe_mm=1000 * pool(a["m0"]), root_err_cm=100 * root,
                             root_err_mm_code_cm=100 * root / math.sqrt(3), joint_rmse_deg=S["err_joint_pos_deg"],
                             valid_steps=S["mm_valid_steps"], g2_fk_max_m=f"{g2max:.2e}", g3_site_fk_minus_json_m=f"{d_rpos:.2e}"))
        gates.append(f"{tag} s{seed}: G1 {g1n} clips, {g1ulp} of {g1steps} steps differ, max {g1max:.1e} rad; G2 max {g2max:.2e} m; "
                     f"G3 PASS (site FK - JSON {rows[-2]['g3_site_fk_minus_json_m']} m on table2)")
        print(gates[-1], f"| table2 MPKPE {rows[-2]['mpkpe_mm']} mm, root {rows[-2]['root_err_cm']} cm", flush=True)

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "generalist_by_sampling_seed.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
# per training seed = the mean over its 3 sampling seeds (as across_seeds); the table = mean +- sd (ddof 1) over the 3 training seeds
KEYS = ("success", "frame_coverage", "site_err_cm", "mpkpe_mm", "rel_mpkpe_mm", "root_err_cm", "root_err_mm_code_cm", "joint_rmse_deg")
summ = []
for r in RULES:
    per_t = {}
    for tag, _ in SEEDS:
        sel = [x for x in rows if x["seed"] == tag and x["rule"] == r]
        assert len(sel) == 3
        per_t[tag] = {k: float(np.mean([x[k] for x in sel])) for k in KEYS}
        summ.append(dict(rule=r, seed=tag, **{k: round(v, 4) for k, v in per_t[tag].items()}))
    summ.append(dict(rule=r, seed="mean", **{k: round(float(np.mean([per_t[t][k] for t in per_t])), 4) for k in KEYS}))
    summ.append(dict(rule=r, seed="sd_ddof1", **{k: round(float(np.std([per_t[t][k] for t in per_t], ddof=1)), 4) for k in KEYS}))
with open(OUT / "generalist.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(summ[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(summ)
(OUT / "generalist_gates.txt").write_text("\n".join(gates) + "\n", encoding="utf8", newline="\n")
for x in summ:
    print(x)
print("wrote", OUT / "generalist.csv")
