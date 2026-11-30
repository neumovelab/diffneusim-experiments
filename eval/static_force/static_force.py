"""Static force of the two tendon versions of the plain -SRC twins at each movement's own recorded poses (Supplementary Note 11).
The read of the paper's static analysis, ported with its arithmetic unchanged from the earlier Geyer-law read (static_rigid.py,
from_c/mus14_capi.cpp's mus_static_probe / mus_rigid2_static_p) from the Geyer law to the Millard law of the -SRC
bodies. That library predates the Millard law (11-17), so it cannot run these bodies; the read's arithmetic is kept:

  l_mtu       the stage's path length at q, from the package's CPU engine (k_mus_equil's muscle_path) through a probe copy of
              the elastic case with every muscle rigid, l_slack 0, pen_h 0 and no lower bound (its l_ce is then l_mtu exactly);
              checked against the l_mtu channel of the walking records and against the rigid twin's library and case
  compliant   mus_static_probe: per pose and muscle at A = 1 and v0 = 0 (l_ce_prev = l_ce), the bisection on the law's residual
              over [1e-6 l_opt, l_mtu], status 0 bracketed and bisected (300 halvings or until the midpoint stops moving),
              1 R(1e-6 l_opt) <= 0 (no equilibrium with the tendon in tension), 2 R(l_mtu) >= 0; F = F_max f_T at the root. The
              residual is muscle.h millard_eval's at v0 = 0: R = f_T((l_mtu - l_ce cos phi) / l_s) - cos phi (A f_L f_V(0) + f_PE)
              (Geyer's geyer_residual in the original); the root is checked to be a fixed point of the engine's own fibre solve
  rigid twin  mus_rigid2_static with the plain parameters (static_rigid.py's "plain" arm): the twin's rigid law at v0 = 0, here
              muscle.h millard_rigid: l_ce = sqrt((l_mtu - l_s)^2 + pen_h^2) clamped at lce_min, F = max(0, F_max cos phi
              (A f_L f_V(0) + f_PE)), 0 on the clamp; checked against the rigid twin's own engine (k_mus_equil, closed form)
  source-rigid muscles (rigid in the elastic body too) run the same rigid law in both bodies (the original: their own reference)
  read        static_rigid.py's read(): dF = (F_rigid - F_compliant) / F_max on the status-0 pairs; per muscle rms and mean;
              dF_rms_fw = sum_m w_m rms_m / sum_m w_m over the muscles with pairs, w = F_max / sum F_max (the README's
              "F_max-weighted dF rms"); the signed mean the same way; zero-length pairs: the rigid fibre on its lower bound
Asked for, beyond the original read: the triceps surae (gaslat, gasmed, soleus, both sides) and the medial gastrocnemius alone
with the same weighting; the worst muscle (largest rms); the share of the compliant-law muscles with a negative mean (rigid weaker).
Poses: each movement's recorded frames, both arms pooled (every frame once); the standing keyframe (the model's _qk.txt).
The CPU engine (a Linux library) comes from the engine's cached builder (diffneusim.engine.cpu_lib, the Millard flag, without
-ftrivial-auto-var-init as the paper's reads were built), so it runs on Linux (WSL on Windows) with a C++ compiler; the records come
from INPUTS.toml ([walk], [jump], [static_force]).
  python eval/static_force/static_force.py OUT_DIR [comparison ...]
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from diffneusim import _paths
from diffneusim.engine import cpu_lib
from diffneusim.engine import x14cpu as X
from diffneusim.model import body_path
from diffneusim.viz.dnrec_io import load_dnrec
from diffneusim_experiments.rl import millard_curves_torch as M

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import inputs  # noqa: E402

if sys.version_info >= (3, 11):
    import tomllib
else:                                   # Python 3.10: the same parser, as a package (a dependency there)
    import tomli as tomllib
BODIES = tomllib.loads((_paths.ROOT / "models" / "BODIES.toml").read_text())
A1 = 1.0
GEYER_ONLY = {"C", "K", "N", "W", "eref", "pe_eps"}   # Geyer 2010 arrays (case_tables.VALS); muscle.h's MillardPar reads none of them
T64 = torch.float64


def walk(name):
    """the walk's eight evaluation records, as INPUTS.toml [walk.<name>] start0 to start7"""
    W = inputs.TOML["walk"][name]
    return [("walk", name, k) for k in sorted(k for k in W if k.startswith("start"))]


COMPARISONS = {
    "walk_r8": dict(fam="M290", elastic=walk("x016_1"), rigid=walk("r8"),
                    what="walking: the kept elastic policy (x016_1, seed 4) and R8 (rigid, seed 4), 8 starts x 10 s each, EMA epoch 2,000"),
    "sprint_r17": dict(fam="M290", elastic=walk("r17_s1_mean") + walk("r17_s2_mean"), rigid=walk("r17rigid_s1_mean") + walk("r17rigid_s2_mean"),
                       what="sprint R17 / R17-RIGID, seeds 1 and 2, mean-action records, 8 starts each"),
    "jump_r7": dict(fam="M356", elastic=[("jump", "r7_elastic")], rigid=[("jump", "r7_rigid")],
                    what="the tracked jump R7, epoch 1,050 EMA records"),
    "jump_r18": dict(fam="M356", elastic=[("static_force", "r18_run1_elastic")], rigid=[("static_force", "r18_run1_rigid")],
                     what="the height jump R18, run 1's best checkpoints (elastic actor epoch 311, rigid 256)"),
    "jump_r18_run2": dict(fam="M356", elastic=[("static_force", "r18_run2_elastic")], rigid=[("static_force", "r18_run2_rigid")],
                          what="the height jump R18, run 2's best checkpoints (elastic actor epoch 352, rigid 202; Fig. 5c), score records "
                               "with the 1.4 m pelvis ceiling lifted"),
    "stand_m290": dict(fam="M290", stand=True, what="the standing keyframe (the model's _qk.txt), M290"),
    "stand_m356": dict(fam="M356", stand=True, what="the standing keyframe (the model's _qk.txt), M356"),
}


class Family:
    def __init__(self, fam):
        bc, br = BODIES[f"{fam}C-SRC"], BODIES[f"{fam}R-SRC"]
        case_c, case_r = str(_paths.ROOT / "models" / bc["case"]), str(_paths.ROOT / "models" / br["case"])
        KG = M._kg()
        Cc, Cr = KG.load_case(case_c), KG.load_case(case_r)
        diff = {k for k in set(Cc) | set(Cr) if k not in Cc or k not in Cr or np.shape(Cc[k]) != np.shape(Cr[k]) or not np.array_equal(Cc[k], Cr[k])}
        assert diff == GEYER_ONLY | {"rigid"}, f"{fam}: the twins differ in {sorted(diff)}"
        assert (Cr["rigid"] == 1).all()
        self.Cc = Cc
        self.src_rigid = Cc["rigid"].astype(bool)
        self.names = [m["name"] for m in json.load(open(body_path(f"{fam}C-SRC")))["muscles"]]
        assert self.names == [m["name"] for m in json.load(open(body_path(f"{fam}R-SRC")))["muscles"]]
        self.nm = len(self.names)
        self.p_c = M.case_table(case_c, self.names, "cpu", T64)
        self.p_r = M.case_table(case_r, self.names, "cpu", T64)
        self.tfl = M._curve_view(Cc, 4 * Cc["mset"].astype(np.int64) + M.K_TFL, "cpu", T64)
        col = lambda k: torch.as_tensor(np.asarray(Cc[k], np.float64))[:, None]   # noqa: E731
        self.lopt, self.ls, self.fmax, self.lce_min = col("lopt"), col("lslack"), col("fmax"), col("lce_min")
        lib = lambda b: cpu_lib.build(b["tag"], ["-DD16_X14_MILLARD"], no_varinit=True)   # noqa: E731
        self.E_c = X.X14Cpu(lib(bc), case_c, 1)
        self.E_r = X.X14Cpu(lib(br), case_r, 1)
        self.P_c = self._probe(lib(bc), case_c)
        self.P_r = self._probe(lib(br), case_r)
        qk = [np.array((_paths.ROOT / "models" / f"{Path(b['model']).stem}_qk.txt").read_text().split(), np.float64) for b in (bc, br)]
        assert np.array_equal(qk[0], qk[1]) and qk[0].shape[0] == self.E_c.nq
        self.qk = qk[0]

    @staticmethod
    def _probe(lib, case):
        """the engine's path length at q: k_mus_equil on the case with every muscle rigid, l_slack 0, pen_h 0, lce_min -inf (l_ce = l_mtu)"""
        C = M._kg().load_case(case)
        C["rigid"] = np.ones_like(C["rigid"]); C["lslack"] = np.zeros_like(C["lslack"])
        C["pen_h"] = np.zeros_like(C["pen_h"]); C["lce_min"] = np.full_like(C["lce_min"], -1e30)
        orig = X.KG.load_case
        X.KG.load_case = lambda _c: C
        try:
            return X.X14Cpu(lib, case, 1)
        finally:
            X.KG.load_case = orig

    def l_mtu(self, q):
        z, a = np.zeros((q.shape[0], self.nm)), np.ones((q.shape[0], self.nm))
        lc, lr = self.P_c.equil(q, z, a, outer=1), self.P_r.equil(q, z, a, outer=1)
        assert np.array_equal(lc, lr), f"the twins' paths differ: max {np.abs(lc - lr).max()}"
        return lc

    def fibre(self, y, p, A):
        """F_max cos(phi) (A f_L f_V(0) + f_PE) at l_ce = y (nm, n), v0 = 0 (mtu_forces's fibre side; its rigid branch for p_r)"""
        F, _ = M.mtu_forces(y, torch.zeros_like(y), torch.full_like(y, A), p)
        return F

    def residual(self, y, l, A):
        """millard_eval's R at v0 = 0, normalised by F_max: f_T(l_T / l_s) - cos(phi) (A f_L f_V(0) + f_PE)"""
        cphi = M.cos_pennation(y, self.p_c)
        fT = M.curve((l - y * cphi) / self.ls, self.tfl, self.p_c["knots"])
        fib = M.curve(y / self.lopt, self.p_c["afl"], self.p_c["knots"]) * A * M.curve(torch.zeros_like(y), self.p_c["fv"], self.p_c["knots"]) \
            + M.curve(self.p_c["pfl_a"] * (y / self.lopt) + self.p_c["pfl_b"], self.p_c["pfl"], self.p_c["knots"])
        return fT - cphi * fib, fT

    def compliant(self, l, A):
        """mus_static_probe's bisection, vectorised: (l_ce, F, status, g1) for l (nm, n)"""
        lo = (1e-6 * self.lopt).expand_as(l).clone()
        hi = l.clone()
        st = torch.zeros_like(l, dtype=torch.int32)
        st = torch.where(~(self.residual(hi, l, A)[0] < 0), 2, st)
        st = torch.where((st == 0) & ~(self.residual(lo, l, A)[0] > 0), 1, st)
        live = (st == 0) & (hi - lo > 0)
        for _ in range(300):
            mid = 0.5 * (lo + hi)
            live = live & (mid > lo) & (mid < hi)
            if not bool(live.any()):
                break
            up = self.residual(mid, l, A)[0] > 0
            lo = torch.where(live & up, mid, lo)
            hi = torch.where(live & ~up, mid, hi)
        x = 0.5 * (lo + hi)
        R, fT = self.residual(x, l, A)
        F = self.fmax * fT
        g1 = float((R.abs()[st == 0]).max()) if bool((st == 0).any()) else 0.0
        return x, F, st, g1

    def rigid_lce(self, l, p):
        """millard_rigid's geometric fibre: sqrt((l_mtu - l_s)^2 + pen_h^2) (or l_mtu - l_s unpennated), clamped at lce_min"""
        lt = l - self.ls
        h = p["pen_h"]
        y = torch.where(h > 0, torch.sqrt(lt * lt + h * h), lt)
        return torch.where(y > self.lce_min, y, self.lce_min.expand_as(y))

    def frames(self, q):
        """per frame and muscle: dF = (F_rigid - F_compliant) / F_max, the status, the rigid twin's clamp, and the checks"""
        l_np = self.l_mtu(q)
        l = torch.as_tensor(l_np.T.copy())
        # rigid twin
        yr = self.rigid_lce(l, self.p_r)
        Fr = self.fibre(yr, self.p_r, A1)
        yr_eng = self.E_r.equil(q, yr.numpy().T.copy(), np.full((q.shape[0], self.nm), A1), outer=1)
        chk_rigid = float(np.abs(yr_eng - yr.numpy().T).max())
        assert chk_rigid < 1e-12, chk_rigid
        # elastic body: compliant muscles by the probe's bisection, source-rigid muscles by their (rigid) law
        x, Fc, st, g1 = self.compliant(l, A1)
        src = torch.as_tensor(self.src_rigid)[:, None]
        yc = torch.where(src, yr, x)
        Fc = torch.where(src, Fr, Fc)
        st = torch.where(src, 0, st)
        # the root is the engine's own equilibrium: one round of its fibre solve from the root (projected onto [lce_min, inf), Millard
        # Eq. 7) lands on the same tendon force. Where the bisection's root lies below lce_min (forearm muscles with a slack tendon) the
        # engine moves the fibre to its bound; both forces are 0 there, so the check is on the force
        yc_np = yc.numpy().T.copy()
        ye = torch.as_tensor(self.E_c.equil(q, yc_np, np.full_like(yc_np, A1), outer=1).T.copy())
        Fe = self.residual(ye, l, A1)[1].numpy().T
        ok = (st.numpy().T == 0) & ~self.src_rigid[None]
        chk_engine = float(np.abs(Fe - (Fc / self.fmax).numpy().T)[ok].max(initial=0.0))
        dF = ((Fr - Fc) / self.fmax).numpy().T
        clamp = (yr <= self.lce_min).numpy().T
        return dF, st.numpy().T, clamp, dict(g1_residual_max=g1, rigid_lce_vs_engine=chk_rigid, root_force_vs_engine_over_fmax=chk_engine), l_np


def load_q(p, nq):
    p = Path(p)
    if p.suffix == ".npz":
        return np.asarray(np.load(p)["q"], np.float64), None
    c = load_dnrec(str(p))
    q = np.asarray(c["channels"]["qpos"], np.float64)
    assert q.shape[1] == nq
    A = np.asarray(c["channels"]["activation"], np.float64)
    return q, A.reshape(A.shape[0], -1, 4)[:, :, 2]               # [A, rad_vol, l_mtu, l_ce] per muscle


def read(fam, dF, st):
    """static_rigid.py's read() at A = 1 on the status-0 pairs, plus the asked groups"""
    nm, names = fam.nm, fam.names
    fm = fam.Cc["fmax"].astype(np.float64)
    w = fm / fm.sum()
    ok = st == 0
    nan = float("nan")
    per = []
    for m in range(nm):
        x = dF[ok[:, m], m]
        per.append(dict(n=int(x.size), rms=float(np.sqrt((x * x).mean())) if x.size else nan, mean=float(x.mean()) if x.size else nan,
                        absmax=float(np.abs(x).max()) if x.size else nan))

    def fw(ix, k):
        v = [(w[m], per[m][k]) for m in ix if np.isfinite(per[m][k])]
        return float(sum(a * b for a, b in v) / sum(a for a, _ in v))
    allm = range(nm)
    ts = [names.index(f"{m}_{s}") for s in "rl" for m in ("gaslat", "gasmed", "soleus")]
    mg = [names.index(f"gasmed_{s}") for s in "rl"]
    comp = [m for m in allm if not fam.src_rigid[m] and per[m]["n"]]
    k = int(np.nanargmax([p["rms"] for p in per]))
    grp = lambda ix: dict(dF_rms_fw=fw(ix, "rms"), dF_mean_fw=fw(ix, "mean"), muscles={names[m]: per[m] for m in ix})   # noqa: E731
    return dict(n_frames=int(dF.shape[0]), n_muscles=nm, n_source_rigid=int(fam.src_rigid.sum()),
                status1_pairs=int((st == 1).sum()), status2_pairs=int((st == 2).sum()), status0_pairs=int(ok.sum()),
                dF_rms_fw=fw(allm, "rms"), dF_mean_fw=fw(allm, "mean"),
                triceps_surae=grp(ts), medial_gastrocnemius=grp(mg),
                worst=dict(name=names[k], **per[k]),
                weaker=dict(n=int(sum(per[m]["mean"] < 0 for m in comp)), of=len(comp), share=float(np.mean([per[m]["mean"] < 0 for m in comp]))),
                dF_absmax=float(np.nanmax([p["absmax"] for p in per]))), per


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    only = sys.argv[2:]
    fams, res, files = {}, {}, {}
    for key, c in COMPARISONS.items():
        if only and key not in only:
            continue
        if c["fam"] not in fams:
            fams[c["fam"]] = Family(c["fam"])
        fam = fams[c["fam"]]
        if c.get("stand"):
            srcs = [(fam.qk[None], None)]
        else:
            srcs = []
            for arm in ("elastic", "rigid"):
                for keys in c[arm]:
                    srcs.append(load_q(inputs.path(*keys), fam.E_c.nq))   # inputs.path checks the file's sha256
                    files[inputs.entry(*keys)["path"]] = inputs.entry(*keys)["sha256"]
        D, S, Z, chk, rec = [], [], [], [], []
        for q, lm in srcs:
            dF, st, clamp, ck, l_np = fam.frames(q)
            D.append(dF); S.append(st); Z.append(clamp); chk.append(ck)
            if lm is not None:
                rec.append(float(np.abs(l_np - lm).max()))
        dF, st, clamp = np.concatenate(D), np.concatenate(S), np.concatenate(Z)
        checks = {k: max(x[k] for x in chk) for k in chk[0]}
        checks["l_mtu_vs_record_max_abs_m"] = max(rec) if rec else None
        assert checks["g1_residual_max"] < 1e-9 and checks["root_force_vs_engine_over_fmax"] < 1e-9, checks
        r, per = read(fam, dF, st)
        r.update(what=c["what"], family=c["fam"], zero_length_pairs=int(clamp[st == 0].sum()), checks=checks)
        res[key] = r
        with open(out / f"{key}_per_muscle.csv", "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["muscle", "F_max_N", "source_rigid", "status0_pairs", "dF_mean", "dF_rms", "dF_absmax"])
            for i, n in enumerate(fam.names):
                w.writerow([n, f"{fam.Cc['fmax'][i]:.6f}", int(fam.src_rigid[i]), per[i]["n"], f"{per[i]['mean']:.9f}", f"{per[i]['rms']:.9f}",
                            f"{per[i]['absmax']:.9f}"])
        ts, mg = r["triceps_surae"], r["medial_gastrocnemius"]
        print(f"[{key}] frames {r['n_frames']}, status 1 / 2 pairs {r['status1_pairs']} / {r['status2_pairs']}: dF rms_fw {r['dF_rms_fw']:.4f}, "
              f"mean_fw {r['dF_mean_fw']:+.4f}; TS {ts['dF_rms_fw']:.4f} / {ts['dF_mean_fw']:+.4f}; MG {mg['dF_rms_fw']:.4f} / {mg['dF_mean_fw']:+.4f}; "
              f"worst {r['worst']['name']} rms {r['worst']['rms']:.4f} mean {r['worst']['mean']:+.4f}; rigid weaker in {r['weaker']['n']} of "
              f"{r['weaker']['of']}; checks {checks}", flush=True)
    (out / "static_force.json").write_text(json.dumps(dict(results=res, inputs=files), indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
