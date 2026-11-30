"""The muscle body's own ground reaction at recorded states, from the engine's CPU build: the paper's gait readers' force source.

From each recorded state (q, v in the law's chart, l_ce, a) one substep with u = a (the activation held) and the previous frame's warm
start; x14cpu_step_hand returns that substep's hand record and the solved qacc. Per row r (limits, then contacts; a contact's condim-3
pyramid has 4 rows, J_r = Jn + s mu Jt(t), s = (+, -, +, -), t = (1, 1, 2, 2)): f_r = max(0, -efc_D_r (J_r qacc - aref_r)), MuJoCo's soft
constraint force. Per contact: N = sum f_r, F_t1 = mu (f_0 - f_1), F_t2 = mu (f_2 - f_3); its world force on the foot is
N n + F_t1 t1 + F_t2 t2, the rows' directions read off the root's translation dofs. The contact's foot comes from its pair (the law's
pairs: the floor with a calcn / toes geom); a floor pair on another body is "other"; self pairs are skipped.

The class D16Grf of the paper's gait reader d16_grf.py (development code, not shipped), ported to the package's CPU engine loader
(diffneusim.engine.x14cpu) and the body's own law file in the package; step_hand() and decode() are unchanged. The library is the
package's core/cpu_engine/build.sh output for the body's tag.
  E = D16Grf(law_file, lib, case_dir); F, wo = E.forces(q, v, w, lce, a)      (n worlds at once, float64)
"""
import ctypes
import json
import os

import numpy as np
from diffneusim.engine import x14cpu as X

if os.environ.get("ENGINE14_KFIB"):   # the cell's own fibre Newton count (a cell that ran with 8 is re-read with 8)
    X.KFIB = int(os.environ["ENGINE14_KFIB"])
VP = ctypes.c_void_p


class D16Grf:
    def __init__(self, law_file, lib, case_dir):
        self.E = X.X14Cpu(lib, case_dir, 1)
        o = (ctypes.c_int * 13)()
        self.E.L.x14cpu_hand_layout(o)
        (self.words, self.nc, self.nr, self.kdof, self.o_qacc, self.o_counts, self.o_conJ, self.o_condof, self.o_conmeta, self.o_conmu,
         self.o_aref, self.o_efcD, self.o_rowmeta) = list(o)
        L = json.load(open(law_file))
        G, B = L["geoms"], L["bodies"]
        self.pair_side = {}
        for i, p in enumerate(L["pairs"]):
            other = p["g2"] if p["g1"] == 0 else (p["g1"] if p["g2"] == 0 else None)
            if other is None:
                continue
            bn = B[G[other]["body"]]["name"]
            for s in "rl":
                if bn in (f"calcn_{s}", f"toes_{s}"):
                    self.pair_side[i] = s
            self.pair_side.setdefault(i, "other")    # a floor pair on another body (a fall's tibia, trunk, ...)
        self.E.L.x14cpu_step_hand.restype = ctypes.c_double

    def step_hand(self, q, v, w, lce, a):
        n = q.shape[0]
        ins = [np.ascontiguousarray(x, dtype=np.float64) for x in (q, v, w, lce, a, a)]   # u = a: the activation held over the substep
        outs = [np.zeros((n, self.E.nq)), np.zeros((n, self.E.nv)), np.zeros((n, self.E.nv)), np.zeros((n, self.E.nm)), np.zeros((n, self.E.nm))]
        hand = np.zeros((n, self.words))
        self.E.L.x14cpu_step_hand(1, self.E.h, n, *[x.ctypes.data_as(VP) for x in ins], 1, X.KFIB, *[x.ctypes.data_as(VP) for x in outs],
                                  hand.ctypes.data_as(VP))
        return hand, outs[2]

    def decode(self, hand, qacc):
        """one world: {side: world force (3,)} summed over that foot's contacts, plus "other"; and the contacts' list"""
        U = hand.view(np.uint64) & np.uint64(0xFFFFFFFF)
        ncon, nefc = int(U[self.o_counts]), int(U[self.o_counts + 1])
        cons = {}
        for c in range(ncon):
            m = int(U[self.o_conmeta + c])
            pair, condim, row0, nd = m & 0x1FF, (m >> 12) & 0x3, (m >> 16) & 0xFF, (m >> 24) & 0x1F
            dw = [int(U[self.o_condof + c * (self.kdof // 4) + w]) for w in range(self.kdof // 4)]   # kdof / 4 words per contact
            dofs = [(dw[s // 4] >> (8 * (s % 4))) & 0xFF for s in range(nd)]
            J = np.array([[hand[self.o_conJ + (c * 3 + k) * self.kdof + s] for s in range(nd)] for k in range(3)])
            cons[c] = dict(pair=pair, condim=condim, row0=row0, dofs=dofs, J=J, mu=float(hand[self.o_conmu + c]), f=[])
        for r in range(nefc):
            meta = int(U[self.o_rowmeta + r])
            typ, idx, k = meta & 0x3, (meta >> 2) & 0xFF, (meta >> 10) & 0x3
            if typ not in (2, 3):
                continue
            c = cons[idx]
            Jn = c["J"][0]
            if typ == 3:
                t, sg = (1, 1, 2, 2)[k], (1.0, -1.0, 1.0, -1.0)[k]
                Jr = Jn + sg * c["mu"] * c["J"][t]
            else:
                Jr = Jn
            jar = float(Jr @ qacc[c["dofs"]])
            f = max(0.0, -hand[self.o_efcD + r] * (jar - hand[self.o_aref + r]))
            c["f"].append((k, f))
        F = {"r": np.zeros(3), "l": np.zeros(3), "other": np.zeros(3)}
        for c in cons.values():
            if c["pair"] not in self.pair_side:   # a self pair (legs against legs, arms against trunk): internal, not ground reaction
                continue
            fk = dict(c["f"])
            N = sum(fk.values())
            ft1 = c["mu"] * (fk.get(0, 0.0) - fk.get(1, 0.0)) if c["condim"] == 3 else 0.0
            ft2 = c["mu"] * (fk.get(2, 0.0) - fk.get(3, 0.0)) if c["condim"] == 3 else 0.0
            sl = {d: i for i, d in enumerate(c["dofs"])}
            assert all(d in sl for d in (0, 1, 2)), ("the root's translation dofs are not in the contact's support", c["dofs"])
            dirs = np.array([[c["J"][k][sl[d]] for d in (0, 1, 2)] for k in range(3)])          # rows: n, t1, t2 (world)
            F[self.pair_side.get(c["pair"], "other")] += N * dirs[0] + ft1 * dirs[1] + ft2 * dirs[2]
            c["N"] = N
        return F, cons

    def forces(self, q, v, w, lce, a):
        hand, wo = self.step_hand(q, v, w, lce, a)
        return [self.decode(hand[i], wo[i])[0] for i in range(q.shape[0])], wo
