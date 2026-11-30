# Modified by the author from the paper's figure source.
# Later changes: panel b moved right by
# 0.067 in and the drawing widened by the same amount, so the printed gaps a|b and b|c are equal (about 0.13 in at
# the 0.92 scale of the manuscript); the dashed gradient arrows end in solid arrowheads; the backward caption is broken
# into two lines that fit inside b (the second line ran past the drawing's right edge and was cut).
"""Fig. 1 (overview), redesigned (the author's choice of mockup C for b, the fibre drawing removed from a).

(a) the rendered body at full height with two callouts: from the pelvis to a card
    with the mechanical model of a Hill-type muscle with an elastic tendon (drawn as in make_fig_overview_loop.py) and,
    under it, the active and passive force-length and the force-velocity curves of the right vastus lateralis under
    both laws (the engine's own evaluations, data/muscle_curves/vaslat_r/curves.csv); from the foot to a card with the
    static heel force against heel travel on the paper's floor and on MuJoCo's default contact
    (data/contact_law/heel_static.csv), which shows the first touch and the static stiffness in one curve. That file is
    MuJoCo's closed-form static normal force of a soft pyramidal contact (v = 0; impedance from solimp, stiffness
    1 / (dmax^2 tc^2 dr^2), the body's translational inverse weight), summed over the foot's contact pairs at their
    onsets in five heel-strike postures (mean, min and max over the postures), with the paper floor's fitted pairs
    (walking capsule solref time constant 0.031693 s with solimp [0.01, 0.95, 0.004, 0.5, 2]; stop capsule 0.030156 s
    with [0.01, 0.990037, 0.014113, 0.998349, 1]; other pairs 0.0437 s) against solref [0.02, 1] and solimp
    [0.9, 0.95, 0.001, 0.5, 2] on every pair; travel from the posture's first heel contact; 1 BW = 827.2 N. The paper
    floor reaches 1 BW at 10.1 mm of travel and MuJoCo's default at 2.5 mm. The human point is Wearing et al. 2014
    (heel pad compressed 10.3 +- 1.9 mm at a peak heel force of 52 +- 4 % body weight, barefoot walking, fluoroscopy);
(b) the simulation unrolled in time: rendered states of the jump joined by the step function f (muscles, skeleton,
    contact), the policy feeding each step's excitation, forward arrows along the chain and, in the gradient colour, the
    derivative of the objective carried back through every step and up to the policy; the tape that the forward pass
    writes at every physics step and the backward pass reads in reverse runs above the backward arrows;
(c) the uses shown in the paper, each a strobe of three frames.
It is a diagram; the curves are data.

Inputs: data/renders/engine (the body), data/renders/strips_1121 and gallery_1121 (states and uses),
data/muscle_curves_millard, data/contact_law/heel_static.csv.
Run: uv run --no-project --with matplotlib,numpy,pillow,scipy python -I make_fig_overview_unrolled.py [--png PATH]
Output: paper/figures/fig_overview_unrolled.pdf
"""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon
from matplotlib.transforms import Affine2D
from PIL import Image
from scipy import ndimage

ap = argparse.ArgumentParser()
ap.add_argument("--png", type=Path, default=None)
ARGS = ap.parse_args()
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "fig_overview_unrolled.pdf"
REND = HERE / "data" / "renders"
ROOT = REND / "engine"
TILE = "standing_tiles/m356csrc_stand_pickup_ep0488_t00.40s_front40.png"   # the final body
# standing, seen from the front 40 deg toward its right (data/renders/engine/standing_tiles/README.md)

sys.path.insert(0, str(HERE))
import paper_style as ps  # noqa: E402

BLUE, BLUE_D = ps.SIG, ps.SIG_DARK
RIGID, RIGID_F, RIGID_A = "#3f3e3a", "#e2e1dc", "#6f6e69"
INK, INK2, GREY, LINE = "#1a1a18", "#5b5a56", "#a8a7a2", "#d9d8d3"
CARD = "#f8f7f4"
FWD = "#77766f"
CE_F = "#c9202e"                                      # the render's active muscle red
BONE = "#d9c8a8"
F8, F6, F4 = 8, 6, 4                                  # the only font sizes
FS, FS_S, FS_T = F6, F6, F8
plt.rcParams.update({
    "text.usetex": True, "font.family": "sans-serif", "pdf.fonttype": 42,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage[tt=false, type1=true]{libertine}"
                           r"\usepackage[libertine]{newtxmath}",
})
TEXT_W, FH = 4.847, 2.30                              # inches: panels a and b; panel c (2.15 x 2.3 in) sits beside it
U = 0.0545                                            # inches per drawing unit
fig = plt.figure(figsize=(TEXT_W, FH))


def unit_axes(x_in, y_in, w_units, h_units):
    """drawing axes at (x_in, y_in) inches, w_units x h_units drawing units, equal aspect"""
    a = fig.add_axes([x_in / TEXT_W, y_in / FH, w_units * U / TEXT_W, h_units * U / FH])
    a.set_xlim(0, w_units)
    a.set_ylim(0, h_units)
    a.axis("off")
    return a


def plot_axes(x_in, y_in, w_in, h_in):
    a = fig.add_axes([x_in / TEXT_W, y_in / FH, w_in / TEXT_W, h_in / FH])
    a.tick_params(labelsize=F6, length=1.6, width=0.4, pad=1, colors=INK2)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        a.spines[s].set_linewidth(0.5)
        a.spines[s].set_color(INK2)
    a.set_facecolor("none")
    return a


ax = None   # the drawing axes the helpers draw into


def text(x, y, s, ha="center", va="center", fs=FS, color=INK, **kw):
    ax.text(x, y, s, ha=ha, va=va, fontsize=fs, color=color, zorder=8, linespacing=1.12, **kw)


def line(xs, ys, lw=0.7, color=INK2, z=5, **kw):
    ax.plot(xs, ys, color=color, linewidth=lw, solid_capstyle="round", solid_joinstyle="round", zorder=z, **kw)


def arrow(p0, p1, color=FWD, lw=0.9, ms=6, z=6, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, linewidth=lw, color=color, shrinkA=0,
                                 shrinkB=0, zorder=z, linestyle=ls, connectionstyle=f"arc3,rad={rad}", joinstyle="miter"))


def dashed_arrow(p0, p1, color, lw=0.9, ms=5, z=6, dash=(0, (2.4, 1.4)), head=0.7):
    """A dashed shaft ending in a solid arrowhead (a dashed FancyArrowPatch dashes its head as well)"""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = (p1 - p0) / np.hypot(*(p1 - p0))
    pm = p1 - head * d
    ax.plot([p0[0], pm[0]], [p0[1], pm[1]], color=color, linewidth=lw, linestyle=dash, solid_capstyle="butt",
            dash_capstyle="butt", zorder=z)
    ax.add_patch(FancyArrowPatch(tuple(pm - 0.05 * d), tuple(p1), arrowstyle="-|>", mutation_scale=ms, linewidth=lw,
                                 color=color, shrinkA=0, shrinkB=0, zorder=z, linestyle="-", joinstyle="miter"))


def round_box(x0, y0, x1, y1, r, face, edge="none", lw=0.0, z=2):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}", facecolor=face,
                                edgecolor=edge, linewidth=lw, zorder=z))


def coil(x0, x1, y, n, amp, lead, lw=0.75, color=INK2):
    th = np.linspace(0, 2 * np.pi * n, 80 * n)
    pitch = (x1 - x0 - 2 * lead) / n
    r = 0.42 * pitch
    xs = x0 + lead + (th / (2 * np.pi)) * pitch + r * (1 - np.cos(th)) * 0.5
    line(np.r_[x0, xs, x1], np.r_[y, y + amp * np.sin(th), y], lw=lw, color=color)


def fg_mask(im):
    """the body: pixels not joined to the image border through near-white, unsaturated background, without the teal
    reference silhouette; the biggest pieces only (drops floor-grid fragments)"""
    mx, mn = im.max(axis=2), im.min(axis=2)
    lab, _ = ndimage.label(((mx - mn) < 0.03) & (mx > 0.80))
    border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    fg = ~np.isin(lab, border[border > 0])
    teal = (im[..., 2] > im[..., 0] + 0.06) & (im[..., 1] > im[..., 0] + 0.06)
    fg &= ~ndimage.binary_dilation(teal, iterations=2)
    lab, n = ndimage.label(fg)
    sizes = ndimage.sum(fg, lab, index=np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool)
    keep[1:] = sizes >= 0.03 * sizes.max()
    return keep[lab]


def cutout(path, pad=8):
    im = np.asarray(Image.open(path).convert("RGB")).astype(float) / 255.0
    m = fg_mask(im)
    ys, xs = np.where(m)
    sl = (slice(max(ys.min() - pad, 0), ys.max() + pad), slice(max(xs.min() - pad, 0), xs.max() + pad))
    return np.dstack([im[sl], ndimage.binary_dilation(m, iterations=1)[sl].astype(float)])


def strobe(frames, shift, alphas=(0.40, 0.66, 1.0)):
    ims = [np.asarray(Image.open(f).convert("RGB")).astype(float) / 255.0 for f in frames]
    masks = [fg_mask(im) for im in ims]
    h, w = ims[0].shape[:2]
    canvas = np.ones((h, w + shift * (len(ims) - 1), 3))
    cov = np.zeros(canvas.shape[:2], bool)
    for k, (im, m) in enumerate(zip(ims, masks)):
        sl = (slice(0, h), slice(k * shift, k * shift + w))
        c = canvas[sl]
        c[m] = (1 - alphas[k]) * c[m] + alphas[k] * im[m]
        cov[sl] |= m
    ys, xs = np.where(cov)
    sl = (slice(max(ys.min() - 8, 0), ys.max() + 8), slice(max(xs.min() - 8, 0), xs.max() + 8))
    return np.dstack([canvas[sl], ndimage.binary_dilation(cov, iterations=1)[sl].astype(float)])


def place(im, cx, y0, h=None, w=None, z=3):
    if w is not None:
        h = w * im.shape[0] / im.shape[1]
    ww = h * im.shape[1] / im.shape[0]
    ax.imshow(im, extent=(cx - ww / 2, cx + ww / 2, y0, y0 + h), interpolation="lanczos", zorder=z, aspect="auto")
    return ww, h


def checked(path):
    sums = {}
    for f in (REND / "strips_1121" / "SHA256SUMS", REND / "gallery_1121" / "SHA256SUMS", ROOT / "SHA256SUMS"):
        if f.exists():
            for l in f.read_text().splitlines():
                h, name = l.split(maxsplit=1)
                sums[(f.parent / name.removeprefix("./")).resolve()] = h
    p = path.resolve()
    if p in sums:
        assert hashlib.sha256(p.read_bytes()).hexdigest() == sums[p], p
    return path


# ============================================================================ (a) the body and the two callouts
# the body at full height; the muscle card (Hill model, force-length and force-velocity)
# is called out from the pelvis, the contact card (heel force against heel sink, enlarged) from the foot; no length
# dimensions under the Hill model
Y_TITLE = 2.21
YA_IN, HA_IN, WA_IN = 0.04, 2.06, 2.42
WA, HA = WA_IN / U, HA_IN / U
ax = unit_axes(0.0, YA_IN, WA, HA)
fig.text(0.6 * U / TEXT_W, Y_TITLE / FH, r"\textbf{a}\ \ Musculoskeletal model", ha="left", va="center", fontsize=FS_T,
         color=INK)
im = np.asarray(Image.open(checked(ROOT / TILE)).convert("RGB")).astype(float)
PX0, PX1, PY0, PY1 = 815, 1075, 122, 956   # the front40 tile's crop (standing_tiles/README.md); the floor shows
crop = im[PY0:PY1, PX0:PX1]
bg = np.median(crop[:40, :40].reshape(-1, 3), axis=0)
crop = np.clip(crop * 255.0 / bg, 0, 255) / 255.0
ramp = np.clip((PY1 - PY0 - np.arange(PY1 - PY0)) / 70.0, 0, 1)[:, None, None]
crop = 1.0 - (1.0 - crop) * ramp
lum, sat = crop.mean(axis=2), crop.max(axis=2) - crop.min(axis=2)
smooth = lambda u: (lambda v: v * v * (3 - 2 * v))(np.clip(u, 0, 1))  # noqa: E731
low = smooth((np.arange(PY1 - PY0) - (PY1 - PY0 - 190.0)) / 40.0)[:, None]
# (the floor grid is no longer whitened out; the bottom ramp fades it into the page)
# the floor's left and right cut edges fade over 45 px, below the knees only (rows from 640 of the crop)
side = np.minimum(np.arange(PX1 - PX0), np.arange(PX1 - PX0)[::-1]) / 45.0
fl = smooth((np.arange(PY1 - PY0) - 640.0) / 30.0)[:, None] * (1.0 - smooth(side))[None, :]
crop = crop + (1.0 - crop) * fl[..., None]
BY0, BY1 = 0.2, HA - 0.2
bw = (BY1 - BY0) * (PX1 - PX0) / (PY1 - PY0)
BX0 = 0.2
ax.imshow(crop, extent=(BX0, BX0 + bw, BY0, BY1), origin="upper", interpolation="lanczos", zorder=1, aspect="equal")
ax.set_xlim(0, WA)
ax.set_ylim(0, HA)


def to_u(px, py):
    return BX0 + (px - PX0) / (PX1 - PX0) * bw, BY1 - (py - PY0) / (PY1 - PY0) * (BY1 - BY0)


CX0, CX1 = BX0 + bw + 1.2, WA - 0.2                   # the two cards share their left and right edges
M_Y0, M_Y1 = (0.80 - YA_IN) / U, HA - 0.2             # muscle card
C_Y0, C_Y1 = 0.2, (0.72 - YA_IN) / U                  # contact card
round_box(CX0, M_Y0, CX1, M_Y1, 1.1, CARD, z=0.5)
round_box(CX0, C_Y0, CX1, C_Y1, 1.1, CARD, z=0.5)
text(CX0 + 0.9, M_Y1 - 1.1, r"\textbf{Muscle model}", ha="left", va="center", fs=F6, color=INK2)
text(CX0 + 0.9, C_Y1 - 1.1, r"\textbf{Foot contact}", ha="left", va="center", fs=F6, color=INK2)


def callout(px, py, rc, y_top, y_bot):
    """a magnifier circle on the body at render pixel (px, py) and a wedge to the card's left edge between y_bot and
    y_top, its sides tangent to the circle"""
    c = np.array(to_u(px, py))
    pts = []
    for y_e, sgn in ((y_top, 1.0), (y_bot, -1.0)):
        d = np.array([CX0, y_e]) - c
        th = np.arctan2(d[1], d[0]) + sgn * np.arccos(rc / np.hypot(*d))
        pts.append((c + rc * np.array([np.cos(th), np.sin(th)]), np.array([CX0, y_e])))
    (t0, e0), (t1, e1) = pts
    # the wedge stops at the circle's near arc, so the circle itself stays fully transparent
    a0, a1 = (np.arctan2(*(t - c)[::-1]) for t in (t0, t1))
    if a0 < a1:
        a0 += 2 * np.pi
    arc = [c + rc * np.array([np.cos(a), np.sin(a)]) for a in np.linspace(a1, a0, 48)[1:-1]]
    ax.add_patch(Polygon([t0, e0, e1, t1] + arc, closed=True, facecolor=CARD, edgecolor="none", alpha=0.75,
                         zorder=1.5))
    for t_, e_ in pts:
        line([t_[0], e_[0]], [t_[1], e_[1]], lw=0.4, color=GREY, z=4)
    ax.add_patch(Circle(tuple(c), rc, facecolor="none", edgecolor=INK, linewidth=0.7, zorder=6))


callout(975, 479, 1.6, M_Y1 - 1.2, M_Y0 + 1.2)        # a large muscle, the red one on the left hip
                                                      # (render pixels read from the image; no muscle projection is recorded)
callout(957, 854, 1.6, C_Y1 - 1.0, C_Y0 + 1.0)        # the left heel's contact with the floor, the
                                                      # centre of its contact sphere (calcn_l contact geom 5, _front40_points.json)


def drawing_axes(x_in, y_top_in, w_in, xlim, ylim):
    """equal-aspect drawing axes w_in wide whose top edge sits at y_top_in"""
    h_in = w_in * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])
    a = fig.add_axes([x_in / TEXT_W, (y_top_in - h_in) / FH, w_in / TEXT_W, h_in / FH])
    a.set_xlim(*xlim)
    a.set_ylim(*ylim)
    a.axis("off")
    return a


# the mechanical model, drawn as a pennate muscle (as in make_fig_overview_loop.py): two aponeuroses along the line of
# action; the fibre's three parallel elements (CE, PE, beta) cross between them at the angle ALPHA_M, a parallelogram of
# fixed height as in Millard et al.'s fixed-height pennation; the tendon (SE) continues the lower aponeurosis.
ax = drawing_axes(CX0 * U + 0.05, YA_IN + M_Y1 * U - 0.11, (CX1 - CX0) * U - 0.10, (13.6, 41.9), (10.5, 21.0))   # 0.11: below the card title
XN, XT = 31.2, 40.6
ALPHA_M = np.deg2rad(40.0)
YC = 12.4
HP = 6.6
YU = YC + HP
SPAN = HP / np.tan(ALPHA_M)
SEP = 4.5
XNM = XN + 1.6
XT2 = XNM - SPAN
tops = [XT2 - 2 * SEP, XT2 - SEP, XT2]
bots = [t + SPAN for t in tops]
ca, sa = np.cos(ALPHA_M), np.sin(ALPHA_M)
LB = HP / sa
APO = dict(lw=1.6, color=RIGID_A, z=5)


def along(i, t, v=0.0):
    return tops[i] + t * ca + v * sa, YU - t * sa + v * ca


def fline(i, t0, t1, v=0.0, **kw):
    x0, y0 = along(i, t0, v)
    x1, y1 = along(i, t1, v)
    line([x0, x1], [y0, y1], **kw)


XO2 = tops[0] - 1.0
line([XO2 + 0.15, tops[2] + 0.3], [YU, YU], **APO)
line([bots[0] - 0.3, XNM], [YC, YC], **APO)
for i in range(3):
    for x, y in ((tops[i], YU), (bots[i], YC)):
        ax.add_patch(Circle((x, y), 0.24, facecolor=INK2, edgecolor="none", zorder=6))
ce_t0, ce_t1 = LB * 0.24, LB * 0.76
fline(0, 0.0, ce_t0)
fline(0, ce_t1, LB)
bx, by = along(0, (ce_t0 + ce_t1) / 2)
ax.add_patch(FancyBboxPatch((bx - (ce_t1 - ce_t0) / 2, by - 1.0), ce_t1 - ce_t0, 2.0, boxstyle="round,pad=0,rounding_size=0.7",
                            facecolor=CE_F, edgecolor="none", zorder=6,
                            transform=Affine2D().rotate_around(bx, by, -ALPHA_M) + ax.transData))
text(bx, by, r"\textbf{CE}", color="white", fs=F6, rotation=-np.rad2deg(ALPHA_M), rotation_mode="anchor")
n_, amp, lead = 4, 0.62, 1.6
thc = np.linspace(0, 2 * np.pi * n_, 80 * n_)
pitch = (LB - 2 * lead) / n_
ts = lead + (thc / (2 * np.pi)) * pitch + 0.42 * pitch * (1 - np.cos(thc)) * 0.5
pts = [along(1, t, amp * np.sin(q)) for t, q in zip(ts, thc)]
x0, y0 = along(1, 0.0)
x1, y1 = along(1, LB)
line(np.r_[x0, [p_[0] for p_ in pts], x1], np.r_[y0, [p_[1] for p_ in pts], y1], lw=0.75)
LBOX = dict(boxstyle="round,pad=0.18,rounding_size=0.25", facecolor="white", edgecolor="none", alpha=0.8)
xe, ye = along(1, LB * 0.5)
ax.text(xe, ye, r"\textbf{PE}", ha="center", va="center", fontsize=F6, color=INK, zorder=9, bbox=LBOX)
d_t0, d_t1, d_tp = LB * 0.30, LB * 0.68, LB * 0.52
fline(2, 0.0, d_tp)
xa, ya = along(2, d_tp, -0.62)
xb, yb = along(2, d_tp, 0.62)
line([xa, xb], [ya, yb], lw=1.0)
for v in (-0.9, 0.9):
    fline(2, d_t0, d_t1, v)
xa, ya = along(2, d_t1, -0.9)
xb, yb = along(2, d_t1, 0.9)
line([xa, xb], [ya, yb])
fline(2, d_t1, LB)
xe, ye = along(2, LB * 0.49)
ax.text(xe, ye, r"\textbf{PD}", ha="center", va="center", fontsize=F6, color=INK, zorder=9, bbox=LBOX)
coil(XNM, XT, YC, n=4, amp=1.05, lead=1.0, lw=0.85)
ax.text((XNM + XT) / 2, YC, r"\textbf{SE}", ha="center", va="center", fontsize=F6, color=INK, zorder=9, bbox=LBOX)
round_box(XO2 - 1.0, YU - 1.4, XO2 + 0.15, YU + 1.4, 0.45, BONE, z=4)
round_box(XT - 0.15, YC - 1.4, XT + 1.0, YC + 1.4, 0.45, BONE, z=4)

# ---------------------------------------------------------------- the muscle curves (in the muscle card) and the contact
# curve (in the contact card). Both muscle laws, from the engine's own double-precision evaluations
# (data/muscle_curves/vaslat_r/curves.csv, as make_fig_curves_muscle.py; l~ with each law's own l_opt, v~ positive
# lengthening); line styles as paper_style
rd = lambda p_: list(csv.DictReader(open(p_, encoding="utf8")))  # noqa: E731
CV = {}
for r in rd(checked_mc := HERE / "data" / "muscle_curves" / "vaslat_r" / "curves.csv"):
    CV.setdefault((r["law"], r["curve"]), []).append((float(r["x"]), float(r["y"])))
sums_mc = dict(reversed(l.split(maxsplit=1)) for l in (HERE / "data" / "muscle_curves" / "SHA256SUMS").read_text().splitlines())
assert hashlib.sha256(checked_mc.read_bytes()).hexdigest() == sums_mc["./vaslat_r/curves.csv"], checked_mc
CV = {k: np.array(v) for k, v in CV.items()}
LAWS = (("millard", "-", "Millard"),)            # the law of every result; Geyer and Herr dropped
HS = rd(HERE / "data" / "contact_law" / "heel_static.csv")
Y_P, H_P, W_P = 0.98, 0.33, 0.58
XP1 = CX0 * U + 0.22
a1 = plot_axes(XP1, Y_P, W_P, H_P)
for law, ls, _ in LAWS:
    a1.plot(*CV[(law, "f_l")].T, color=CE_F, lw=0.9, ls=ls)
    a1.plot(*CV[(law, "f_pe")].T, color=INK2, lw=0.8, ls=ls)
a1.set_xlim(0.4, 1.8)
a1.set_xticks([0.5, 1.0, 1.5])
a1.set_ylim(0, 1.5)
a1.set_yticks([0, 1])
a1.set_xlabel(r"$l_{ce}/l_{opt}$", fontsize=F6, labelpad=0.5)
a1.set_ylabel(r"$F/F_{max}$", fontsize=F6, labelpad=0.5)
a2 = plot_axes(XP1 + W_P + 0.18, Y_P, W_P, H_P)
for law, ls, lab in LAWS:
    a2.plot(*CV[(law, "f_v")].T, color=CE_F, lw=0.9, ls=ls)
a2.axvline(0, color=LINE, lw=0.5, zorder=0)
a2.set_xlim(-1, 1)
a2.set_xticks([-1, 0, 1])
a2.set_ylim(0, 1.6)
a2.set_yticks([0, 1])
a2.set_xlabel(r"$v_{ce}/v_{max}$", fontsize=F6, labelpad=0.5)
for a_, t_ in ((a1, "force--length"), (a2, "force--velocity")):
    a_.set_title(t_, fontsize=F6, color=INK2, pad=1.5)
a3 = plot_axes(XP1, 0.22, CX1 * U - XP1 - 0.08, 0.36)   # 0.36 in tall: the axis top clears the card title
tr = np.array([float(r["travel_mm"]) for r in HS])
for key, col, ls, lab in (("paper", BLUE, "-", "ours"), ("default", INK2, (0, (3, 1.6)), "MuJoCo default")):
    lo, hi = np.array([float(r[f"{key}_bw_min"]) for r in HS]), np.array([float(r[f"{key}_bw_max"]) for r in HS])
    a3.fill_between(tr, lo, hi, color=col, alpha=0.18, lw=0)
    a3.plot(tr, [float(r[f"{key}_bw_mean"]) for r in HS], color=col, lw=1.0, ls=ls, label=lab)
a3.set_xlim(0, 16)
a3.set_xticks([0, 5, 10, 15])
a3.set_ylim(0, 3)
a3.set_yticks([0, 1, 2, 3])
# human heel pad in barefoot walking (Wearing et al. 2014, fluoroscopy): compressed 10.3 +- 1.9 mm at a peak heel force of
# 52 +- 4 % body weight (mean +- s.d., 16 adults)
a3.errorbar([10.3], [0.52], xerr=[1.9], yerr=[0.04], fmt="D", ms=2.6, color=INK, elinewidth=0.5, capsize=1.0, zorder=5)
a3.text(10.3, 0.17, "human heel pad", fontsize=F4, color=INK, ha="center", va="center")
a3.set_xlabel("heel sink (mm)", fontsize=F6, labelpad=0.5)
a3.set_ylabel("heel force\n(BW)", fontsize=F6, labelpad=0.5, linespacing=1.0)   # two lines: one ran into the card title
# each label just beside its own line, at the height Y_LAB of the body-weight axis
Y_LAB = 2.2
def x_at(key, y):
    m = np.array([float(r[f"{key}_bw_mean"]) for r in HS])
    return float(np.interp(y, m, tr))
a3.text(x_at("default", Y_LAB) - 0.9, Y_LAB + 0.1, "MuJoCo\ndefault", fontsize=F4, color=INK2, ha="right", va="center",
        linespacing=1.0)
a3.text(x_at("paper", Y_LAB) + 0.35, Y_LAB, "ours", fontsize=F4, color=BLUE_D, ha="left", va="center")

# ============================================================================ (b) the simulation unrolled in time
# states as nodes (no rendered bodies): s -> f -> s, the policy feeding each f, the tape above one long
# backward arrow; panel c (the simulation speed) is fig_perf_laws.pdf, placed beside this drawing by LaTeX
XB_IN, YB_IN = 2.537, 0.0                 # 2.47 + 0.067 (TEXT_W grew by the same amount, WB is unchanged)
WB, HB = (TEXT_W - XB_IN) / U, (Y_TITLE - 0.12 - YB_IN) / U
ax = unit_axes(XB_IN, YB_IN, WB, HB)
fig.text((XB_IN + 0.02) / TEXT_W, Y_TITLE / FH, r"\textbf{b}\ \ Differentiable rollout and policy update", ha="left", va="center",
         fontsize=FS_T, color=INK)
XS = [3.0, 18.0, 33.0]
Y_S, R_S = 19.0, 2.3
Y_F, H_F, W_F = 19.0, 7.4, 7.6
Y_PI, R_PI = 30.0, 2.1
for x, s in zip(XS, (r"$s_t$", r"$s_{t+1}$", r"$s_{t+2}$")):
    ax.add_patch(Circle((x, Y_S), R_S, facecolor="white", edgecolor=INK2, lw=0.7, zorder=5))
    text(x, Y_S, s, fs=F6)
for k in range(len(XS) - 1):
    xm = (XS[k] + XS[k + 1]) / 2
    round_box(xm - W_F / 2, Y_F - H_F / 2, xm + W_F / 2, Y_F + H_F / 2, 1.0, "#ecebe6", z=4)
    text(xm, Y_F + 1.0, r"$f$", fs=F8)
    text(xm, Y_F - 1.8, r"100\,Hz", fs=F4, color=INK2)
    arrow((XS[k] + R_S + 0.1, Y_S), (xm - W_F / 2 - 0.1, Y_F), ms=5, lw=0.8)
    arrow((xm + W_F / 2 + 0.1, Y_F), (XS[k + 1] - R_S - 0.1, Y_S), ms=5, lw=0.8)
    ax.add_patch(Circle((xm, Y_PI), R_PI, facecolor="white", edgecolor=INK2, lw=0.7, zorder=5))
    text(xm, Y_PI, r"$\pi_\theta$", fs=F6)
    sub = ["t", "t+1"][k]
    arrow((xm + 0.75, Y_PI - R_PI - 0.1), (xm + 0.75, Y_F + H_F / 2 + 0.1), ms=5, lw=0.8)
    text(xm + 1.2, (Y_PI + Y_F + H_F / 2) / 2 - 0.3, rf"$u_{{{sub}}}$", ha="left", fs=F6)
    dashed_arrow((xm - 0.75, Y_F + H_F / 2 + 0.1), (xm - 0.75, Y_PI - R_PI - 0.1), color=BLUE, ms=5, lw=0.9)
    text(xm - 1.2, (Y_PI + Y_F + H_F / 2) / 2 - 0.3, rf"$\partial\mathcal{{L}}/\partial u_{{{sub}}}$", ha="right",
         fs=F4, color=BLUE_D)
XL = XS[-1] + R_S + 3.0                      # centre of the critic and the loss boxes
# the critic: s_{t+2} -> critic V by a right-angle arrow, the critic's value into the loss
Y_V = 24.0
round_box(XL - 1.9, Y_V - 1.6, XL + 1.9, Y_V + 1.6, 0.8, "white", edge=INK2, lw=0.7, z=4)
text(XL, Y_V, r"$V_\phi$", fs=F6)
line([XS[-1] + R_S + 0.1, XL], [Y_S, Y_S], lw=0.7, color=FWD, z=5)
arrow((XL, Y_S - 0.02), (XL, Y_V - 1.7), lw=0.7, ms=5)
round_box(XL - 1.9, 27.6, XL + 1.9, 31.4, 1.0, BLUE, z=4)
text(XL, 29.5, r"$\mathcal{L}$", fs=F8, color="white")
arrow((XL, Y_V + 1.7), (XL, 27.5), lw=0.7, ms=5)
# the window drawn as the front page of a stack: each page is one window of H environment steps
# (the paper's H, e.g. 32), and the stack the episode that training cuts into consecutive windows
PG = (0.3, 8.5, WB - 2.0, 33.0)
for k_ in (2, 1):
    d_ = 0.7 * k_
    round_box(PG[0] + d_, PG[1] + d_, PG[2] + d_, PG[3] + d_, 0.8, "#f1f0ec", edge=GREY, lw=0.35, z=0.6 + 0.1 * (2 - k_))
round_box(*PG, 0.8, "white", edge=GREY, lw=0.45, z=0.9)

arrow((1.0, HB - 3.0), (WB - 1.0, HB - 3.0), lw=0.9, ms=6)
text(1.0, HB - 1.3, r"\textbf{forward}\ \ thousands of worlds in parallel on one GPU", ha="left", fs=F6, color=INK2)
# the tape (engine core/soft/tape.h, after NablaEngine's tape layout): one frame per world per 2 ms physics step, five
# per environment step f, written forward and read in reverse. A frame holds the step's input state (q, qdot and the
# fibre lengths l_ce) and the solver's decisions and factors (the active contact and constraint rows, the final
# acceleration, the Cholesky factor of the constraint Hessian and the body poses); muscle and contact forces are not
# stored but recomputed in the backward pass. 992 floats per frame for the 290-muscle body, 339 of them the state.
Y_TP, H_TP, GAP = 10.4, 1.9, 0.25
for k in range(len(XS) - 1):
    gx0, gx1 = XS[k] + R_S + 0.5, XS[k + 1] - R_S - 0.5
    cw = (gx1 - gx0 - 4 * GAP) / 5
    for j in range(5):
        x0 = gx0 + j * (cw + GAP)
        ax.add_patch(FancyBboxPatch((x0, Y_TP - H_TP / 2), cw, H_TP, boxstyle="round,pad=0,rounding_size=0.25",
                                    facecolor="white", edgecolor=GREY, linewidth=0.4, zorder=4))
        ax.add_patch(plt.Rectangle((x0 + 0.2, Y_TP + 0.08), cw - 0.4, 0.6, facecolor=BLUE, edgecolor="none", alpha=0.85,
                                   zorder=5))
        ax.add_patch(plt.Rectangle((x0 + 0.2, Y_TP - 0.68), cw - 0.4, 0.6, facecolor=RIGID_A, edgecolor="none", alpha=0.7,
                                   zorder=5))
    yb = Y_TP + H_TP / 2 + 0.55
    line([gx0, gx0, gx1, gx1], [yb - 0.35, yb, yb, yb - 0.35], lw=0.4, color=GREY, z=4)
    xm = (XS[k] + XS[k + 1]) / 2
    line([xm, xm], [yb, Y_F - H_F / 2 - 0.15], lw=0.4, color=GREY, z=3, linestyle=(0, (1.5, 1.5)))
    text(xm + 0.4, yb + 0.95, r"500\,Hz", ha="left", fs=F4, color=INK2)
text(0.6, Y_TP + 0.45, r"\textbf{tape}", ha="left", fs=F6, color=INK2)
YL = 6.9
for x0, col, al, s in ((1.0, BLUE, 0.85, r"$q,\ \dot q,\ l_{ce}$ (state)"),
                       (13.0, RIGID_A, 0.7, r"contacts, $\ddot q$, Cholesky factor, body poses")):
    ax.add_patch(plt.Rectangle((x0, YL - 0.3), 1.4, 0.6, facecolor=col, edgecolor="none", alpha=al, zorder=5))
    text(x0 + 1.9, YL, s, ha="left", fs=F4, color=INK2)
Y_BK = 4.5
arrow((WB - 1.0, Y_BK), (1.0, Y_BK), color=BLUE, lw=1.1, ms=6)   # one backward arrow along the whole chain
text(1.0, 2.6, r"\textbf{backward}\ \ $\partial\mathcal{L}/\partial s$ back through every step, reading the tape", ha="left",
     fs=F6, color=BLUE_D)
text(1.0, 0.8, "in reverse; the policy is updated from the gradient", ha="left", fs=F6, color=BLUE_D)

fig.savefig(OUT, dpi=450)
if ARGS.png:
    fig.savefig(ARGS.png, dpi=220)
print("wrote", OUT)
