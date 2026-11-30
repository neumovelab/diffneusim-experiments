"""Shared colours and line styles of the paper's data figures.

One signature colour for every result of ours; several series in one plot share it and differ by line style and
marker; references and targets are black or grey; other work (MuJoCo Warp) is grey. The same entity keeps the same
style in every figure: the elastic-tendon body, the H200 run and Geyer and Herr's law are solid lines.

PAPER_SIG picks the signature colour by name (previews only); the default is the paper's.
Scripts run with python -I, so they put this folder on sys.path before importing this module.
"""
import os

# The signature colour is from a blue-green family, with no primary colours. The renders draw the
# reference motion as a light, desaturated teal (hue 183 deg, saturation 0.31, value 0.84, measured on Fig. jump's strip),
# so every candidate is darker and greener than that teal. Contrast against white: mint 3.4, sea green 4.9, sage 4.8.
SIG_CHOICES = {
    "mint": "#2E9C82",
    "seagreen": "#2A7F68",
    "sage": "#4C7D5A",
}
SIG = SIG_CHOICES[os.environ.get("PAPER_SIG", "seagreen")]


def _shade(hex_, f):
    """Mix with black by the fraction f (0 keeps the colour)."""
    c = [int(hex_[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(v * (1 - f)):02x}" for v in c)


SIG_DARK = _shade(SIG, 0.30)  # text and arrows on the signature colour

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
REF = INK                   # reference motions, reference heights
TARGET_C = INK2             # the 0.83 target line
OTHER = "#8a8984"           # other work (MuJoCo Warp)
CONNECT = "#b9b7b0"         # thin connectors between a strip and its plot

SOLID = "-"
DASH = (0, (4.2, 1.8))
DOT = (0, (1.0, 1.5))
DASHDOT = (0, (5.0, 1.5, 1.0, 1.5))

# one style per entity, used in every figure that draws it
COMPLIANT, RIGID, RIGID_X5 = SOLID, DASH, DOT
# the rigid-tendon body: one colour in plots and as the tint of its renders (blue, after a
# violet tint read too faintly; CVD dE 18.7 and normal-vision dE 19.8 against SIG by the dataviz palette check)
RIGID_C = "#3A5FC8"
H200, RTX4090 = SOLID, DASH
GEYER, MILLARD = SOLID, DASH
SEED_ALPHA, SEED_LW = 0.30, 0.55
