"""From the tube to paper (provided). Units: mm.

    plan = plan_sheets(S)                # unroll, cut into pieces that fit a sheet, pack the pieces on sheets
    plan.sheets                          # number of sheets
    export_pdf(plan, "lamp.pdf")         # one page per sheet: print at 100 %
    export_pdf(plan, "lamp_laser.pdf", laser=True)   # for a laser cutter: red = cut, blue = fold
    export_svg(plan, "lamp")             # the same, one SVG per sheet
    export_obj(S, "lamp.obj")            # the lamp for check_lamp.py and the renderer

The strips are unrolled as in HW 3.1 and 3.2 (tube_strips, unroll, flap). A strip longer than a sheet is cut at a
ruling into pieces; the piece after a cut gets a splice tab, glued under the piece before it. Cuts of different
strips are staggered along the tube, so that no ring carries two splices. Every strip has a glue flap along its
first side, glued under the strip before it.

plan_sheets is one plain function: replace it with a better one if you like (nesting the pieces, choosing the
cuts), as long as it returns a Plan.
"""
from dataclasses import dataclass, field

import matplotlib
import numpy as np
import torch
from matplotlib.figure import Figure
from matplotlib.patches import Polygon

from spec import FLAP, SHEET, SHEET_BUDGET

MARGIN, GAP = 8.0, 4.0              # empty border of a sheet; space between pieces (mm)
STAGGER = 60.0                      # least distance along the tube between cuts of different strips (mm)
COLORS = [(0.122, 0.467, 0.706), (1.0, 0.498, 0.055), (0.173, 0.627, 0.173), (0.839, 0.153, 0.157),
          (0.580, 0.404, 0.741), (0.549, 0.337, 0.294), (0.890, 0.467, 0.761), (0.498, 0.498, 0.498)]


# -----------------------------------------------------------------------------
#                    As in HW 3.1 and 3.2: strips, unrolling, flaps
# -----------------------------------------------------------------------------

def tube_strips(S):
    """The planar-quad strips of a tube S: (N, M, 3) with closed profile -> (M, N, 2, 3)."""
    return torch.stack([S, torch.roll(S, -1, 1)], dim=2).transpose(0, 1)


def unroll(strip):
    """Flattens a planar-quad strip (N, 2, 3) into the plane, quad by quad,
    keeping all lengths. -> (N, 2, 2) numpy."""
    strip = strip.detach().numpy()
    flat = [np.array([[0.0, 0.0], [np.linalg.norm(strip[0, 1] - strip[0, 0]), 0.0]])]
    for i in range(len(strip) - 1):
        (a, b), (a2, b2) = flat[-1], strip[i]
        u = (b2 - a2) / np.linalg.norm(b2 - a2)                      # axes of the quad in 3D ...
        n = np.cross(u, strip[i + 1, 0] - a2)
        v = np.cross(n / np.linalg.norm(n), u)
        u_flat = (b - a) / np.linalg.norm(b - a)                     # ... and in the plane
        v_flat = np.array([-u_flat[1], u_flat[0]])
        d = strip[i + 1] - a2
        flat.append(a + (d @ u)[:, None] * u_flat + (d @ v)[:, None] * v_flat)
    return np.stack(flat)


def flap(flat, width):
    """Outer edge of the glue flap of an unrolled strip (N, 2, 2), on its first side
    (column 0): every ruling is prolonged by width. -> (N, 2)."""
    a, b = flat[:, 0], flat[:, 1]
    out = a - b
    return a + width * out / np.linalg.norm(out, axis=1, keepdims=True)


# -----------------------------------------------------------------------------
#                                 Pieces
# -----------------------------------------------------------------------------

@dataclass
class Piece:
    """One piece of paper: rings i0..i1 of strip j, flat (n, 2, 2). Coordinates on its sheet: x @ R.T + shift."""
    j: int
    i0: int
    i1: int
    flat: np.ndarray
    splice: bool = False
    label: str = ""
    sheet: int = 0
    R: np.ndarray = field(default_factory=lambda: np.eye(2))
    shift: np.ndarray = field(default_factory=lambda: np.zeros(2))

    def outline(self):
        """The cut outline (K, 2), in the piece's own coordinates."""
        pts = [flap(self.flat, FLAP), self.flat[::-1, 1]]
        if self.splice:
            pts.append(splice_tab(self.flat))
        return np.concatenate(pts)

    def placed(self, x):
        return x @ self.R.T + self.shift


def splice_tab(flat):
    """The two outer corners of the splice tab before the first ruling of a piece. (2, 2)"""
    t = (flat[0] - flat[1]).mean(0)
    t = FLAP * t / np.linalg.norm(t)
    return np.array([flat[0, 1] + t, flat[0, 0] + t])


def lowest_box(P):
    """The turn (degrees) that makes the bounding box of the points P (K, 2) lowest while it fits a sheet:
    (angle, height, width), or None if it never fits."""
    best = None
    for ang in np.arange(0.0, 180.0, 3.0):
        R = rotation(ang)
        w, h = np.ptp(P @ R.T, axis=0)
        if w <= SHEET[0] - 2 * MARGIN and h <= SHEET[1] - 2 * MARGIN and (best is None or h < best[1]):
            best = (ang, h, w)
    return best


def rotation(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s], [s, c]])


# -----------------------------------------------------------------------------
#                            Cutting and packing
# -----------------------------------------------------------------------------

def cut_strip(j, flat, s, taken, max_height):
    """Cuts strip j (unrolled, (N, 2, 2)) into pieces, each as long as fits a sheet (with a box at most max_height
    high). A cut is moved back until it is at least STAGGER from the cuts of the other strips (taken: their
    positions s along the tube, extended in place). -> [Piece]"""
    def fits(i0, i1):
        box = lowest_box(Piece(j, i0, i1, flat[i0:i1 + 1], i0 > 0).outline())
        return box is not None and (max_height is None or box[1] <= max_height)
    n, i0, pieces = len(flat) - 1, 0, []
    while i0 < n:
        if fits(i0, n):
            i1 = n
        else:
            lo, hi = i0 + 1, n                                 # the longest piece that fits, by bisection
            if not fits(i0, lo):
                raise ValueError(f"strip {j + 1}: a single quad does not fit on a sheet")
            while hi - lo > 1:
                mid = (lo + hi) // 2
                lo, hi = (mid, hi) if fits(i0, mid) else (lo, mid)
            i1 = lo
            while i1 > i0 + 2 and any(abs(s[i1] - t) < STAGGER for t in taken):
                i1 -= 1
            taken.append(float(s[i1]))
        pieces.append(Piece(j, i0, i1, flat[i0:i1 + 1], i0 > 0))
        i0 = i1
    return pieces


def pack(pieces):
    """Shelf packing: pieces sorted by height, placed left to right in rows, a new sheet when a row does not fit.
    Sets each piece's sheet, R and shift. -> number of sheets."""
    sheet, x, y, row = 0, MARGIN, MARGIN, 0.0
    for p in sorted(pieces, key=lambda p: -lowest_box(p.outline())[1]):
        ang, h, w = lowest_box(p.outline())
        p.R = rotation(ang)
        if x + w > SHEET[0] - MARGIN:
            x, y, row = MARGIN, y + row + GAP, 0.0
        if y + h > SHEET[1] - MARGIN:
            sheet, x, y, row = sheet + 1, MARGIN, MARGIN, 0.0
        p.sheet, p.shift = sheet, np.array([x, y]) - (p.outline() @ p.R.T).min(0)
        x, row = x + w + GAP, max(row, h)
    return sheet + 1


@dataclass
class Plan:
    pieces: list
    sheets: int
    cuts: int


def plan_sheets(S, max_heights=(None, 200.0, 150.0, 120.0, 90.0)):
    """Pieces of the lamp S (N, M, 3), cut and packed on sheets. Several limits on the height of a
    piece are tried (shorter pieces sometimes pack better). Among the plans within the sheet budget, the one with the
    fewest pieces wins (fewer pieces to cut and glue); if none fits the budget, the one with the fewest sheets."""
    S = torch.as_tensor(S).detach()
    X = S.mean(1).numpy()
    s = np.concatenate([[0.0], np.linalg.norm(np.diff(X, axis=0), axis=1).cumsum()])
    flats = [unroll(strip) for strip in tube_strips(S)]
    best = None
    for max_height in max_heights:
        try:
            taken, pieces = [], []
            for j, flat in enumerate(flats):
                pieces += cut_strip(j, flat, s, taken, max_height)
        except ValueError:
            continue
        for p in pieces:                                       # 1a, 1b, ...: strip 1, its first, second piece
            n = sum(q.j == p.j and q.i0 < p.i0 for q in pieces)
            p.label = f"{p.j + 1}" + ("abcdefghijklmnopqrstuvwxyz"[n] if n < 26 else f".{n + 1}")
        plan = Plan(pieces, pack(pieces), sum(p.splice for p in pieces))
        key = lambda p: (p.sheets > SHEET_BUDGET, p.sheets if p.sheets > SHEET_BUDGET else 0, len(p.pieces), p.sheets)
        if best is None or key(plan) < key(best):
            best = plan
    if best is None:
        raise ValueError("a strip does not fit on a sheet at all")
    return best


# -----------------------------------------------------------------------------
#                                  Export
# -----------------------------------------------------------------------------

CUT, SCORE, HINGE = (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)
# laser: pure red = cut, pure blue = fold (rulings: score, or switch off), pure green = dotted flap hinge (score)


def dashes(P, on=0.25, off=0.5):
    """The polyline P (K, 2) cut into dashes on mm long with gaps off mm: a list of short polylines. Real segments,
    not a dash style, which laser software often ignores."""
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    out, t = [], 0.0
    while t < s[-1]:
        u = np.linspace(t, min(t + on, s[-1]), 4)
        out.append(np.stack([np.interp(u, s, P[:, 0]), np.interp(u, s, P[:, 1])], 1))
        t += on + off
    return out


def draw_sheet(ax, plan, k, laser=False):
    """Sheet k of the plan on the matplotlib axes ax (1 unit = 1 mm). Printing: solid = cut, dashed = fold, strips
    tinted. Laser (laser=True): cut lines pure red, fold lines (rulings) pure blue, both thin and solid; the
    hinges of the flaps and tabs pure green and dotted (0.25 mm on, 0.5 mm off), to score them; labels black, no fills."""
    M = max([p.j for p in plan.pieces] or [0]) + 1
    if laser:
        cut, fold = dict(color=CUT, lw=0.1), dict(color=SCORE, lw=0.1)
    else:
        cut, fold = dict(color="black", lw=0.6), dict(color="black", lw=0.4, linestyle=(0, (3, 2)))
    fill = (lambda *a, **kw: None) if laser else (lambda P, fc: ax.add_patch(Polygon(P, closed=True, fc=fc, ec="none")))

    def hinge(P):                                                         # where a flap or a tab folds off the body
        if laser:
            for d in dashes(P):
                ax.plot(*d.T, color=HINGE, lw=0.1)
        else:
            ax.plot(*P.T, **fold)
    for p in (p for p in plan.pieces if p.sheet == k):
        f = p.placed(p.flat)
        a, b, edge = f[:, 0], f[:, 1], p.placed(flap(p.flat, FLAP))
        fill(np.concatenate([a, b[::-1]]), (*COLORS[p.j % len(COLORS)], 0.25))
        fill(np.concatenate([edge, a[::-1]]), (*COLORS[(p.j - 1) % M % len(COLORS)], 0.6))
        out = [edge, b[::-1]] + ([p.placed(splice_tab(p.flat))] if p.splice else [])
        ax.plot(*np.concatenate(out + [edge[:1]]).T, **cut)                  # the outline, in one closed path
        for i in range(1, len(a) - 1):
            ax.plot(*np.stack([a[i], edge[i]]).T, **cut)                     # flap teeth
            ax.plot(*f[i].T, **fold)                                          # rulings
        hinge(a)                                                              # flap hinge
        if p.splice:
            fill(np.concatenate([f[0], p.placed(splice_tab(p.flat))]), (1, 0, 0, 0.5))
            hinge(f[0])                                                       # splice tab hinge
        ax.text(*f[:2].mean((0, 1)), p.label, ha="center", va="center", fontsize=10, weight="bold")
        ax.text(*(f[-2:].mean((0, 1))), f"{p.j + 1}", ha="center", va="center", fontsize=6)
    ax.plot([MARGIN, MARGIN + 100], [4, 4], color="black", lw=1.5)
    ax.text(MARGIN + 104, 4, "100 mm", va="center", fontsize=7)
    legend = "red = cut, blue = fold, green = flap hinge" if laser else "print at 100 %: solid = cut, dashed = fold"
    ax.text(SHEET[0] - MARGIN, 4, f"sheet {k + 1} of {plan.sheets}, {legend}; the flap of strip k goes under strip k-1, "
            "the tab under the piece before", ha="right", va="center", fontsize=7)


def sheet_figure(laser=False):
    fig = Figure(figsize=(SHEET[0] / 25.4, SHEET[1] / 25.4))
    if laser:
        fig.patch.set_visible(False)                                      # no background rectangle to engrave
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, SHEET[0]); ax.set_ylim(0, SHEET[1]); ax.axis("off")
    return fig, ax


def export_pdf(plan, path, laser=False):
    """The sheets at full scale, one page each: print at 100 % (check the 100 mm bar). Solid: cut. Dashed: fold.
    Each strip has a colour; its flap (darker) goes under the strip before it, and a splice tab (red) under the
    piece before it of the same strip. laser=True: for a laser cutter (see draw_sheet)."""
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(path) as pdf, matplotlib.rc_context({"lines.scale_dashes": False}):
        for k in range(plan.sheets):
            fig, ax = sheet_figure(laser)
            draw_sheet(ax, plan, k, laser)
            pdf.savefig(fig)


def export_svg(plan, stem, laser=True):
    """One SVG per sheet, stem_sheet1.svg, ...: for laser cutters (red = cut, blue = fold, green = flap hinge), at
    full scale."""
    paths = []
    with matplotlib.rc_context({"lines.scale_dashes": False, "svg.fonttype": "path"}):
        for k in range(plan.sheets):
            fig, ax = sheet_figure(laser)
            draw_sheet(ax, plan, k, laser)
            paths.append(f"{stem}_sheet{k + 1}.svg")
            fig.savefig(paths[-1])
    return paths


def export_obj(S, path, title="lamp"):
    """The tube as quads, at full precision: the format of check_lamp.py."""
    S = torch.as_tensor(S).detach().numpy()
    N, M, _ = S.shape
    with open(path, "w") as f:
        f.write(f"# {title}\n# units mm, z up, ground at z = 0; see spec.json\n")
        for p in S.reshape(-1, 3):
            f.write("v %.17g %.17g %.17g\n" % tuple(p))
        f.write("g tube\n")
        for i in range(N - 1):
            for j in range(M):
                a, b = i * M + j + 1, i * M + (j + 1) % M + 1
                f.write(f"f {a} {b} {b + M} {a + M}\n")
