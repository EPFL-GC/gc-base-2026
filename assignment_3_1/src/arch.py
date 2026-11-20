import matplotlib
import numpy as np
import torch
from matplotlib.figure import Figure
from matplotlib.patches import Polygon
from scipy.interpolate import CubicSpline

from curves import vertex_tangents
from strips import monge_surface, ruling_intersections

# Provided helpers for the paper arch (do not edit): directrix, tube, fold check,
# unrolling and PDF export. The geometry itself comes from your own functions.

Z = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)


def arch_curve(C, N=30):
    """Spline through the control points C: (K, 3), with vertical tangents at both
    ends, sampled at N vertices. -> X: (N, 3)."""
    C = np.asarray(C, dtype=float)
    u = np.concatenate([[0], np.linalg.norm(np.diff(C, axis=0), axis=1).cumsum()])
    spline = CubicSpline(u, C, bc_type=((1, [0, 0, 1]), (1, [0, 0, -1])))
    return torch.tensor(spline(np.linspace(0, u[-1], N)))


def arch_tube(X, radius, angle=0.0):
    """Monge surface with a closed triangular profile around X (a tube), cut horizontally at both
    ends so that it stands on a table. -> S: (N, 3, 3)."""
    T = torch.cat([Z[None], vertex_tangents(X)[1:-1], -Z[None]])
    a = angle + torch.arange(3) * 2 * torch.pi / 3
    P0 = X[0] + radius * torch.stack([torch.cos(a), torch.sin(a), 0 * a], dim=1)
    return monge_surface(X, T, P0)


def tube_strips(S):
    """The planar-quad strips of a tube S: (N, M, 3) with closed profile -> (M, N, 2, 3)."""
    return torch.stack([S, torch.roll(S, -1, 1)], dim=2).transpose(0, 1)


def folds(strip):
    """True for the quads of a strip (N, 2, 3) whose two rulings cross inside the
    strip, i.e. the strip reaches its edge of regression. -> (N-1,) bool."""
    X, W = strip[:, 0], strip[:, 1] - strip[:, 0]
    width = W.norm(dim=1)
    s = ruling_intersections(X, W)                                   # along ruling i
    r = ruling_intersections(X.flip(0), W.flip(0)).flip(0)           # along ruling i+1
    return (s > 0) & (s < width[:-1]) & (r > 0) & (r < width[1:])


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


A3 = (420.0, 297.0)                                                  # sheet size in mm (landscape)


def flap(flat, width):
    """Outer edge of the glue flap of an unrolled strip (N, 2, 2), on its first side
    (column 0): every ruling is prolonged by width. -> (N, 2)."""
    a, b = flat[:, 0], flat[:, 1]
    out = a - b
    return a + width * out / np.linalg.norm(out, axis=1, keepdims=True)


def layout(flats, scale, flap_width=6.0, closed=True, sheet=A3, margin=8.0):
    """Places the unrolled strips (list of (N, 2, 2), model units) on one sheet, in mm.
    Strip k has its flap on its first side, glued under strip k-1; with an open
    profile, strip 0 has none. Each strip is turned to lie along the sheet, and the
    strips are placed in rows. -> (pieces, fits): pieces is a list of (strip (N, 2, 2),
    flap edge (N, 2) or None) in mm, fits is False if they overflow the sheet."""
    pieces, x, y, row, fits = [], margin, margin, 0.0, True
    for k, flat in enumerate(flats):
        P = flat * scale
        O = flap(P, flap_width) if closed or k > 0 else None
        pts = np.concatenate([P.reshape(-1, 2)] + ([O] if O is not None else []))
        c = pts.mean(0)
        R = np.linalg.svd(pts - c)[2]                                  # long axis along x ...
        R[1] *= np.sign(np.linalg.det(R))                              # ... without mirroring
        move = lambda Q: (Q - c) @ R.T
        lo, size = move(pts).min(0), np.ptp(move(pts), axis=0)
        if x + size[0] > sheet[0] - margin:                            # next row
            x, y, row = margin, y + row + margin, 0.0
        shift = np.array([x, y]) - lo
        pieces.append((move(P) + shift, None if O is None else move(O) + shift))
        fits &= x + size[0] <= sheet[0] - margin and y + size[1] <= sheet[1] - margin
        x, row = x + size[0] + margin, max(row, size[1])
    return pieces, fits


def export_pdf(pieces, path, colors=None, sheet=A3):
    """Writes the pieces of layout() to a PDF of the size of the sheet: print it at
    100 % scale. Solid: cut. Dashed: fold. Strips are numbered from 1, in their first
    quad, and each glued edge is marked there with the number of the strip it meets
    and an arrow along the strip: glue edges whose marks name each other, with the
    arrows pointing the same way. colors: one (r, g, b) per strip, to tint each strip
    and the flap that goes under it; None for black and white."""
    mm = 72 / 25.4                                   # points per mm
    fig = Figure(figsize=(sheet[0] / 25.4, sheet[1] / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])                  # one unit = one mm
    ax.set_xlim(0, sheet[0]); ax.set_ylim(0, sheet[1]); ax.axis("off")
    cut = dict(color="black", lw=0.3 * mm, solid_joinstyle="round")
    fold = dict(color="black", lw=0.2 * mm, linestyle=(0, (2 * mm, 1.5 * mm)))
    tint = lambda k: 0.75 + 0.25 * np.array(colors[k % len(colors)])
    M = len(pieces)

    def mark(edge, other, neighbor):                 # in the first quad, along the edge
        mid, inward = (edge[0] + edge[1]) / 2, (other[0] + other[1] - edge[0] - edge[1]) / 2
        t = edge[1] - edge[0]
        angle, arrow = np.degrees(np.arctan2(t[1], t[0])), "\u2192"
        if abs(angle) > 90:                          # keep the text upright
            angle, arrow = angle - 180 * np.sign(angle), "\u2190"
        x, y = mid + 3.5 * inward / np.linalg.norm(inward)
        ax.text(x, y, f"{arrow} {neighbor + 1}", rotation=angle, rotation_mode="anchor",
                ha="center", va="center", fontsize=9)

    with matplotlib.rc_context({"lines.scale_dashes": False}):
        for k, (P, O) in enumerate(pieces):
            a, b = P[:, 0], P[:, 1]
            if colors is not None:
                ax.add_patch(Polygon(np.concatenate([a, b[::-1]]), closed=True, lw=0, fc=tint(k)))
                if O is not None:                    # the flap goes under the previous strip
                    ax.add_patch(Polygon(np.concatenate([a, O[::-1]]), closed=True, lw=0, fc=tint(k - 1)))
            outline = np.concatenate([a if O is None else O, b[::-1], (a if O is None else O)[:1]])
            ax.plot(*outline.T, **cut)
            if O is not None:                        # flap: cut along the prolonged rulings, fold along a
                for i in range(1, len(a) - 1):
                    ax.plot(*np.stack([a[i], O[i]]).T, **cut)
                ax.plot(*a.T, **fold)
                mark(a, b, (k - 1) % M)              # edge glued to the previous strip ...
            for i in range(1, len(P) - 1):
                ax.plot(*P[i].T, **fold)
            if k + 1 < M or pieces[0][1] is not None:    # ... and to the next one
                mark(b, a, (k + 1) % M)
            ax.text(*P[:2].mean((0, 1)), str(k + 1), ha="center", va="center", fontsize=14, weight="bold")
        fig.savefig(path)
