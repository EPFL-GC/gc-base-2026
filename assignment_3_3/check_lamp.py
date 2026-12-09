"""Checks a lamp against the rules of the challenge. This is the grader: the same code for you and for us.

    python check_lamp.py my_lamp.obj                          # "OK", or one line per problem
    python check_lamp.py my_lamp.obj --design design.json     # also checks the sheet count
    python check_lamp.py my_lamp.obj -v                       # also prints the measures (mass, margins, ...)

Only numpy and scipy are needed. The scene (bulb, stand area, table, paper) comes from spec.json, next to this file (or from the
file named by the environment variable HW3_SPEC).

The lamp is an OBJ in world coordinates (mm, z up, ground at z = 0), as written by the design tool:
  - the tube: quad faces that form a grid, rings x strips, with a closed or an open profile (nothing else).
Planarity is checked to about 1e-9 of the quad size, so the OBJ must be written at full precision (the tool does).

FAIL: the lamp breaks a rule. WARN: allowed, but risky, or outside the suggested design space.
The mass model, which your mass_com must reproduce, is in mass_com below.
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, QhullError

SPEC = json.loads(Path(os.environ.get("HW3_SPEC") or Path(__file__).parent / "spec.json").read_text())
BULB, STAND, TABLE, PAPER, TOL = SPEC["bulb"], SPEC["stand_area"], SPEC["table"], SPEC["paper"], SPEC["checks"]
RHO = PAPER["gsm"] * 1e-6                                   # g / mm^2


# ----------------------------------------------------------------------------- reading the OBJ

def read_obj(path):
    """Vertices (V, 3), faces [[i, ...]], and the coordinate quantum: half a unit of the last decimal written (0 if
    the file uses exponents)."""
    V, faces, decimals = [], [], 0
    for line in Path(path).read_text().splitlines():
        w = line.split()
        if not w:
            continue
        if w[0] == "v":
            V.append([float(x) for x in w[1:4]])
            for x in w[1:4]:
                if "." in x and "e" not in x.lower():
                    decimals = max(decimals, len(x.split(".")[1]))
        elif w[0] == "f":
            idx = [int(t.split("/")[0]) for t in w[1:]]
            faces.append([i - 1 if i > 0 else len(V) + i for i in idx])
    return np.array(V, dtype=float).reshape(-1, 3), faces, (0.5 * 10.0**-decimals if decimals else 0.0)


def grids(faces):
    """Splits the quads into connected parts and recovers each part's grid: a list of (index array (N, M), closed),
    rings along the first axis, or raises ValueError with the reason."""
    for k, f in enumerate(faces):
        if len(f) != 4 or len(set(f)) != 4:
            raise ValueError(f"face {k} has {len(set(f))} distinct corners: every face of the tube must be a quad")
    edge_faces = {}
    for q, f in enumerate(faces):
        for k in range(4):
            edge_faces.setdefault(frozenset((f[k], f[(k + 1) % 4])), []).append(q)
    for e, qs in edge_faces.items():
        if len(qs) > 2:
            raise ValueError(f"the edge between vertices {sorted(e)} belongs to {len(qs)} faces")
    seen, out = set(), []
    for q0 in range(len(faces)):
        if q0 in seen:
            continue
        coords = {q0: dict(zip(faces[q0], [(0, 0), (0, 1), (1, 1), (1, 0)]))}
        stack = [q0]
        while stack:                       # unfold the quads one by one, reflecting across each shared edge
            q = stack.pop()
            f, c = faces[q], coords[q]
            for k in range(4):
                u, v, fu, fv = f[k], f[(k + 1) % 4], f[(k - 1) % 4], f[(k + 2) % 4]
                for g in edge_faces[frozenset((u, v))]:
                    if g in coords:
                        continue
                    G = faces[g]
                    ku, kv = G.index(u), G.index(v)
                    gu = G[(ku - 1) % 4] if G[(ku + 1) % 4] == v else G[(ku + 1) % 4]
                    gv = G[(kv - 1) % 4] if G[(kv + 1) % 4] == u else G[(kv + 1) % 4]
                    cu, cv = np.array(c[u]), np.array(c[v])
                    coords[g] = {u: c[u], v: c[v], gu: tuple(2 * cu - c[fu]), gv: tuple(2 * cv - c[fv])}
                    stack.append(g)
        seen |= coords.keys()
        out.append(_grid(faces, coords, len(out)))
    return out


def _grid(faces, coords, part):
    where = {}                                              # vertex -> every grid position it was given
    for c in coords.values():
        for v, ij in c.items():
            where.setdefault(v, set()).add(ij)
    shifts = {(a[0] - b[0], a[1] - b[1]) for s in where.values() for a in s for b in s if a != b}
    period = min(shifts, key=lambda d: abs(d[0]) + abs(d[1]), default=None)
    bad = ValueError(f"part {part} is not a quad grid (rings x strips)")
    if period is not None:                                  # the profile is closed: the grid wraps around
        if period[0] != 0 and period[1] != 0 or any(d[0] * period[1] != d[1] * period[0] or
                                                    (d[0] + d[1]) % (period[0] + period[1]) for d in shifts):
            raise bad
        axis, p = (1, abs(period[1])) if period[0] == 0 else (0, abs(period[0]))
    pos = {}
    for v, s in where.items():
        i, j = min(s)
        if period is not None:
            i, j = (i, j % p) if axis == 1 else (j, i % p)  # rings along the first axis
        pos[v] = (i, j)
    I = np.array(list(pos.values()))
    I -= I.min(0)
    n, m = I.max(0) + 1
    if period is None and n < m:                            # open profile: the longer side runs along the tube
        I, (n, m) = I[:, ::-1], (m, n)
    closed = period is not None
    idx = -np.ones((n, m), dtype=int)
    for v, (i, j) in zip(pos, I):
        if idx[i, j] != -1:
            raise bad
        idx[i, j] = v
    if (idx < 0).any() or len(coords) != (n - 1) * (m if closed else m - 1):
        raise bad
    cells = {frozenset(f) for f in (faces[q] for q in coords)}
    for i in range(n - 1):
        for j in range(m if closed else m - 1):
            if frozenset(idx[[i, i, i + 1, i + 1], [j, (j + 1) % m, (j + 1) % m, j]]) not in cells:
                raise bad
    return idx, closed


# ----------------------------------------------------------------------------- geometry helpers (vectorized)

def dot(a, b):
    return (a * b).sum(-1)


def norm(a):
    return np.sqrt(dot(a, a))


def seg_point(P, A, B):
    """Closest point to P on the segments AB."""
    d = B - A
    t = np.clip(dot(P - A, d) / np.maximum(dot(d, d), 1e-300), 0.0, 1.0)
    return A + t[..., None] * d


def in_triangle(Q, A, B, C, n):
    """Q (in the plane of the triangle ABC with normal n) inside or on the triangle."""
    return (dot(np.cross(B - A, Q - A), n) >= 0) & (dot(np.cross(C - B, Q - B), n) >= 0) & (dot(np.cross(A - C, Q - C), n) >= 0)


def point_triangle(P, A, B, C):
    """Closest points to P on the triangles ABC (all broadcast)."""
    n = np.cross(B - A, C - A)
    Q = P - (dot(P - A, n) / np.maximum(dot(n, n), 1e-300))[..., None] * n
    edges = np.stack(np.broadcast_arrays(seg_point(P, A, B), seg_point(P, B, C), seg_point(P, C, A)))
    k = np.argmin(norm(edges - P), axis=0)
    best = np.take_along_axis(edges, k[None, ..., None], 0)[0]
    return np.where((in_triangle(Q, A, B, C, n) & (dot(n, n) > 0))[..., None], Q, best)


def seg_seg(P1, Q1, P2, Q2):
    """Distances between the segments P1Q1 and P2Q2 (Ericson, Real-Time Collision Detection, 5.1.9)."""
    d1, d2, r = Q1 - P1, Q2 - P2, P1 - P2
    a, e, f = dot(d1, d1), dot(d2, d2), dot(d2, r)
    c, b = dot(d1, r), dot(d1, d2)
    den = a * e - b * b
    s = np.where(den > 1e-12 * a * e, np.clip((b * f - c * e) / np.where(den > 0, den, 1.0), 0, 1), 0.0)
    t = (b * s + f) / e
    s = np.where(t < 0, np.clip(-c / a, 0, 1), np.where(t > 1, np.clip((b - c) / a, 0, 1), s))
    t = np.clip(t, 0, 1)
    return norm(P1 + s[..., None] * d1 - P2 - t[..., None] * d2)


def seg_triangle(P, Q, A, B, C, eps=1e-9):
    """Does the open segment PQ cross the inside of the triangle ABC? (Moller-Trumbore, strict)"""
    d, e1, e2 = Q - P, B - A, C - A
    h = np.cross(d, e2)
    det = dot(e1, h)
    ok = np.abs(det) > 1e-12 * norm(d) * norm(e1) * norm(e2)
    inv = 1.0 / np.where(ok, det, 1.0)
    s = P - A
    u = dot(s, h) * inv
    q = np.cross(s, e1)
    v, t = dot(d, q) * inv, dot(e2, q) * inv
    return ok & (u > eps) & (v > eps) & (u + v < 1 - eps) & (t > eps) & (t < 1 - eps)


def seg_box(P, Q, lo, hi):
    """Does the segment PQ meet the box [lo, hi]? (slabs)"""
    d = Q - P
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo - P) / d, (hi - P) / d
    flat = d == 0
    inside = (P >= lo) & (P <= hi)
    tmin = np.where(flat, np.where(inside, -np.inf, np.inf), np.minimum(t1, t2)).max(-1)
    tmax = np.where(flat, np.where(inside, np.inf, -np.inf), np.maximum(t1, t2)).min(-1)
    return (tmin <= tmax) & (tmax >= 0) & (tmin <= 1)


def triangle_box_distance(A, B, C, lo, hi):
    """Exact distances between the triangles ABC (K, 3) and the box [lo, hi]: 0 if they meet."""
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    bedges = np.array([(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1])
    T = np.stack([A, B, C], 1)                                               # (K, 3, 3)
    E0, E1 = T, np.roll(T, -1, 1)                                            # triangle edges (K, 3, 3)
    d = [norm(np.maximum(np.maximum(lo - T, T - hi), 0)).min(1)]           # triangle corners to the box
    P = corners[None]                                                        # box corners to the triangles
    d.append(norm(point_triangle(P, A[:, None], B[:, None], C[:, None]) - P).min(1))
    S0, S1 = corners[bedges[:, 0]], corners[bedges[:, 1]]                    # edges to edges
    d.append(seg_seg(E0[:, :, None], E1[:, :, None], S0[None, None], S1[None, None]).min((1, 2)))
    meet = seg_box(E0, E1, lo, hi).any(1) | seg_triangle(S0[None], S1[None], A[:, None], B[:, None], C[:, None], eps=0.0).any(1)
    return np.where(meet, 0.0, np.min(d, axis=0))


def hull2d(P):
    """Convex hull of 2D points, counter-clockwise (monotone chain)."""
    P = sorted(map(tuple, np.round(P, 12)))
    if len(P) < 3:
        return np.array(P)
    def half(pts):
        h = []
        for p in pts:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(p)
        return h
    lower, upper = half(P), half(P[::-1])
    return np.array(lower[:-1] + upper[:-1])


def margin_in_hull(p, H):
    """Signed distance of the 2D point p to the boundary of the convex hull H (ccw): positive inside. Also the
    outward unit normal of the nearest edge (the direction to which it is closest to leaving)."""
    if len(H) < 3:
        if len(H) == 0:
            return -np.inf, np.zeros(2)
        Q = seg_point(p, H[0], H[-1])
        return -float(norm(p - Q)), (p - Q) / max(float(norm(p - Q)), 1e-300)
    E = np.roll(H, -1, 0) - H
    n = np.stack([E[:, 1], -E[:, 0]], 1) / norm(E)[:, None]                 # outward normals
    s = dot(p - H, n)                                                        # > 0: outside that edge
    k = int(np.argmax(s))
    if s[k] <= 0:
        return -float(s[k]), n[k]
    Q = seg_point(p, H, H + E)
    j = int(np.argmin(norm(p - Q)))
    v = p - Q[j]                                                             # from the nearest point of the hull
    return -float(norm(v)), v / max(float(norm(v)), 1e-300)


def down_in_cone(U, eps=1e-10):
    """Is the downward vertical d = -z strictly inside the cone C spanned by the unit vectors U (K, 3)?
    -> (margin, n). margin: the signed angle (degrees) from d to the boundary of C, > 0 inside (gravity may then tilt
    by that much in any direction and stay inside), 0 on the boundary, < 0 outside (minus the angle from d to C).
    n (3,): the way the ball leaves, or would leave first: the outward normal of the nearest face of C when d is
    inside, the free direction d - proj_C(d) when outside; zero when C is all of space (the ball is caged: margin 90) or d is on
    its boundary.
    Inside: the faces of C are the facets through the origin of the convex hull of U and the origin; a face
    n . x <= 0 is at the angle asin(n_z) from d. Outside: proj_C(d) by project_to_cone."""
    d = np.array([0.0, 0.0, -1.0])
    U = np.unique(np.round(np.asarray(U, float).reshape(-1, 3), 12), axis=0)
    if len(U) >= 3 and np.linalg.svd(U, compute_uv=False)[2] > 1e-9:    # else flat: C has no interior
        try:
            H = ConvexHull(np.vstack([U, np.zeros(3)]))
            N, off = H.equations[:, :3], H.equations[:, 3]            # outward: n . x + off <= 0 inside
            faces = np.flatnonzero(np.abs(off) <= eps)
            if len(faces) == 0:                                       # origin strictly inside the hull
                return 90.0, np.zeros(3)
            k = faces[np.argmin(N[faces, 2])]
            if N[k, 2] > 0:
                return math.degrees(math.asin(min(N[k, 2], 1.0))), N[k]
        except QhullError:
            pass
    p = project_to_cone(U, d)                                         # the direction of C nearest to d
    if not p.any():                                                   # d at 90 degrees or more from all of C
        return -90.0, d
    out = d - (d @ p) * p                                             # the part of d away from p
    if norm(out) < 1e-12:                                             # d on the boundary of C
        return 0.0, np.zeros(3)
    return -math.degrees(math.atan2(norm(out), d @ p)), out / norm(out)


def project_to_cone(U, d):
    """The unit direction of the cone spanned by the unit vectors U (K, 3) nearest to the unit vector d, d not
    inside it (zero if every direction of the cone is at 90 degrees or more from d). The nearest point lies on the ray
    of a generator or on the face spanned by two: of those projections with non-negative coefficients (each a
    direction of the cone), the one closest in angle to d. Generators reduced to the extreme ones first (the hull
    vertices)."""
    if len(U) == 0:
        return np.zeros(3)
    U = np.unique(np.round(U, 12), axis=0)
    try:
        if len(U) > 3:
            V = ConvexHull(np.vstack([U, np.zeros(3)])).vertices
            U = U[V[V < len(U)]]
    except QhullError:
        pass
    a = U @ d
    cands = [U[a > 0]]                                                # the rays
    i, j = np.triu_indices(len(U), 1)
    g = np.sum(U[i] * U[j], axis=1)
    det = 1.0 - g * g
    ok = det > 1e-12
    i, j, g, det = i[ok], j[ok], g[ok], det[ok]
    al, be = (a[i] - g * a[j]) / det, (a[j] - g * a[i]) / det
    ok = (al >= 0) & (be >= 0) & (al + be > 0)
    cands.append(al[ok, None] * U[i[ok]] + be[ok, None] * U[j[ok]])  # the faces
    P = np.concatenate(cands)
    P = P[norm(P) > 1e-12]
    if len(P) == 0:
        return np.zeros(3)
    P = P / norm(P)[:, None]
    k = int(np.argmax(P @ d))
    return P[k] if P[k] @ d > 0 else np.zeros(3)

def heading(n):
    """A direction in the plane, in words."""
    x, y = n
    return f"towards {'+' if x >= 0 else '-'}x" if abs(x) >= abs(y) else f"towards {'+' if y >= 0 else '-'}y"


# ----------------------------------------------------------------------------- the lamp as faces

class Lamp:
    """The faces of a lamp: parts (S (N, M, 3), closed), with labels."""

    def __init__(self, parts):
        self.parts = [(np.asarray(S, float), bool(c)) for S, c in parts]
        tri, lab = [], []
        for p, (S, closed) in enumerate(self.parts):
            N, M, _ = S.shape
            for i in range(N - 1):
                for j in range(M if closed else M - 1):
                    a, b, c, d = S[i, j], S[i, (j + 1) % M], S[i + 1, (j + 1) % M], S[i + 1, j]
                    tri += [(a, b, c), (a, c, d)]
                    lab += [(p, i, j, (i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j))] * 2
        self.T = np.array(tri).reshape(-1, 3, 3)
        self.labels = lab
        self.V = np.concatenate([S.reshape(-1, 3) for S, _ in self.parts])

    def where(self, k):
        l = self.labels[k]
        return (f"part {l[0]}, " if len(self.parts) > 1 else "") + f"ring {l[1]}, strip {l[2]}"

    def adjacent(self, a, b):
        """Do the triangles a and b share a corner?"""
        A, B = self.T[a], self.T[b]
        return (norm(A[:, None] - B[None]) == 0).any()


# ----------------------------------------------------------------------------- mass

def mass_com(lamp, bulb=True):
    """The mass model (g, mm), which your mass_com must reproduce:
      - every quad (a, b, c, d) = (S[i, j], S[i, j+1], S[i+1, j+1], S[i+1, j]) is the two triangles (a, b, c) and
        (a, c, d), each of mass RHO * area at its centroid;
      - one flap per seam, the lines j along the tube where two strips meet (all of them for a closed profile,
        j = 1 .. M-2 for an open one): each segment S[i, j] S[i+1, j] adds RHO * flap_width * length at its midpoint;
      - the ball: its mass at the bulb centre.
    -> total mass, centre of mass (3,)."""
    m, c = [], []
    def add(mass, at):
        m.append(np.ravel(mass))
        c.append(np.reshape(at, (-1, 3)))
    w = PAPER["flap_width"]
    for S, closed in lamp.parts:
        A, B = S[:-1], S[1:]
        A2, B2 = np.roll(A, -1, 1), np.roll(B, -1, 1)
        if not closed:
            A, B, A2, B2 = A[:, :-1], B[:, :-1], A2[:, :-1], B2[:, :-1]
        for X, Y, Z in ((A, A2, B2), (A, B2, B)):
            add(RHO * 0.5 * norm(np.cross(Y - X, Z - X)), (X + Y + Z) / 3)
        seams = S if closed else S[:, 1:-1]
        add(RHO * w * norm(seams[1:] - seams[:-1]), (seams[1:] + seams[:-1]) / 2)
    if bulb:
        add(BULB["mass"], np.array(BULB["center"]))
    m, c = np.concatenate(m), np.concatenate(c)
    return float(m.sum()), (m[:, None] * c).sum(0) / m.sum()


# ----------------------------------------------------------------------------- the checks

def folded_quads(S, closed=True):
    """True for the quads (S[i, j], S[i, j+1], S[i+1, j+1], S[i+1, j]) whose two rulings (the ring edges) cross
    inside the quad: there the strip folds over. -> (N-1, M) bool (M-1 columns for an open profile)"""
    S = np.asarray(S, float)
    M = S.shape[1]
    J = np.arange(M if closed else M - 1)
    a, b, c, d = S[:-1, J], S[:-1, (J + 1) % M], S[1:, (J + 1) % M], S[1:, J]
    n = np.cross(c - a, d - b)
    s1, s2 = dot(np.cross(b - a, d - a), n), dot(np.cross(b - a, c - a), n)    # the rulings ab and dc cross
    s3, s4 = dot(np.cross(c - d, a - d), n), dot(np.cross(c - d, b - d), n)
    return (s1 * s2 < 0) & (s3 * s4 < 0)


def check_shape(lamp, quantum, out, measures):
    """Quads planar, strips not folded, bands conical (cone-net), one piece; a triangular profile expected."""
    if len(lamp.parts) > TOL["max_parts"]:
        out.append(f"FAIL {len(lamp.parts)} separate parts: the lamp must be one piece")
    for p, (S, closed) in enumerate(lamp.parts):
        name = f"part {p}, " if len(lamp.parts) > 1 else ""
        N, M, _ = S.shape
        if closed and M != 3:
            out.append(f"WARN {name}the profile has {M} corners: a triangle (3) is expected to be the stiffest tube, proceed at your own risk!")
        J = np.arange(M if closed else M - 1)
        a, b, c, d = S[:-1, J], S[:-1, (J + 1) % M], S[1:, (J + 1) % M], S[1:, J]
        L = np.maximum(norm(c - a), norm(d - b))
        tol = np.maximum(TOL["planarity"] * L, 10 * quantum)
        n = np.cross(c - a, d - b)
        off = np.abs(dot(b - a, n)) / np.maximum(norm(n), 1e-300)     # distance between the two diagonals
        bad = off > tol
        if bad.any():
            i, j = np.unravel_index(np.argmax(off / tol), off.shape)
            out.append(f"FAIL quad not planar: {name}ring {i}, strip {j}, off by {off[i, j]:.1e} mm "
                       f"(allowed {tol[i, j]:.0e}){f'; {bad.sum()} such quads' if bad.sum() > 1 else ''}")
        fold = folded_quads(S, closed)
        if fold.any():
            i, j = np.argwhere(fold)[0]
            out.append(f"FAIL strip folds over: {name}ring {i}, strip {j}{f'; {fold.sum()} such quads' if fold.sum() > 1 else ''}")
        # conical bands: the ridge lines of each band meet in one point (or are parallel) iff every two are coplanar
        A, D = S[:-1], S[1:] - S[:-1]                                    # ridge j of band i: A[i, j] + t D[i, j]
        Dl = norm(D)
        worst, where = 0.0, None
        for j in range(M):
            for k in range(j + 2, M):
                if closed and (k - j) % M in (1, M - 1):
                    continue
                gap = A[:, k] - A[:, j]
                off = np.abs(dot(np.cross(D[:, j], gap), D[:, k])) / (Dl[:, j] * Dl[:, k])
                tol = np.maximum(TOL["planarity"] * np.maximum(norm(gap), Dl[:, j]), 10 * quantum) * (1 + norm(gap) / np.minimum(Dl[:, j], Dl[:, k]))
                r = off / tol
                if r.max() > worst:
                    worst, where = r.max(), (int(np.argmax(r)), off[np.argmax(r)])
        if worst > 1:
            out.append(f"WARN {name}band {where[0]} not conical: its ridge lines do not meet in one point (off by {where[1]:.1e} mm). "
                       "The strips are developable, but the tube is not a cone-net")


def check_directrix(lamp, out, measures):
    """The directrix is not a planar curve. The OBJ has no directrix, so its stand-in is the centre line of the tube,
    the mean of each ring: its width across its best-fitting plane (the plane of the least principal axis) must be
    at least nonplanar_min."""
    C = np.concatenate([S.mean(1) for S, _ in lamp.parts])
    C = C - C.mean(0)
    d = C @ np.linalg.svd(C, full_matrices=False)[2][-1]
    w = float(d.max() - d.min())
    measures["nonplanar_width"] = w
    if w < TOL["nonplanar_min"]:
        out.append(f"FAIL the directrix is (nearly) planar: the centres of the rings fit in a slab {w:.1f} mm thick; "
                   f"they must spread at least {TOL['nonplanar_min']:.0f} mm out of any plane")


def check_self(lamp, out):
    """No two faces of the paper cross (faces that share a corner are not compared)."""
    T = lamp.T
    lo, hi = T.min(1), T.max(1)
    i, j = np.triu_indices(len(T), 1)
    keep = ((lo[i] <= hi[j]) & (lo[j] <= hi[i])).all(1)
    i, j = i[keep], j[keep]
    if len(i) == 0:
        return
    shared = (norm(T[i][:, :, None] - T[j][:, None]) == 0).any((1, 2))
    i, j = i[~shared], j[~shared]
    A, B = T[i], T[j]
    hit = np.zeros(len(i), bool)
    for X, Y in ((A, B), (B, A)):
        for e in range(3):
            hit |= seg_triangle(X[:, e], X[:, (e + 1) % 3], Y[:, 0], Y[:, 1], Y[:, 2])
    if hit.any():
        k = np.argmax(hit)
        out.append(f"FAIL the paper crosses itself: {lamp.where(i[k])} and {lamp.where(j[k])}"
                   f"{f'; {hit.sum()} such pairs of faces' if hit.sum() > 1 else ''}")


def check_ground(lamp, out, measures):
    """Touches the ground only inside the stand area, nothing below the ground. -> the floor contacts (K, 2)."""
    V = lamp.V
    z = V[:, 2]
    if (z < -TOL["ground_contact"]).any():
        k = np.argmin(z)
        out.append(f"FAIL below the ground: a corner at z = {z[k]:.1f} mm")
    C = np.unique(V[z <= TOL["ground_contact"], :2], axis=0)
    if len(C) == 0:
        out.append("FAIL does not touch the ground")
        return C
    r = norm(C - np.array(STAND["center"][:2])) - STAND["radius"]
    if r.max() > 1e-6:
        out.append(f"FAIL touches the ground outside the stand area: {r.max():.1f} mm outside")
    measures["contacts"] = len(C)
    return C


def check_table(lamp, out, measures):
    lo, hi = np.array(TABLE["min"]), np.array(TABLE["max"])
    T = lamp.T
    near = ((T.min(1) <= hi + TOL["table_warn"]) & (T.max(1) >= lo - TOL["table_warn"])).all(1)
    if not near.any():
        measures["table_clearance"] = float(norm(np.maximum(np.maximum(lo - lamp.V, lamp.V - hi), 0)).min())
        return
    k = np.flatnonzero(near)
    d = triangle_box_distance(T[k, 0], T[k, 1], T[k, 2], lo, hi)
    j = int(np.argmin(d))
    measures["table_clearance"] = float(d[j])
    if d[j] <= 0:
        out.append(f"FAIL touches the table: {lamp.where(k[j])}")
    elif d[j] < TOL["table_warn"]:
        out.append(f"WARN {d[j]:.1f} mm from the table (at {lamp.where(k[j])}): keep at least {TOL['table_warn']:.0f} mm")


def check_bulb(lamp, out, measures):
    """The ball does not go into the paper, and the paper holds it. Held: the ball (rigid, frictionless, at the
    target) cannot move down, i.e. -z is strictly inside the cone spanned by the directions from its centre to its
    contacts (Farkas: exactly when contact forces, pushing along those directions, can carry its weight)."""
    c, r, band = np.array(BULB["center"], float), BULB["radius"], TOL["bulb_contact_band"]
    T = lamp.T
    A, B, C = T[:, 0], T[:, 1], T[:, 2]
    Q = point_triangle(c, A, B, C)
    d = norm(Q - c)
    k = int(np.argmin(d))
    depth = r - d[k]
    measures["bulb_depth"] = float(depth)
    if depth > TOL["bulb_depth_fail"]:
        out.append(f"FAIL the ball goes {depth:.1f} mm into the paper (at {lamp.where(k)})")
    elif depth > TOL["bulb_touch"]:
        out.append(f"WARN the ball goes {depth:.2f} mm into the paper (at {lamp.where(k)})")
    pts = []                                                   # contact points, exact up to the arcs' sampling
    for t in np.flatnonzero(d < r + band):
        a, b, cc = T[t]
        if d[t] >= r:
            pts.append(Q[t])
            continue
        V = T[t]
        pts += list(V[norm(V - c) <= r])                                         # corners inside the ball
        for p, q in ((a, b), (b, cc), (cc, a)):                                  # edges through the sphere
            e, f = q - p, p - c
            qa, qb, qc = dot(e, e), 2 * dot(e, f), dot(f, f) - r * r
            disc = qb * qb - 4 * qa * qc
            if disc >= 0:
                for s in ((-qb - math.sqrt(disc)) / (2 * qa), (-qb + math.sqrt(disc)) / (2 * qa)):
                    if 0 <= s <= 1:
                        pts.append(p + s * e)
        n = np.cross(b - a, cc - a)
        n = n / norm(n)
        h = dot(c - a, n)
        c0, rho = c - h * n, math.sqrt(max(r * r - h * h, 0.0))                 # the circle where the plane cuts the ball
        e1 = (b - a) / norm(b - a)
        e2 = np.cross(n, e1)
        th = np.linspace(0, 2 * np.pi, 73)[:-1]
        P = c0 + rho * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)
        pts += list(P[in_triangle(P, a, b, cc, n)])
    U = np.array(pts).reshape(-1, 3) - c
    U = U / norm(U)[:, None]
    if len(U) == 0:
        out.append("FAIL the ball is not held: nothing touches it")
        measures["held_tilt"] = None
        return
    tilt, n = down_in_cone(U)                                  # all the contacts, above the equator too
    measures["held_tilt"] = tilt
    # held_tilt: how far the floor may tilt (any direction) before the ball rolls off; < 0: by how much it misses.
    # FAIL only clearly (below held_tilt_fail, slightly negative: borderline designs are not failed); WARN when close.
    where = heading(n[:2]) if n[:2].any() else "(on the edge)"
    if tilt < TOL["held_tilt_fail"]:
        out.append(f"FAIL the ball is not held: it rolls off {where}")
    elif tilt <= 0:
        out.append(f"WARN the ball is held only on the edge (tilt margin {tilt:.1f} deg): it may roll off {where}")
    elif tilt < TOL["held_tilt_warn"]:
        out.append(f"WARN the ball is barely held: a tilt of {tilt:.1f} deg lets it roll off {where}")


def check_balance(lamp, contacts, out, measures):
    """With the ball, the centre of mass is above the convex hull of the floor contacts."""
    mass, com = mass_com(lamp)
    measures["mass"], measures["paper_mass"], measures["com"] = mass, mass_com(lamp, bulb=False)[0], com
    if len(contacts) == 0:
        return
    m, n = margin_in_hull(com[:2], hull2d(contacts))
    tilt = math.degrees(math.atan2(m, com[2]))
    measures["balance_margin"], measures["tip_tilt"] = m, tilt
    if m <= 0:
        out.append(f"FAIL tips over {heading(n)}: the centre of mass is {-m:.1f} mm outside the support")
    elif tilt < TOL["tip_tilt_warn"]:
        out.append(f"WARN tips over {heading(n)} at a tilt of {tilt:.1f} deg (margin {m:.1f} mm): aim for {TOL['tip_tilt_warn']:.0f} deg")


def check_strips(lamp, out, measures):
    """Strip widths (the edges of the rings): advice, not a rule. strip_tol: the overshoot a penalty energy with
    its bounds exactly at strip_min and strip_max leaves."""
    w = np.concatenate([np.linalg.norm((np.roll(S, -1, 1) - S)[:, :S.shape[1] if closed else S.shape[1] - 1], axis=-1).ravel()
                        for S, closed in lamp.parts])
    measures["strip_min"], measures["strip_max"] = float(w.min()), float(w.max())
    if w.min() < TOL["strip_min"] - TOL["strip_tol"]:
        out.append(f"WARN narrowest strip {w.min():.1f} mm: below {TOL['strip_min']:.0f} mm it is hard to cut and glue")
    if w.max() > TOL["strip_max"] + TOL["strip_tol"]:
        out.append(f"WARN widest strip {w.max():.1f} mm: above {TOL['strip_max']:.0f} mm the flat faces buckle easily "
                   "(more corners, or a thinner tube)")


def check(lamp, sheets=None, quantum=0.0):
    """All the checks. lamp: a Lamp. sheets: the number of A3 sheets of the print (None: not checked).
    -> (lines, measures): lines is empty when everything passes."""
    out, measures = [], {}
    check_shape(lamp, quantum, out, measures)
    check_directrix(lamp, out, measures)
    check_self(lamp, out)
    contacts = check_ground(lamp, out, measures)
    check_table(lamp, out, measures)
    check_bulb(lamp, out, measures)
    check_balance(lamp, contacts, out, measures)
    check_strips(lamp, out, measures)
    if sheets is None:
        out.append("WARN sheet count not checked: give the design file (--design)")
    elif sheets > PAPER["sheet_budget"]:
        out.append(f"FAIL needs {sheets} sheets: at most {PAPER['sheet_budget']}")
    measures["sheets"] = sheets
    return sorted(out, key=lambda s: not s.startswith("FAIL")), measures


def load(path):
    """The OBJ as a Lamp, and its coordinate quantum."""
    V, faces, quantum = read_obj(path)
    parts = []
    for idx, closed in grids(faces):
        S = V[idx]
        parts.append((S[::-1] if S[0, :, 2].mean() > S[-1, :, 2].mean() else S, closed))   # ring 0 at the bottom
    return Lamp(parts), quantum


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("obj")
    ap.add_argument("--design", help="design json written by the tool (for the sheet count)")
    ap.add_argument("-v", "--verbose", action="store_true", help="also print the measures")
    a = ap.parse_args()
    try:
        lamp, quantum = load(a.obj)
    except ValueError as e:
        print(f"FAIL {e}")
        return 1
    sheets = json.loads(Path(a.design).read_text()).get("sheets") if a.design else None
    lines, measures = check(lamp, sheets, quantum)
    print("\n".join(lines) if lines else "OK")
    if a.verbose:
        for k, v in measures.items():
            print(f"  {k}: {np.round(v, 2).tolist() if isinstance(v, np.ndarray) else (round(v, 2) if isinstance(v, float) else v)}")
    return int(any(l.startswith("FAIL") for l in lines))


if __name__ == "__main__":
    raise SystemExit(main())
