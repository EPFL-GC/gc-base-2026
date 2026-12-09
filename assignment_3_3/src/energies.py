"""Energies of the lamp. Each is a torch scalar >= 0 that is zero when its requirement is met; the design tool
minimizes their weighted sum (the weights are its sliders). Lengths inside the energies are divided by L = 100 mm,
so that the values of different energies are comparable.

Your tasks (handout, Tasks 1-4): mass_com, balance_energy, width_energy, holder_energy. fold_energy is provided.
Below them: ENERGIES, the list the tool uses, with smoothness_energy and scale_energy (your code of HW 3.2, in
optimization.py). check_lamp.py checks more than these energies cover (the table, the ground, self-crossing):
if your lamp fails one of those checks, write an energy for it and add a line to ENERGIES.

Surfaces are grids S (N, M, 3), S[i, j] corner j of ring i, closed profile; S[0] is the base, on the ground.
"""
import math

import torch

from curves import normalize, vertex_tangents
from optimization import scale_energy, smoothness_energy
from spec import BULB, BULB_MASS, BULB_RADIUS, CHECKS, FLAP, RHO

L = 100.0
UP = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
MIN_TILT = 6.0                                       # degrees: check_lamp.py warns below 5
STRIP_MIN, STRIP_MAX = CHECKS["strip_min"], CHECKS["strip_max"]  # mm: check_lamp.py warns outside (give or take 1)
FOLD_MARGIN = 0.1                                    # fold_energy: penalize the side test below this


# -----------------------------------------------------------------------------
#                    Provided helpers (use them in your tasks)
# -----------------------------------------------------------------------------

def surface_samples(S):
    """Points on the tube: corners, edge midpoints and quad centres. -> (K, 3)"""
    A, B = S[:-1], S[1:]
    A2, B2 = torch.roll(A, -1, 1), torch.roll(B, -1, 1)
    return torch.cat([S.reshape(-1, 3), ((A + A2) / 2).reshape(-1, 3), ((A + B) / 2).reshape(-1, 3),
                      ((A + A2 + B + B2) / 4).reshape(-1, 3)])


def support_polygon(S):
    """The corners of the base S[0] that lie on its convex hull, counter-clockwise: (K, 2). The lamp stands on
    this polygon (the base may be any polygon, even a non-convex one)."""
    P = S[0, :, :2]
    D = P.detach().tolist()                                            # which corners: no gradient needed
    turn = lambda a, b, c: (D[b][0] - D[a][0]) * (D[c][1] - D[a][1]) - (D[b][1] - D[a][1]) * (D[c][0] - D[a][0])
    def half(order):                                                   # monotone chain
        h = []
        for k in order:
            while len(h) >= 2 and turn(h[-2], h[-1], k) <= 0:
                h.pop()
            h.append(k)
        return h
    order = sorted(range(len(D)), key=lambda k: D[k])
    return P[half(order)[:-1] + half(order[::-1])[:-1]]


def edge_distances(p, poly):
    """Distances of the point p (2,) from the lines of the edges of the convex counter-clockwise polygon
    poly (K, 2), positive on the inside: p is inside iff all are positive. -> (K,)"""
    e = torch.roll(poly, -1, 0) - poly
    n = torch.stack([-e[:, 1], e[:, 0]], dim=1) / e.norm(dim=1, keepdim=True)      # inward normals
    return ((p - poly) * n).sum(1)


# -----------------------------------------------------------------------------
#                       Task 1: mass and centre of mass
# -----------------------------------------------------------------------------

def mass_com(S):
    """Mass (g) and centre of mass (3,) of the lamp with its ball, with the model of check_lamp.py:
      - every quad (S[i, j], S[i, j+1], S[i+1, j+1], S[i+1, j]) = (a, b, c, d) is the two triangles (a, b, c) and
        (a, c, d), each of mass RHO * area at its centroid;
      - one glue flap along every seam S[:, j]: each segment S[i, j] S[i+1, j] adds RHO * FLAP * its length, at its
        midpoint;
      - the ball: BULB_MASS at BULB.
    -> mass (scalar), centre of mass (3,)"""
    # TODO Task 1
    # enter your code here
    raise NotImplementedError


# -----------------------------------------------------------------------------
#                            Task 2: balance
# -----------------------------------------------------------------------------

def balance_energy(S):
    """The lamp stands on its base S[0], on the ground: on support_polygon(S), convex, counter-clockwise. With c its
    centre of mass (Task 1) and d_k the distance of (c_x, c_y) from the line of edge k of it, positive on the inside
    (edge_distances), it tips over edge k when the floor tilts by atan(d_k / c_z). Ask for a tilt of at least
    MIN_TILT over every edge: the sum over k of max(0, c_z tan(MIN_TILT) - d_k)^2 / L^2. -> scalar"""
    # TODO Task 2
    # enter your code here
    raise NotImplementedError


# -----------------------------------------------------------------------------
#                            Task 3: strip widths
# -----------------------------------------------------------------------------

def width_energy(S):
    """Every strip between STRIP_MIN and STRIP_MAX mm wide. The width of strip j at ring i is the length of the ring
    edge S[i, j] S[i, j+1] (closed profile: the last edge goes back to S[i, 0]). Narrow strips are hard to cut and
    glue, and a tubular structure can more easily bend where it has a narrow neck; wide flat faces buckle easily. 
    The sum over all ring edges of max(0, STRIP_MIN - w)^2 + max(0, w - STRIP_MAX)^2, divided by L^2. -> scalar"""
    # TODO Task 3
    # enter your code here
    raise NotImplementedError


# -----------------------------------------------------------------------------
#                       Provided: folds (not a task)
# -----------------------------------------------------------------------------

def fold_energy(X, S):
    """Keeps the strips from folding over: the side test of the lecture (slides 11B, Bow-ties:
    https://courses-gcm.epfl.ch/gc2026/11B_C_Tubes_Construction-deck.html#/bow-ties). Ring i lies in the
    plane through X[i] with normal T[i], the planes of Lamp.geometry (rebuilt below; change that line if your lamp
    picks its planes differently). Every corner of ring i must lie behind the next plane, and every corner of ring
    i+1 in front of the previous one, and so must the directrix:
        forward  f = (X[i+1] - S[i, j]) . T[i+1] / h_i,     backward  g = (S[i+1, j] - X[i]) . T[i] / h_i,
    with h_i = |X[i+1] - X[i]|, for every corner j and for X[i] itself in place of S[i, j]: about 1 for a straight
    tube, 0 at a fold, whatever the number of rings. Return the sum of max(0, FOLD_MARGIN - f)^2 +
    max(0, FOLD_MARGIN - g)^2. -> scalar"""
    T = torch.cat([UP[None], vertex_tangents(X)[1:]])                  # the planes of Lamp.geometry
    h = (X[1:] - X[:-1]).norm(dim=1)[:, None]
    A = torch.cat([X[:, None], S], 1)                                    # the directrix as one more corner
    f = ((X[1:, None] - A[:-1]) * T[1:, None]).sum(-1) / h
    g = ((A[1:] - X[:-1, None]) * T[:-1, None]).sum(-1) / h
    return (torch.relu(FOLD_MARGIN - f) ** 2).sum() + (torch.relu(FOLD_MARGIN - g) ** 2).sum()


# -----------------------------------------------------------------------------
#                       Task 4: holding the ball (your design)
# -----------------------------------------------------------------------------

def holder_energy(X, S):
    """Zero when the lamp holds the ball, centre at BULB, radius BULB_RADIUS, the way you intend: how is up to you
    (explain it in report/report.md). Non-negative and differentiable: the optimizer follows its gradient.
    check_lamp.py says the ball is held when it cannot move down: seen from the ball's centre, the directions to its
    contacts with the paper (the points of the paper at distance BULB_RADIUS from BULB, up to 1 mm) span a cone
    that contains the downward vertical, i.e. the paper can carry the ball's weight by pushing on it alone. It
    warns when a tilt of the floor below 10 degrees lets the ball roll off. It also fails a lamp whose paper goes
    into the ball by more than 1 mm: keep the paper out of the ball too. -> scalar"""
    # TODO Task 4
    # enter your code here
    raise NotImplementedError


# -----------------------------------------------------------------------------
#                    The energies of the design tool
# -----------------------------------------------------------------------------

# name: (function of (lamp, X, S), default weight). The tool shows one slider per line. Add your own energies here.
ENERGIES = {
    "balance": (lambda lamp, X, S: balance_energy(S), 1e3),
    "width": (lambda lamp, X, S: width_energy(S), 1e3),
    "folds": (lambda lamp, X, S: fold_energy(X, S), 1e3),
    "holder": (lambda lamp, X, S: holder_energy(X, S), 1e3),
    "smoothness": (lambda lamp, X, S: smoothness_energy(X), 1.0),
    "scale": (lambda lamp, X, S: scale_energy(lamp.scale_factors(lamp.scale_values())), 10.0),
}


def energy_terms(lamp, weights=None):
    """The weighted energies {name: weight * value} of the lamp's current geometry."""
    X, S = lamp.geometry()
    weights = weights or {k: w for k, (_, w) in ENERGIES.items()}
    return {k: weights[k] * f(lamp, X, S) for k, (f, _) in ENERGIES.items() if weights.get(k, 0)}
