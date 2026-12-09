"""The lamp: a cone-net tube along a spline, as in HW 3.2 (provided; read it). Units: mm.

The base is drawn by hand and the optimizer never moves it:
    Q[0] (3,)    the centre of the base, on the ground; the directrix leaves it vertically.
    P    (M, 2)  the base profile: its corners on the ground, relative to Q[0] (it moves with Q[0]). Any polygon,
                 counter-clockwise. It is also the footprint the lamp stands on: keep it inside the stand area.
Design variables, torch tensors that the optimizer changes in place:
    Q    (K, 3)  control points of the directrix (cubic_spline), except Q[0]. Pinned control points do not move.
    c    (Kc,)   the scale factors, as in HW 3.2: a natural spline through Kc values (scale_factor_parametrization),
                 one factor per step of the directrix; value k acts around step knot_steps()[k]. c = 1: a Monge
                 tube. Pinned values do not move (scale_values() cuts them off from the optimization).
    end  (3,)    the end tangent: direction of the directrix at its end (normalized when used); end_pinned: the
                 optimizer leaves it.
Fixed for a design: N, the number of rings (keep 101: the same c gives a different taper with another N).

    lamp = Lamp()                         # the default sketch
    X, S = lamp.geometry()                # directrix (N, 3), surface (N, M, 3)
    optimize(energy, lamp.variables())    # energy: a function of lamp.geometry(), see energies.py

Other shapes: subclass Lamp and override geometry(), and variables() if you add design variables.
"""
import numpy as np
import torch
from scipy.interpolate import CubicSpline

from cone_nets import cone_net
from curves import normalize, vertex_tangents
from parametrization import UP, cubic_spline, f64, natural_spline_matrix, scale_factor_parametrization

# a plain lean from the stand area towards the ball (centre (50, 0, 270)); it does not hold the ball yet. Slightly
# 3D (y = -15, +15): the directrix must not be planar, and a symmetric start would stay planar under optimization
SKETCH = [[200.0, 0.0, 0.0], [225.0, -15.0, 150.0], [190.0, 15.0, 290.0], [120.0, 0.0, 330.0], [60.0, 0.0, 300.0]]


def polygon(radius, sides, angle=0.0):
    """Regular polygon around the origin, counter-clockwise, first corner at angle (degrees) from +x. -> (sides, 2).
    Exactly symmetric about the x axis when the angle allows it (the angles are reduced to [-180, 180) degrees, and
    values on the axes are exact), so that a symmetric design stays exactly symmetric."""
    deg = angle + torch.arange(sides, dtype=f64) * (360.0 / sides)
    t = torch.deg2rad(torch.remainder(deg + 180.0, 360.0) - 180.0)
    c, s = torch.cos(t), torch.sin(t)
    c, s = torch.where(c.abs() < 1e-12, 0.0, c), torch.where(s.abs() < 1e-12, 0.0, s)
    return radius * torch.stack([c, s], dim=1)


class Lamp:
    def __init__(self, Q=SKETCH, P=None, end=(-1.0, 0.0, -0.5), N=101, Kc=6, pinned=(), c_pinned=()):
        """Q: initial control points (K, 3). P: the base profile (M, 2) around Q[0]; default: a triangle of
        circumradius 40 mm with a corner towards the ball. pinned: indices of the control points that stay fixed;
        c_pinned: the same for the scale values c."""
        self.Q = torch.tensor(Q, dtype=f64)
        self.Q[0, 2] = 0.0
        self.P = polygon(40.0, 3, 180.0) if P is None else torch.tensor(P, dtype=f64)
        self.c, self.scale_factors = scale_factor_parametrization(Kc, N)
        self.end = torch.tensor(end, dtype=f64)
        self.end_pinned = False                                          # True: the optimizer leaves it
        self.N = N
        self.fixed = torch.zeros(len(self.Q), 3, dtype=torch.bool)      # entries of Q that do not move
        self.pin(pinned)
        self.c_fixed = torch.zeros(Kc, dtype=torch.bool)                 # scale values that do not move
        self.pin_c(c_pinned)

    def pin(self, pinned):
        self.fixed[:] = False
        self.fixed[0] = True                                              # the base: by hand only
        self.fixed[list(pinned)] = True

    @property
    def pinned(self):
        return [k for k in range(len(self.Q)) if self.fixed[k].all()]

    def pin_c(self, pinned):
        self.c_fixed[:] = False
        self.c_fixed[list(pinned)] = True

    @property
    def c_pinned(self):
        return [k for k in range(len(self.c)) if self.c_fixed[k]]

    def variables(self):
        return [self.Q, self.c, self.end]

    def control_points(self):
        """Q, with the fixed entries cut off from the optimization (their gradient is zero)."""
        return torch.where(self.fixed, self.Q.detach(), self.Q)

    def scale_values(self):
        """c, with the pinned values cut off from the optimization (their gradient is zero)."""
        return torch.where(self.c_fixed, self.c.detach(), self.c)

    def knot_steps(self):
        """Where the scale values act: value k at step knot_steps()[k] of the N-1 steps (evenly spaced, from the
        first step to the last). -> (Kc,) floats"""
        return np.linspace(0.0, self.N - 2, len(self.c))

    def directrix(self):
        end = self.end.detach() if self.end_pinned else self.end         # pinned: cut off from the optimization
        return cubic_spline(self.control_points(), self.N, UP, normalize(end))

    def profile(self):
        """The base profile in space, around the base centre X[0]: (M, 3)."""
        return torch.cat([self.P, torch.zeros(len(self.P), 1, dtype=f64)], dim=1)

    def geometry(self):
        """-> directrix X (N, 3), surface S (N, M, 3). The base profile lies on the ground and the profile planes
        bisect the directrix (vertex_tangents), as in HW 3.2."""
        X = self.directrix()
        T = torch.cat([UP[None], vertex_tangents(X)[1:]])                # horizontal base
        return X, cone_net(X, T, X[0] + self.profile(), self.scale_factors(self.scale_values()))

    # ---- editing (used by the design tool)

    def insert(self, k):
        """New control point halfway between k and k+1."""
        with torch.no_grad():
            self.Q = torch.cat([self.Q[:k + 1], (self.Q[k:k + 1] + self.Q[k + 1:k + 2]) / 2, self.Q[k + 1:]])
        self.fixed = torch.cat([self.fixed[:k + 1], torch.zeros(1, 3, dtype=torch.bool), self.fixed[k + 1:]])

    def remove(self, k):
        if 0 < k < len(self.Q) and len(self.Q) > 3:
            keep = [i for i in range(len(self.Q)) if i != k]
            self.Q, self.fixed = self.Q[keep].detach().clone(), self.fixed[keep]

    def insert_corner(self, k):
        """New profile corner halfway along the edge from corner k to k+1."""
        with torch.no_grad():
            mid = (self.P[k] + self.P[(k + 1) % len(self.P)]) / 2
            self.P = torch.cat([self.P[:k + 1], mid[None], self.P[k + 1:]])

    def remove_corner(self, k):
        if len(self.P) > 3:
            self.P = torch.cat([self.P[:k], self.P[k + 1:]]).detach().clone()

    def insert_c(self, k):
        """New scale value halfway between values k and k+1. The free values are refitted (least squares) to the
        current scale factors, the pinned ones kept: the tube barely changes."""
        K = len(self.c)
        if not 0 <= k < K - 1:
            return
        with torch.no_grad():
            a = self.scale_factors(self.c).numpy()
        c = self.c.detach().numpy()
        mid = float(CubicSpline(np.linspace(0, 1, K), c, bc_type="natural")((k + 0.5) / (K - 1)))
        c = np.r_[c[:k + 1], mid, c[k + 1:]]
        fixed = np.r_[self.c_fixed[:k + 1].numpy(), False, self.c_fixed[k + 1:].numpy()]
        B = natural_spline_matrix(K + 1, self.N - 1).numpy()
        c[~fixed] = np.linalg.lstsq(B[:, ~fixed], a - B[:, fixed] @ c[fixed], rcond=None)[0]
        self.c, self.c_fixed = torch.tensor(c, dtype=f64), torch.tensor(fixed)
        self.scale_factors = scale_factor_parametrization(K + 1, self.N)[1]

    def remove_c(self, k):
        """Removes scale value k (at least 3 stay)."""
        K = len(self.c)
        if 0 <= k < K and K > 3:
            keep = [i for i in range(K) if i != k]
            self.c, self.c_fixed = self.c[keep].detach().clone(), self.c_fixed[keep]
            self.scale_factors = scale_factor_parametrization(K - 1, self.N)[1]

    # ---- saving

    def to_dict(self):
        return dict(Q=self.Q.tolist(), P=self.P.tolist(), c=self.c.tolist(), end=self.end.tolist(), N=self.N,
                    pinned=[k for k in self.pinned if k > 0], c_pinned=self.c_pinned, end_pinned=self.end_pinned)

    @classmethod
    def from_dict(cls, d):
        lamp = cls(d["Q"], d["P"], end=d["end"], N=d["N"], Kc=len(d["c"]), pinned=d["pinned"],
                   c_pinned=d.get("c_pinned", ()))
        lamp.end_pinned = bool(d.get("end_pinned", False))
        lamp.Q = torch.tensor(d["Q"], dtype=f64)                         # exactly as saved
        lamp.c = torch.tensor(d["c"], dtype=f64)
        return lamp
