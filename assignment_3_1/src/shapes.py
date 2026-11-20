import math
import torch

from curves import normalize

# Provided example curves, sampled at N vertices. All return X: (N, 3), float64.

def _t(N, t_max, closed):
    return torch.linspace(0, t_max, N + 1, dtype=torch.float64)[:-1] if closed \
        else torch.linspace(0, t_max, N, dtype=torch.float64)


def helix(N, r=1.0, h=0.3, turns=2.0):
    """Open helix (r cos t, r sin t, h t), t from 0 to 2 pi turns."""
    t = _t(N, 2 * math.pi * turns, False)
    return torch.stack([r * torch.cos(t), r * torch.sin(t), h * t], dim=1)


def helix_rmf(N, r=1.0, h=0.3, turns=2.0):
    """Exact rotation-minimizing normal vector of the smooth helix, at the vertices
    of helix(N, r, h, turns), starting with (-1, 0, 0): (N, 3).
    It is the Frenet normal rotated about the tangent by the angle -tau * s."""
    t = _t(N, 2 * math.pi * turns, False)
    L = math.hypot(r, h)
    normal = torch.stack([-torch.cos(t), -torch.sin(t), 0 * t], dim=1)
    binormal = torch.stack([h * torch.sin(t), -h * torch.cos(t), r + 0 * t], dim=1) / L
    angle = (-h / L * t)[:, None]
    return torch.cos(angle) * normal + torch.sin(angle) * binormal


def circle(N, r=1.0):
    """Closed planar circle."""
    t = _t(N, 2 * math.pi, True)
    return torch.stack([r * torch.cos(t), r * torch.sin(t), 0 * t], dim=1)


def s_curve(N):
    """Open planar curve with an inflection at its midpoint."""
    t = _t(N, 1, False) * 2 - 1
    return torch.stack([2 * t, torch.sin(math.pi * t), 0 * t], dim=1)


def trefoil(N):
    """Closed trefoil knot."""
    t = _t(N, 2 * math.pi, True)
    return torch.stack([torch.sin(t) + 2 * torch.sin(2 * t),
                        torch.cos(t) - 2 * torch.cos(2 * t),
                        -torch.sin(3 * t)], dim=1)


def developable_strips():
    """The three types of discrete developable strips, as in Figure 4 of the handout,
    each with 6 rulings: {name: (X, W)}. Cylinder: one ruling direction. Cone: rulings
    toward an apex. Tangent developable: rulings along the lines through the edges
    of a helix R, which is then the edge of regression."""
    f64 = torch.float64
    t = torch.linspace(0, 1, 6, dtype=f64)
    X = torch.stack([1.6 * t, 0.4 * torch.sin(3 * t), 0 * t], dim=1)
    apex = torch.tensor([0.8, 0.5, 1.8], dtype=f64)
    k = torch.arange(7, dtype=f64)
    R = torch.stack([torch.cos(0.45 * k), torch.sin(0.45 * k), 0.35 * k], dim=1)
    D = normalize(R[1:] - R[:-1])                                 # ruling i: line through R_i, R_i+1
    a = (1.0 + 0.08 * torch.arange(6, dtype=f64))[:, None]        # distance of X_i below R_i
    return {"cylinder": (X, torch.tensor([0.1, -0.1, 1.0], dtype=f64).expand(6, 3)),
            "cone": (X, 0.5 * (apex - X)),
            "tangent developable": ((R[:-1] - a * D).flip(0), (0.7 * D).flip(0))}
