import numpy as np
import torch
from scipy.interpolate import CubicSpline

# Provided parametrizations (do not edit): they map design variables to geometry.
#
#   X = directrix(q)      the directrix (N, 3) from its design variables q
#   a = scale_factors(c)  the scale factors (N-1,) of a cone-net from their design variables c
#
# Every *_parametrization function returns (initial variables, function), e.g.
#   q, directrix = vertex_parametrization(X0, pinned)
# so that the optimization code is the same whatever the parametrization.

f64 = torch.float64
UP = torch.tensor([0.0, 0.0, 1.0], dtype=f64)


def cubic_spline(Q, N, d_start, d_end):
    """Clamped cubic spline through the control points Q: (K, 3), with first derivatives
    d_start and d_end at its ends, sampled at N points evenly spaced in its parameter.
    The parameter is the chord length: knot k is at the length of the polyline Q[0..k].
    The same curve as scipy's CubicSpline(u, Q, bc_type=((1, d_start), (1, d_end))),
    written with torch operations, so that it is differentiable in Q. -> (N, 3)."""
    K = len(Q)
    h = (Q[1:] - Q[:-1]).norm(dim=1)                              # knot spacing (K-1,)
    u = torch.cat([torch.zeros(1, dtype=Q.dtype), h.cumsum(0)])
    # first derivatives m_k at the knots: C2 continuity at the interior knots
    m = [d_start.expand(1, 3), d_end.expand(1, 3)]
    if K > 2:
        A = torch.zeros(K - 2, K - 2, dtype=Q.dtype)
        k = torch.arange(K - 2)
        A[k, k] = 2 * (h[:-1] + h[1:])
        A[k[1:], k[:-1]] = h[2:]
        A[k[:-1], k[1:]] = h[:-2]
        slope = (Q[1:] - Q[:-1]) / h[:, None]
        rhs = 3 * (h[1:, None] * slope[:-1] + h[:-1, None] * slope[1:])
        rhs[0] = rhs[0] - h[1] * d_start
        rhs[-1] = rhs[-1] - h[-2] * d_end
        m.insert(1, torch.linalg.solve(A, rhs))
    m = torch.cat(m)
    # Hermite evaluation
    s = torch.linspace(0, 1, N, dtype=Q.dtype) * u[-1]
    i = torch.searchsorted(u.detach(), s.detach(), right=True).clamp(1, K - 1) - 1
    t = ((s - u[i]) / h[i])[:, None]
    hk = h[i][:, None]
    return ((2 * t**3 - 3 * t**2 + 1) * Q[i] + (t**3 - 2 * t**2 + t) * hk * m[i]
            + (-2 * t**3 + 3 * t**2) * Q[i + 1] + (t**3 - t**2) * hk * m[i + 1])


def arch_curve(Q, N):
    """The arch of HW 3.1: spline through Q with vertical tangents at both ends. -> (N, 3)."""
    return cubic_spline(Q, N, UP, -UP)


def vertex_parametrization(X0, pinned):
    """Every vertex of the directrix is a design variable, except the pinned ones.
    X0: (N, 3) initial directrix. pinned: indices of the vertices that stay fixed.
    Returns q (F, 3), the initial positions of the F free vertices, and
    directrix(q) -> X (N, 3): X0 with the free vertices replaced by q."""
    pinned = sorted({i % len(X0) for i in pinned})
    free = [i for i in range(len(X0)) if i not in pinned]

    def directrix(q):
        X = X0.clone()
        X[free] = q
        return X
    return X0[free].clone(), directrix


def spline_parametrization(Q0, pinned, N):
    """The directrix is the arch spline (arch_curve) through control points, sampled at N
    vertices; the control points are the design variables, except the pinned ones.
    Q0: (K, 3) initial control points. pinned: indices of the control points that stay
    fixed. N: number of directrix vertices.
    Returns q (F, 3), the initial positions of the F free control points, and
    directrix(q) -> X (N, 3): the spline through Q0 with the free control points replaced by q."""
    q, control_points = vertex_parametrization(Q0, pinned)       # the same, for the control points
    return q, lambda q: arch_curve(control_points(q), N)


def natural_spline_matrix(K, n):
    """B (n, K): B @ c samples, at n evenly spaced points, the natural cubic spline
    through K evenly spaced values c. Linear in c."""
    B = CubicSpline(np.linspace(0, 1, K), np.eye(K), bc_type="natural")(np.linspace(0, 1, n))
    return torch.tensor(B, dtype=f64)


def scale_factor_parametrization(K, N):
    """The scale factors a of the N-1 steps of a directrix with N vertices, as a smooth
    function along it: a natural spline through K control values c, the design variables.
    Returns c (K,), all one (a = 1: a Monge surface), and scale_factors(c) -> a (N-1,)."""
    B = natural_spline_matrix(K, N - 1)
    return torch.ones(K, dtype=f64), lambda c: B @ c
