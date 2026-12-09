import numpy as np
import torch
from scipy.interpolate import CubicSpline

# Provided splines (do not edit), as in HW 3.2: the directrix of the lamp is a cubic_spline
# through its control points, and its scale factors a natural spline (scale_factor_parametrization).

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
