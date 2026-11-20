import torch
from curves import normalize, adjacent, edge_tangents, vertex_tangents

# Frames are stored as (N, 3, 3): frames[i] has rows T_i, d1_i, d2_i.

def frenet_frame(X, closed=False):
    """Frenet frames (T, normal, binormal), binormal d2 = normalize(t_{i-1} x t_i).
    X: (N, 3) -> (N, 3, 3). No fallback: undefined (NaN or arbitrary) where the
    two edges are collinear, and at the ends of an open curve."""
    # TODO Task 2.2
    # enter your code here
    raise NotImplementedError


def rmf_frame(X, T, d1_0):
    """Rotation-minimizing frames by projection: d1_i is d1_{i-1} moved along the
    edge X_i - X_{i-1} into the plane normal to T_i, then normalized; d2 = T x d1.
    Only the part of d1_0 normal to T_0 is used. Closed curves: pass close(X), close(T).
    X, T: (N, 3), d1_0: (3,) -> (N, 3, 3)."""
    # TODO Task 2.2
    # enter your code here
    raise NotImplementedError
