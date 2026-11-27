# -----------------------------------------------------------------------------
#  Copy here your functions from assignment_3_1/src/strips.py (the TODO blocks).
# -----------------------------------------------------------------------------
import torch
from curves import normalize

# A ruled strip is a curve X: (N, 3) plus one ruling vector per vertex W: (N, 3).
# Surfaces are grids S: (N, M, 3), N along the curve. Closed curves: pass close(X).

def strip(X, W):
    """Ruled strip as a surface. X, W: (N, 3) -> (N, 2, 3), rows X_i, X_i + W_i."""
    # TODO HW 3.1 Task 3.1: copy your implementation from assignment_3_1/src/strips.py
    # enter your code here
    raise NotImplementedError


def quad_planarity(X, W):
    """det(E_i, W_i, W_{i+1}) / (|E_i| |W_i| |W_{i+1}|), E_i = X_{i+1} - X_i.
    Zero means planar. X, W: (N, 3) -> (N-1,)."""
    # TODO HW 3.1 Task 3.3: copy your implementation from assignment_3_1/src/strips.py
    # enter your code here
    raise NotImplementedError


def ruling_intersections(X, W, tol=1e-8):
    """Signed distance from X_i, along W_i, to the point where rulings i and
    i+1 meet: infinite if they are parallel, NaN if they do not meet (the quad
    is not planar: |quad_planarity| > tol).
    X, W: (N, 3) -> (N-1,)."""
    # TODO HW 3.1 Task 4: copy your implementation from assignment_3_1/src/strips.py
    # enter your code here
    raise NotImplementedError


def monge_surface(X, T, P0):
    """Discrete Monge surface: move every profile point along the edge X_i - X_{i-1}
    into the plane through X_i normal to T_i (no normalization).
    X, T: (N, 3), P0: (M, 3) profile in the plane (X_0, T_0), an open or closed
    polyline -> S: (N, M, 3), S[i, j] = point j of the profile at vertex i."""
    # TODO HW 3.1 Task 5: copy your implementation from assignment_3_1/src/strips.py
    # enter your code here
    raise NotImplementedError
