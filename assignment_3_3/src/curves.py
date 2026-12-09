# -----------------------------------------------------------------------------
#  Copy here your functions from assignment_3_2/src/curves.py (the TODO blocks): the same as in HW 3.1.
# -----------------------------------------------------------------------------
import torch

# -----------------------------------------------------------------------------
#                          Provided helper functions
# -----------------------------------------------------------------------------

def normalize(v):
    """Normalize vectors along the last dimension. v: (..., 3)."""
    return v / v.norm(dim=-1, keepdim=True)


def edges(X, closed=False):
    """Edge vectors e_i = X_{i+1} - X_i. X: (N, 3) -> (N-1, 3), or (N, 3) if closed."""
    return torch.roll(X, -1, 0) - X if closed else X[1:] - X[:-1]


def adjacent(t, closed=False):
    """t: one value per edge, e.g. the edge tangents. For each vertex i, returns the
    values on the edges before and after it, t[i-1] and t[i]: t_prev, t_next (N, ...).
    Closed curves wrap around; at the ends of an open curve, both are the end edge."""
    if closed:
        return torch.roll(t, 1, 0), t
    return torch.cat([t[:1], t]), torch.cat([t, t[-1:]])


def close(X):
    """Repeat the first row at the end: (N, ...) -> (N+1, ...)."""
    return torch.cat([X, X[:1]])

# -----------------------------------------------------------------------------
#                               Curve basics
# -----------------------------------------------------------------------------

def edge_tangents(X, closed=False):
    """Unit edge tangents t_i. X: (N, 3) -> (N-1, 3), or (N, 3) if closed."""
    # TODO HW 3.1 Task 1: copy your implementation from assignment_3_1/src/curves.py
    # enter your code here
    raise NotImplementedError


def vertex_tangents(X, closed=False):
    """Unit vertex tangents T_i = normalize(t_{i-1} + t_i). X: (N, 3) -> (N, 3)."""
    # TODO HW 3.1 Task 1: copy your implementation from assignment_3_1/src/curves.py
    # enter your code here
    raise NotImplementedError


def turning_angles(X, closed=False):
    """Angle between t_{i-1} and t_i, in radians (0 at open ends). X: (N, 3) -> (N,).
    Hint: atan2 is accurate for small angles, acos is not."""
    # TODO HW 3.1 Task 1: copy your implementation from assignment_3_1/src/curves.py
    # enter your code here
    raise NotImplementedError
