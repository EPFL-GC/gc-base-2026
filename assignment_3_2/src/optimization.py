import torch

from scene import plane_normals, wall_crossings
from strips import monge_surface

# Objectives, derivatives and the optimizer. Every objective is a torch scalar, so that
# torch can differentiate it (autograd). Surfaces are grids S: (N, M, 3), S[i, j] the
# point j of the profile at directrix vertex i, as in HW 3.1.

# -----------------------------------------------------------------------------
#                          Task 1.2: end-match objective
# -----------------------------------------------------------------------------

def end_match(S, target):
    """Mean squared distance between the last profile S[-1] and the target profile
    (M, 3), corner j to corner j, divided by the mean squared distance of the target
    corners from their centroid (so that it does not depend on the size). -> scalar."""
    # TODO Task 1.2
    # enter your code here
    raise NotImplementedError


# -----------------------------------------------------------------------------
#                       Task 1.4: derivative of a Monge step
# -----------------------------------------------------------------------------

def monge_step_jacobian(X_prev, X, T):
    """Jacobian of one step of the Monge surface, d S_i / d S_{i-1}, for one profile
    point: the step moves S_{i-1} along the edge e = X - X_prev into the plane through
    X with normal T. X_prev, X, T: (3,) -> (3, 3)."""
    # TODO Task 1.4
    # enter your code here
    raise NotImplementedError


# -----------------------------------------------------------------------------
#                          Task 1.5: gradients with autograd
# -----------------------------------------------------------------------------

def end_match_gradient(X, P0, target):
    """Gradient of the end match of the Monge tube along the directrix X (N, 3), from the
    profile P0 (M, 3), with respect to X: d end_match(S, target) / d X, where
    S = monge_surface(X, plane_normals(X), P0). Does not change X. -> (N, 3)."""
    # TODO Task 1.5 (a)
    # enter your code here
    raise NotImplementedError


def length_energy(X, length):
    """Squared relative difference between the length of the polyline X (N, 3) and a
    given length: ((L(X) - length) / length)^2. -> scalar."""
    # TODO Task 1.5 (b): this code computes the right value, but torch cannot differentiate it. Fix it.
    lengths = [float((X[i + 1] - X[i]).norm()) for i in range(len(X) - 1)]
    L = torch.tensor(sum(lengths), dtype=X.dtype)
    return ((L - length) / length) ** 2


# -----------------------------------------------------------------------------
#                       Provided: the optimizer (read it)
# -----------------------------------------------------------------------------

def optimize(energy, variables, iterations=200):
    """Minimizes energy() over the tensors in the list variables (changed in place),
    with L-BFGS and a strong Wolfe line search, for at most iterations iterations.
    Returns the list of the energy values at every evaluation (to plot the convergence)."""
    history = []
    for v in variables:
        v.requires_grad_(True)              # differentiate with respect to the variables
    optimizer = torch.optim.LBFGS(variables, max_iter=iterations, history_size=20, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-10, tolerance_change=1e-14)

    def closure():                          # L-BFGS calls it whenever it needs the energy and its gradient
        optimizer.zero_grad()               # set v.grad to 0: backward() adds to it
        E = energy()
        E.backward()                        # the gradient, into v.grad for every variable v
        history.append(E.item())            # a plain number, for the plot: not differentiated
        return E
    optimizer.step(closure)                 # runs up to iterations iterations, changing the variables
    return history


# -----------------------------------------------------------------------------
#                        Task 1.6: smoothness regularizer
# -----------------------------------------------------------------------------

def smoothness_energy(X):
    """Mean squared difference of consecutive edge vectors of the polyline X (N, 3),
    divided by the squared mean edge length: zero for a straight, evenly sampled
    polyline, large where it kinks. -> scalar."""
    # TODO Task 1.6
    # enter your code here
    raise NotImplementedError


# -----------------------------------------------------------------------------
#                             Task 2.3: hole objective
# -----------------------------------------------------------------------------

def hole_energy(S, center, normal, radius):
    """Penalty for the seams of the tube S (the seam curves S[:, j]) that cross the wall plane
    (through center, with the given normal) farther than radius from center: the mean over the seams of
    max(0, distance - radius)^2 / radius^2. Use the provided scene.wall_crossings. -> scalar."""
    # TODO Task 2.3
    # enter your code here
    raise NotImplementedError
