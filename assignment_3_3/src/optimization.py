import torch

# -----------------------------------------------------------------------------
#  The optimizer of HW 3.2 (provided, unchanged), and your end_match and smoothness_energy:
#  copy them from assignment_3_2/src/optimization.py (the TODO blocks). scale_energy is the penalty on the scale
#  factors that you wrote inside cone_net_energy in the HW 3.2 notebook (Task 2.4), without its weight.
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


def smoothness_energy(X):
    """Mean squared difference of consecutive edge vectors of the polyline X (N, 3),
    divided by the squared mean edge length: zero for a straight, evenly sampled
    polyline, large where it kinks. -> scalar."""
    # TODO HW 3.2 Task 1.6: copy your implementation from assignment_3_2/src/optimization.py
    # enter your code here
    raise NotImplementedError


def end_match(S, target):
    """Mean squared distance between the last profile S[-1] and the target profile
    (M, 3), corner j to corner j, divided by the mean squared distance of the target
    corners from their centroid (so that it does not depend on the size). -> scalar."""
    # TODO HW 3.2 Task 1.2: copy your implementation from assignment_3_2/src/optimization.py
    # enter your code here
    raise NotImplementedError


def scale_energy(a):
    """Mean of (a_i - 1)^2 over the scale factors a (N-1,): zero when the profile keeps its size along the tube.
    -> scalar."""
    # TODO HW 3.2 notebook Task 2.4: the penalty on a - 1 inside your cone_net_energy, without w_a
    # enter your code here
    raise NotImplementedError
