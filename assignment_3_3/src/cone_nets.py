import torch

# -----------------------------------------------------------------------------
#  Copy here your cone_net from assignment_3_2/src/cone_nets.py (the TODO block).
# -----------------------------------------------------------------------------
# Surfaces are grids S: (N, M, 3), S[i, j] the point j of the profile at vertex i.


def cone_net(X, T, P0, a):
    """Cone-net surface along the directrix X (N, 3), with profile planes through X_i
    normal to T_i (N, 3), from the profile P0 (M, 3) in the first plane, and one scale
    factor a_i per step (N-1,): S_i,j is where the line from S_i-1,j through its image
    under the scale map a_i (Y - X_i-1) + X_i meets the plane i. a = 1 is the Monge
    surface. -> S (N, M, 3)."""
    # TODO HW 3.2 Task 2.1: copy your implementation from assignment_3_2/src/cone_nets.py
    # enter your code here
    raise NotImplementedError
