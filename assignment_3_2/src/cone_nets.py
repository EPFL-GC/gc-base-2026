import torch

from curves import close, normalize
from strips import ruling_intersections

# Cone-nets: the Monge surface of HW 3.1, generalized with one scale factor per step.
# Surfaces are grids S: (N, M, 3), S[i, j] the point j of the profile at vertex i.

# -----------------------------------------------------------------------------
#                            Task 2.1: cone-net surface
# -----------------------------------------------------------------------------

def cone_net(X, T, P0, a):
    """Cone-net surface along the directrix X (N, 3), with profile planes through X_i
    normal to T_i (N, 3), from the profile P0 (M, 3) in the first plane, and one scale
    factor a_i per step (N-1,): S_i,j is where the line from S_i-1,j through its image
    under the scale map a_i (Y - X_i-1) + X_i meets the plane i. a = 1 is the Monge
    surface. -> S (N, M, 3)."""
    # TODO Task 2.1
    # enter your code here
    raise NotImplementedError


# -----------------------------------------------------------------------------
#                          Task 2.2: apices of the rings
# -----------------------------------------------------------------------------

def ring_apices(S, i):
    """The ring of quads between the profiles i-1 and i of a tube S is
    a planar-quad strip: the curve S[i-1] with rulings S[i] - S[i-1]. With your
    ruling_intersections from HW 3.1, return the points where its consecutive rulings
    meet: (M, 3). (They all coincide: the apex of the cone.) The ring is closed: use
    close (curves.py) on the curve and the rulings. ruling_intersections returns signed
    distances along the rulings: convert them to points."""
    # TODO Task 2.2
    # enter your code here
    raise NotImplementedError
