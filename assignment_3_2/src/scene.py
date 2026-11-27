import math

import torch

from curves import vertex_tangents
from parametrization import UP, arch_curve

# Provided scene (do not edit): the arch, its feet, the target foot, and the wall with
# its hole. The notebook, the design tool and the tests all use these definitions.

f64 = torch.float64

# The arch of HW 3.1 (four control points), with a fifth control point at its top: a spline
# through five control points; the two feet are pinned.
CONTROL_POINTS = torch.tensor([[-0.8, 0, 0], [-0.6, 0, 0.9], [0.0, 0, 1.109], [0.6, 0, 0.9], [0.8, 0, 0]], dtype=f64)
FOOT_A, FOOT_B = CONTROL_POINTS[0], CONTROL_POINTS[-1]
RADIUS = 0.17                  # radius of the triangular profile at foot A
SIDES = 3
ROTATION = 60.0                # the target foot: the profile at B turned by ROTATION degrees
END_RADIUS = 0.22              # radius of the larger target foot of Section 2
END_ROTATION = -30.0           # and its rotation, in degrees (Section 1: ROTATION)

# The wall: the plane x = 0. Its hole is a disk around the top of the arch.
WALL_NORMAL = torch.tensor([1.0, 0.0, 0.0], dtype=f64)
HOLE_CENTER = torch.tensor([0.0, 0.0, 1.1], dtype=f64)
HOLE_RADIUS = 0.1


def rotation_z(degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=f64)


def foot_profile(radius=RADIUS, sides=SIDES, angle=0.0, center=FOOT_A):
    """Regular polygon in the horizontal plane around center, its first corner at angle
    (degrees) from the x axis: the profile P0 (sides, 3) at foot A."""
    t = math.radians(angle) + torch.arange(sides, dtype=f64) * 2 * math.pi / sides
    return center + radius * torch.stack([torch.cos(t), torch.sin(t), 0 * t], dim=1)


def target_foot(rotation, radius=RADIUS, P0=None):
    """Target profile at foot B: corner j of the target is where corner j of the
    profile P0 should land. Without a rotation and at the same radius, it is where
    the Monge tube along any planar arch from A to B puts P0: P0 turned by 180 degrees
    about the y axis (the plane of the arch is y = 0). rotation (degrees) turns it
    further about the vertical through B, radius scales it. -> (sides, 3)."""
    P0 = foot_profile() if P0 is None else P0
    flip = torch.diag(torch.tensor([-1.0, 1.0, -1.0], dtype=f64))       # 180 degrees about y
    return FOOT_B + (radius / RADIUS) * (P0 - FOOT_A) @ flip.T @ rotation_z(rotation).T


def plane_normals(X):
    """Normals of the planes of the profiles along the directrix X (N, 3): the bisecting
    planes, except at the feet, which are horizontal so that the arch stands on a table."""
    T = vertex_tangents(X).clone()
    T[0], T[-1] = UP, -UP
    return T


def arch(N):
    """The initial arch, the spline through CONTROL_POINTS, with N vertices: (N, 3)."""
    return arch_curve(CONTROL_POINTS, N)


def wall_crossings(S, center=HOLE_CENTER, normal=WALL_NORMAL):
    """Where each seam j (the seam curve S[:, j] of a tube S: (N, M, 3)) first crosses the
    wall plane through center with the given normal, from its negative to its positive
    side: (M, 3). A seam that never crosses gives its point closest to the plane."""
    f = (S - center) @ normal                                     # signed distances (N, M)
    points = []
    for j in range(S.shape[1]):
        i = torch.nonzero((f[:-1, j] < 0) & (f[1:, j] >= 0)).flatten()
        if len(i) == 0:
            points.append(S[int(f[:, j].abs().argmin()), j])
            continue
        i = int(i[0])
        t = f[i, j] / (f[i, j] - f[i + 1, j])                     # linear interpolation
        points.append(S[i, j] + t * (S[i + 1, j] - S[i, j]))
    return torch.stack(points)
