import os

import numpy as np
import polyscope as ps

from spec import BULB, BULB_RADIUS, SHEET, STAND_CENTER, STAND_RADIUS, TABLE_MAX, TABLE_MIN

# Provided plotting helpers (do not edit), as in HW 3.2. 3D views use Polyscope:
#   clear(); add_...(); show(callback)
# Set the environment variable HW3_HEADLESS=1 to run without a window.

HEADLESS = bool(os.environ.get("HW3_HEADLESS"))
CORNERS = [(0.122, 0.467, 0.706), (1.0, 0.498, 0.055), (0.173, 0.627, 0.173),
           (0.839, 0.153, 0.157), (0.580, 0.404, 0.741), (0.549, 0.337, 0.294)]
TUBE, FOLD, HANDLE, PINNED = (0.85, 0.85, 0.85), (0.839, 0.153, 0.157), (0.9, 0.1, 0.1), (0.35, 0.35, 0.35)
TUBE_ALPHA = 0.8                                     # the tube, slightly see-through: the directrix shows inside


def to_np(x):
    return x.detach().numpy() if hasattr(x, "detach") else np.asarray(x)


def clear():
    """Start a new 3D scene."""
    if not ps.is_initialized():
        ps.set_verbosity(0)
        ps.init("openGL_mock" if HEADLESS else "auto")
        ps.set_up_dir("z_up")
        ps.set_front_dir("neg_y_front")
        ps.set_ground_plane_mode("none")
        ps.set_give_focus_on_show(True)
    ps.remove_all_structures()


def add_curve(name, X, closed=False, **kwargs):
    """Polyline X: (N, 3), black unless a color is given."""
    kwargs.setdefault("color", (0.0, 0.0, 0.0))
    return ps.register_curve_network(name, to_np(X), "loop" if closed else "line", enabled=True, **kwargs)


def add_points(name, P, **kwargs):
    return ps.register_point_cloud(name, to_np(P).reshape(-1, 3), enabled=True, **kwargs)


def add_quads(name, V, F, colors=None, **kwargs):
    """A mesh of quads, F (K, 4) indices into V (n, 3); colors: one per quad (K, 3), or None."""
    mesh = ps.register_surface_mesh(name, to_np(V), np.asarray(F), enabled=True, **kwargs)
    if colors is not None:
        mesh.add_color_quantity("colors", np.asarray(colors), defined_on="faces", enabled=True)
    return mesh


def tube_faces(N, M):
    """Quad indices of a tube grid (N, M) with a closed profile, quad (i, j) at row i * M + j."""
    return np.array([[i * M + j, i * M + (j + 1) % M, (i + 1) * M + (j + 1) % M, (i + 1) * M + j]
                     for i in range(N - 1) for j in range(M)])


def add_tube(name, S, flags=None, transparency=TUBE_ALPHA):
    """Tube S (N, M, 3), light gray, quads flagged True red (flags: (N-1, M) bool); transparency: its opacity."""
    S = to_np(S)
    N, M, _ = S.shape
    colors = None if flags is None else np.where(to_np(flags).reshape(-1, 1), FOLD, TUBE)
    return add_quads(name, S.reshape(-1, 3), tube_faces(N, M), colors, color=TUBE, edge_width=0.5,
                     transparency=transparency)


def add_scene():
    """The stand area, the table, the ball and the floor."""
    t = np.linspace(0, 2 * np.pi, 97)[:-1]
    c = to_np(STAND_CENTER)
    disc = np.stack([c[0] + STAND_RADIUS * np.cos(t), c[1] + STAND_RADIUS * np.sin(t), 0 * t + 0.1], 1)
    ps.register_surface_mesh("stand area", np.vstack([disc, [[c[0], c[1], 0.1]]]), [[96, k, (k + 1) % 96] for k in range(96)],
                             color=(0.12, 0.43, 0.70), transparency=0.4)
    lo, hi = to_np(TABLE_MIN), to_np(TABLE_MAX)
    V = np.array([[x, y, z] for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])])
    ps.register_surface_mesh("table", V, [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]],
                             color=(0.75, 0.62, 0.45), transparency=0.5)
    ball = add_points("ball", BULB[None], color=(1.0, 0.93, 0.6))
    ball.set_radius(BULB_RADIUS, relative=False)
    g = np.arange(-300.0, 301.0, 50.0)
    n = len(g)
    nodes = [[x, y, 0.0] for x in (-300.0, 300.0) for y in g] + [[x, y, 0.0] for x in g for y in (-300.0, 300.0)]
    edges = [[k, k + n] for k in range(n)] + [[2 * n + 2 * k, 2 * n + 2 * k + 1] for k in range(n)]
    ps.register_curve_network("floor (50 mm grid)", np.array(nodes), np.array(edges), radius=0.0005, color=(0.7, 0.7, 0.7))
    add_axes()


AXES = (("x", (1.0, 0.0, 0.0), (0.85, 0.15, 0.15)), ("y", (0.0, 1.0, 0.0), (0.15, 0.65, 0.15)),
        ("z", (0.0, 0.0, 1.0), (0.15, 0.35, 0.9)))


def add_axes(length=100.0):
    """The world axes at the origin, length mm: x red, y green, z blue, each with a ball at its tip."""
    add_points("origin", np.zeros((1, 3)), radius=0.004, color=(0.1, 0.1, 0.1))
    for name, d, color in AXES:
        tip = length * np.array(d)
        add_curve(f"{name} axis", np.array([[0.0, 0.0, 0.0], tip]), radius=0.002, color=color)
        add_points(f"{name} axis tip", tip[None], radius=0.005, color=color)


def sheet_origin(k):
    """Where sheet k lies on the floor, beside the scene: two columns, in front (-y)."""
    return np.array([-420.0 + (k % 2) * (SHEET[0] + 20.0), -330.0 - SHEET[1] - (k // 2) * (SHEET[1] + 20.0)])


def frame_scene():
    """Point the camera at the whole scene, from the front, slightly above and to the side."""
    ps.update_scene_extents()
    low, high = ps.get_bounding_box()
    center, size = (low + high) / 2, max(np.linalg.norm(high - low), 1e-6)
    ps.look_at(center + size * np.array([0.5, -1.0, 0.7]), center)


def show(callback=None):
    """Open the viewer; close the window to continue. callback: called every frame (the panels)."""
    frame_scene()
    if HEADLESS:
        return
    if callback is not None:
        ps.set_user_callback(callback)
    print("3D viewer open in a separate window: close it to continue.", flush=True)
    ps.show()
    ps.clear_user_callback()
