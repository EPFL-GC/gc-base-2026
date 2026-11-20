import os
import traceback

import numpy as np
import polyscope as ps
import polyscope.imgui as psim
import torch
from matplotlib.colors import LinearSegmentedColormap

from strips import quad_planarity

# Provided plotting helpers (do not edit). 3D views use Polyscope:
#   clear(); add_...(); show()
# show() opens a window; close it to continue.
# Set the environment variable HW3_HEADLESS=1 to run without a window.

HEADLESS = bool(os.environ.get("HW3_HEADLESS"))

# Surfaces colored by values (name -> mesh, colors, label), and whether the colors are shown.
# show() adds a checkbox to switch to the plain surface colors.
_values = dict(shown=True, surfaces={})


def to_np(x):
    return x.detach().numpy() if hasattr(x, "detach") else np.asarray(x)


def clear():
    """Start a new 3D scene. Structures are always registered with enabled=True:
    Polyscope remembers, by name, if a structure was hidden in an earlier scene."""
    if not ps.is_initialized():
        ps.set_verbosity(0)              # no start-up messages
        ps.init("openGL_mock" if HEADLESS else "auto")
        ps.set_up_dir("z_up")
        ps.set_front_dir("neg_y_front")
        ps.set_ground_plane_mode("none")
        ps.set_give_focus_on_show(True)   # bring the window to the front
    ps.remove_all_structures()
    _values.update(shown=True, surfaces={})


def add_curve(name, X, closed=False, **kwargs):
    """Polyline X: (N, 3), black unless a color is given."""
    kwargs.setdefault("color", (0.0, 0.0, 0.0))
    return ps.register_curve_network(name, to_np(X), "loop" if closed else "line", enabled=True, **kwargs)


def add_segments(name, A, B, **kwargs):
    """Segments from A[k] to B[k], A and B: (K, 3). Thin and gray unless given."""
    A, B = to_np(A), to_np(B)
    keep = np.linalg.norm(B - A, axis=1) > 1e-9          # zero-length edges can hang the GPU (NaN)
    A, B = A[keep], B[keep]
    kwargs.setdefault("color", (0.6, 0.6, 0.6))
    kwargs.setdefault("radius", 0.001)
    edges = np.stack([np.arange(len(A)), len(A) + np.arange(len(A))], axis=1)
    return ps.register_curve_network(name, np.concatenate([A, B]), edges, enabled=True, **kwargs)


def add_ruled_strip(name, X, W, meeting=None, offset=(0.0, 0.0, 0.0)):
    """Curve X with rulings W, as a strip. meeting: the points where consecutive
    rulings meet, (N-1, 3), drawn in purple with the rulings extended to them (gray).
    offset: where to move everything."""
    o = torch.as_tensor(offset, dtype=torch.float64)
    add_curve(f"{name}: curve", X + o)
    add_surface(f"{name}: strip", torch.stack([X, X + W], dim=1) + o)
    if meeting is not None:
        add_segments(f"{name}: extended rulings", torch.cat([X[:-1], X[1:]]) + o, torch.cat([meeting, meeting]) + o)
        add_points(f"{name}: meeting points", meeting + o, color=REGRESSION)
        if (meeting[1:] - meeting[:-1]).norm(dim=1).max() > 1e-9:   # not for a cone: one point,
            add_curve(f"{name}: edge of regression", meeting + o, color=REGRESSION)   # zero-length edges


def add_points(name, P, **kwargs):
    """Points P: (K, 3). Rows with NaN or infinite values are skipped."""
    P = to_np(P)
    return ps.register_point_cloud(name, P[np.isfinite(P).all(axis=1)], enabled=True, **kwargs)


# All vectors are drawn with the same size, relative to the size of the scene.
VECTOR_LENGTH, VECTOR_RADIUS = 0.1, 0.004
# Same colors as the handout figures: tangents yellow (#ebc313), d1 blue, d2 orange (matplotlib C0, C1).
TANGENT, D1, D2 = (0.922, 0.765, 0.075), (0.122, 0.467, 0.706), (1.0, 0.498, 0.055)
# Points where rulings meet, and edges of regression: purple, as in the handout.
REGRESSION = (0.580, 0.404, 0.741)


def add_vectors(structure, name, V, **kwargs):
    """One vector per point of a curve or point cloud: V (N, 3). Only directions are shown.
    Yellow (the tangent color) unless a color is given."""
    kwargs.setdefault("color", TANGENT)
    structure.add_vector_quantity(name, np.nan_to_num(to_np(V)), enabled=True,
                                  length=VECTOR_LENGTH, radius=VECTOR_RADIUS, **kwargs)


def add_frames(name, X, frames):
    """Frames (N, 3, 3) at the vertices X: d1 in blue, d2 in orange."""
    pc = ps.register_point_cloud(name, to_np(X), radius=0.002, enabled=True)
    add_vectors(pc, "d1", frames[:, 1], color=D1)
    add_vectors(pc, "d2", frames[:, 2], color=D2)
    return pc


# Values on quads: blue (negative), white (zero), red (positive).
VALUES_CMAP = LinearSegmentedColormap.from_list("values", [(0.23, 0.30, 0.75), (1, 1, 1), (0.71, 0.02, 0.15)], N=257)


def surface_planarity(S, closed=False):
    """quad_planarity of every quad of the grid S: (N, M, 3) -> (N-1, M-1), or (N-1, M) if closed."""
    S = torch.as_tensor(S)
    M = S.shape[1]
    cols = range(M) if closed else range(M - 1)
    return torch.stack([quad_planarity(S[:, j], S[:, (j + 1) % M] - S[:, j]) for j in cols], dim=1)


def add_surface(name, S, values="planarity", closed=False, vmax=None, label="planarity", **kwargs):
    """Quad grid S: (N, M, 3). closed: the profile (M direction) is a closed polygon.
    values: one number per quad, (N-1, M-1) or (N-1, M) if closed; (N-1,) for a strip.
    By default the quads are colored by their planarity (your quad_planarity, white
    when planar), with vmax = 0.1; values=None: no colors. label: what the values are,
    for the checkbox that hides them. color=(r, g, b): the plain color, without values."""
    if isinstance(values, str):
        try:
            values, vmax = surface_planarity(S, closed), vmax or 0.1
        except NotImplementedError:                       # quad_planarity not implemented yet
            values = None
    S = to_np(S)
    N, M = S.shape[:2]
    i, j = np.meshgrid(np.arange(N - 1), np.arange(M if closed else M - 1), indexing="ij")
    j1 = (j + 1) % M
    F = np.stack([i * M + j, (i + 1) * M + j, (i + 1) * M + j1, i * M + j1], axis=-1).reshape(-1, 4)
    mesh = ps.register_surface_mesh(name, S.reshape(-1, 3), F, edge_width=1.0, enabled=True, **kwargs)
    if values is not None:
        values = to_np(values).reshape(-1)
        vmax = vmax or max(np.abs(values).max(), 1e-12)
        colors = VALUES_CMAP(0.5 + 0.5 * np.clip(values / vmax, -1, 1))[:, :3]
        mesh.add_color_quantity("colors", colors, defined_on="faces", enabled=_values["shown"])
        _values["surfaces"][name] = (mesh, colors, label)
        mesh.add_scalar_quantity("values", values, defined_on="faces")   # to inspect the numbers
    return mesh


def frame_scene():
    """Point the camera at the whole scene, from the front, slightly above and to the side."""
    ps.update_scene_extents()
    low, high = ps.get_bounding_box()
    center, size = (low + high) / 2, max(np.linalg.norm(high - low), 1e-6)
    ps.look_at(center + size * np.array([0.5, -1.0, 0.7]), center)


def show(callback=None):
    """Open the viewer; close the window to continue.
    callback: optional function called every frame, e.g. to draw sliders."""
    frame_scene()

    def frame():
        if _values["surfaces"]:
            labels = " / ".join(sorted({label for _, _, label in _values["surfaces"].values()}))
            changed, _values["shown"] = psim.Checkbox(f"color quads by {labels}", _values["shown"])
            if changed:
                for mesh, colors, _ in _values["surfaces"].values():
                    mesh.add_color_quantity("colors", colors, defined_on="faces", enabled=_values["shown"])
        if callback is not None and not failed:
            try:
                callback()
            except Exception:                    # an error here would kill the Jupyter kernel
                traceback.print_exc()
                print("The viewer callback failed (see above) and is now disabled: close the window.", flush=True)
                failed.append(True)

    failed = []
    if not HEADLESS:
        ps.set_user_callback(frame)
        print("3D viewer open in a separate window: close it to continue.", flush=True)
        ps.show()
        ps.clear_user_callback()
