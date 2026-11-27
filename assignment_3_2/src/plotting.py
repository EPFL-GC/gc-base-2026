import os
import time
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



def optimize_in_viewer(optimize, energy, variables, redraw, title="", weights=None, **kwargs):
    """Opens the viewer with an Optimize button: it runs optimize(energy, variables, **kwargs)
    from the initial variables, then plays back the variables at every evaluation of the
    energy; the slider goes through them. redraw() draws the current variables, and may
    return a line of text shown below the objective.
    weights: a dict {name: value} that energy() reads, e.g. weights["w"]; each gets a
    slider (0 to 1, logarithmic), and the next Optimize uses the new values.
    Closing the window keeps the optimized variables (if you did not press Optimize, the
    optimizer runs then). Returns the list returned by optimize."""
    initial = [v.detach().clone() for v in variables]
    run = dict(history=None, frames=[], final=None, shown=0, playing=False, start=0.0, info="", used=None)
    weights = {} if weights is None else weights

    def set_to(values):
        with torch.no_grad():
            for v, x in zip(variables, values):
                v.copy_(x)

    def recorded():
        E = energy()
        run["frames"].append([v.detach().clone() for v in variables])
        return E

    def optimize_now():
        set_to(initial)
        run["frames"] = []
        run["used"] = dict(weights)
        run["history"] = optimize(recorded, variables, **kwargs)
        run["final"] = [v.detach().clone() for v in variables]

    def show_frame(k):
        run["shown"] = k
        set_to(run["frames"][k])
        with torch.no_grad():
            run["info"] = redraw() or ""

    def callback():
        if title:
            psim.TextUnformatted(title)
        for name in weights:
            _, weights[name] = psim.SliderFloat(name, weights[name], 0.0, 1.0, "%.4g", psim.ImGuiSliderFlags_Logarithmic)
        if psim.Button("Optimize"):
            optimize_now()
            run.update(playing=bool(run["frames"]), start=time.perf_counter(), shown=-1)
        if run["used"] is not None and run["used"] != weights:
            psim.TextUnformatted("Weights changed: press Optimize.")
        if run["history"] is not None and run["frames"]:
            n = len(run["frames"])
            if run["playing"]:
                duration = min(max(n / 30, 2.0), 4.0)
                k = min(int((time.perf_counter() - run["start"]) / duration * n), n - 1)
                if k != run["shown"]:
                    show_frame(k)
                run["playing"] = k < n - 1
            changed, k = psim.SliderInt("evaluation", max(run["shown"], 0), 0, n - 1)
            if changed:
                run["playing"] = False
                show_frame(k)
            E = run["history"][min(max(run["shown"], 0), len(run["history"]) - 1)] if run["history"] else float("nan")
            psim.TextUnformatted(f"objective {E:.2e} (evaluation {max(run['shown'], 0)} of {n})")
        if run["info"]:
            psim.TextUnformatted(run["info"])

    with torch.no_grad():
        run["info"] = redraw() or ""
    show(callback)
    if run["history"] is None:
        optimize_now()
    set_to(run["final"])
    return run["history"]

# ----------------------------- HW 3.2 additions -----------------------------

# One color per profile corner (matplotlib's C0, C1, C2, C3, C4, C5): corner j of the
# tube's last profile should land on the target corner of the same color.
CORNERS = [(0.122, 0.467, 0.706), (1.0, 0.498, 0.055), (0.173, 0.627, 0.173),
           (0.839, 0.153, 0.157), (0.580, 0.404, 0.741), (0.549, 0.337, 0.294)]
TUBE, FOLD = (0.85, 0.85, 0.85), (0.839, 0.153, 0.157)


def add_corners(name, P, radius=0.008):
    """Points P (M, 3), point j in the color CORNERS[j]."""
    pc = add_points(name, P, radius=radius)
    pc.add_color_quantity("corner", np.array([CORNERS[j % len(CORNERS)] for j in range(len(P))]), enabled=True)
    return pc


def add_target(name, target):
    """Target profile (M, 3): its outline and its colored corners."""
    add_curve(f"{name}: outline", target, closed=True, radius=0.002, color=(0.3, 0.3, 0.3))
    return add_corners(f"{name}: corners", target, radius=0.012)


def add_tube(name, S, flags=None):
    """Tube S (N, M, 3) with a closed profile, light gray, quads flagged True red
    (flags: (N-1, M) bool, e.g. the fold-overs), last profile with colored corners."""
    mesh = add_surface(name, S, values=None, closed=True, color=TUBE)
    if flags is not None:
        colors = np.where(to_np(flags).reshape(-1, 1), FOLD, TUBE)
        mesh.add_color_quantity("folds", colors, defined_on="faces", enabled=True)
    add_corners(f"{name}: last profile", S[-1])
    return mesh


def add_wall(center, normal, radius, size=0.6):
    """The wall: a square plate of side 2 size through center, normal to normal, drawn
    transparent, with the hole (a circle of the given radius) in red."""
    c, n = to_np(center), to_np(normal)
    u = np.cross(n, [0.0, 0.0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    W = np.array([c + size * (s * u + t * v) for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    W[:, 2] = np.maximum(W[:, 2], 0.0)                     # stands on the table
    ps.register_surface_mesh("wall", W, np.array([[0, 1, 2, 3]]), color=(0.7, 0.7, 0.7),
                             transparency=0.3, enabled=True)
    t = np.linspace(0, 2 * np.pi, 64, endpoint=False)[:, None]
    add_curve("hole", c + radius * (np.cos(t) * u + np.sin(t) * v), closed=True, radius=0.002, color=FOLD)


def plot_convergence(histories, title=""):
    """Energy at every evaluation, one line per run: histories = {label: list}."""
    import matplotlib.pyplot as plt
    for label, h in histories.items():
        plt.semilogy(range(1, len(h) + 1), h, label=label)
    plt.xlabel("energy evaluations")
    plt.ylabel("energy")
    plt.title(title)
    plt.grid(True, which="both")
    plt.legend()
    plt.show()
