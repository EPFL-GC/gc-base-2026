import glob
import json
import os
import time

import numpy as np
import polyscope as ps
import polyscope.imgui as psim
import torch

import plotting
import scene
from arch import A3, tube_strips, folds, unroll, layout, export_pdf
from cone_nets import cone_net
from optimization import end_match, hole_energy
from parametrization import f64, vertex_parametrization, spline_parametrization, scale_factor_parametrization
from strips import monge_surface

# Provided interactive design tool (do not edit). Two modes:
#
#   run_by_hand()   Task 1.1: a coarse Monge arch. Drag the red vertices until the last
#                   profile lands on the target foot (same colors on the same corners):
#                   each target corner grows when it is reached, all of them turn the
#                   target green. "Save" writes by_hand_<date>_<time>.json, "Load"
#                   reopens the latest one.
#   run(design)     Task 3: a cone-net arch through the hole in the wall. Drag the three
#                   red control points, change the target and the hole, and tick
#                   "Optimize" to let L-BFGS move the control points and the scale
#                   factors (your end_match + hole_energy). "Save design" writes
#                   design_<date>_<time>.json. Next to the arch, the unrolled strips are laid
#                   out on an A3 sheet at the printing scale, as in HW 3.1: set "mm per unit"
#                   so that they fit, then "Export PDF (A3)" writes them, to print at 100 %.
#
# Click a red point and drag its arrows. Quads where a strip folds are red.
# Undo: Cmd+Z (Ctrl+Z), redo: Cmd+Shift+Z, or the Undo / Redo buttons. They undo changes
# of the design (drags, optimizer runs, sliders), not of the view.

MANUAL_VERTICES, MANUAL_ROTATION = 8, scene.ROTATION
TOLERANCE = 0.1          # by hand: a corner is on target within TOLERANCE profile radii
DEFAULTS = dict(control_points=scene.CONTROL_POINTS.tolist(), a=[1.0] * 6, rotation=scene.END_ROTATION, end_radius=scene.END_RADIUS,
                hole_center=scene.HOLE_CENTER.tolist(), hole_radius=scene.HOLE_RADIUS, scale=100.0, flap=6.0)
N = 40                                           # directrix vertices of the optimized arch
W_A = 0.03                                   # penalty on a - 1, as in the notebook: no more scaling than needed


def _handles(points, indices):
    """One draggable point per index, each at the origin of its own transform."""
    handles = []
    for k in indices:
        h = ps.register_point_cloud(f"handle {k}", np.zeros((1, 3)), radius=0.012, color=(0.9, 0.1, 0.1))
        h.set_position(points[k])
        h.set_transform_gizmo_enabled(True)
        handles.append(h)
    return handles


def _dragged(handles, points, indices):
    """Copies the handle positions into points; True if one moved."""
    moved = False
    for h, k in zip(handles, indices):
        p = h.get_position()
        moved |= not np.allclose(p, points[k])
        points[k] = p
    return moved


class History:
    """Undo and redo of the design. snapshot() returns a copy of the design, restore(s)
    sets it back. A change that goes on over several frames (a drag, an optimizer run,
    a slider) is one step: it starts with the first frame that changes something, and
    ends with the first frame that changes nothing."""
    def __init__(self, snapshot, restore):
        self.snapshot, self.restore = snapshot, restore
        self.undo, self.redo, self.last, self.busy = [], [], snapshot(), False

    def frame(self, changed):
        """Call once per frame, after the frame's changes."""
        if changed and not self.busy:                  # a new change: remember the state before it
            self.undo.append(self.last)
            self.redo.clear()
        elif not changed and self.busy:                # the change is over
            self.last = self.snapshot()
        self.busy = changed

    def step(self, back):
        """Undo (back=True) or redo one step; False if there is nothing to do."""
        source, target = (self.undo, self.redo) if back else (self.redo, self.undo)
        if not source:
            return False
        target.append(self.snapshot())
        self.last, self.busy = source.pop(), False
        self.restore(self.last)
        return True

    def ui(self):
        """Undo / Redo buttons and keys: Cmd+Z (Ctrl+Z on Linux and Windows), Cmd+Shift+Z."""
        io = psim.GetIO()
        key = (io.KeyCtrl or io.KeySuper) and psim.IsKeyPressed(psim.ImGuiKey_Z, False)
        if psim.Button("Undo") or (key and not io.KeyShift):
            self.step(back=True)
        psim.SameLine()
        if psim.Button("Redo") or (key and io.KeyShift):
            self.step(back=False)


def run_by_hand():
    """Task 1.1: match the target foot by moving the vertices of a coarse Monge arch. A
    target corner lights up (larger) when the tube's corner of the same color is within
    TOLERANCE profile radii of it; with all of them, the target turns green: on target.
    "Save" writes by_hand_<date>_<time>.json, "Load" reopens the latest one (undoable).
    Returns the directrix (N, 3)."""
    X = scene.arch(MANUAL_VERTICES).numpy().copy()
    free = list(range(2, MANUAL_VERTICES - 2))        # the first two and last two are pinned
    P0, target = scene.foot_profile(), scene.target_foot(MANUAL_ROTATION)
    names = ["blue", "orange", "green", "red", "purple", "brown"]
    state = dict(text="", saved="", on_target=False)

    def update():
        Xt = torch.tensor(X, dtype=f64)
        S = monge_surface(Xt, scene.plane_normals(Xt), P0)
        flags = torch.stack([folds(s) for s in tube_strips(S)], dim=1)
        plotting.add_curve("directrix", Xt, radius=0.003)
        plotting.add_tube("tube", S, flags)
        lit = ((S[-1] - target).norm(dim=1) <= TOLERANCE * scene.RADIUS).tolist()
        state["on_target"] = all(lit)
        plotting.add_curve("target foot: outline", target, closed=True, radius=0.004 if all(lit) else 0.002,
                           color=(0.1, 0.7, 0.2) if all(lit) else (0.3, 0.3, 0.3))
        for j, p in enumerate(target):                 # lit corners are larger
            plotting.add_points(f"target corner {j}", p[None], radius=0.02 if lit[j] else 0.01,
                                color=plotting.CORNERS[j % len(plotting.CORNERS)])
        off = [names[j] for j in range(len(lit)) if not lit[j]]
        state["text"] = "\n".join(m for m in [
            "On target!" if all(lit) else "Not yet on target: " + ", ".join(off) + " corner" + ("s" if len(off) > 1 else "") + ".",
            "Some strips fold (red quads)." if flags.any() else "", state["saved"]] if m)

    plotting.clear()
    handles = _handles(X, free)

    def restore(snapshot):
        X[:] = snapshot
        for h, k in zip(handles, free):
            h.set_position(X[k])
        update()

    history = History(lambda: X.copy(), restore)

    def load():
        """Sets X to the latest by_hand_*.json of the working directory; True if it did."""
        paths = sorted(glob.glob("by_hand_*.json"))      # the names sort by date and time
        if not paths:
            state["saved"] = "No by_hand_*.json to load."
            update()
            return False
        with open(paths[-1]) as file:
            V = np.array(json.load(file)["vertices"], dtype=float)
        if V.shape != X.shape:
            state["saved"] = f"{paths[-1]} has {len(V)} vertices, not {len(X)}."
            update()
            return False
        X[:] = V
        for h, k in zip(handles, free):
            h.set_position(X[k])
        state["saved"] = f"Loaded {paths[-1]}."
        update()
        return True

    def callback():
        history.ui()
        moved = _dragged(handles, X, free)
        if moved:
            state["saved"] = ""
            update()
        if psim.Button("Load"):
            moved |= load()
        psim.SameLine()
        history.frame(moved)
        if psim.Button("Save"):
            path = time.strftime("by_hand_%Y-%m-%d_%H-%M-%S") + ".json"
            with open(path, "w") as file:
                json.dump(dict(vertices=X.tolist(), rotation=MANUAL_ROTATION, on_target=state["on_target"]), file, indent=1)
            state["saved"] = f"Saved {path}."
            update()
        psim.TextUnformatted(state["text"])

    update()
    plotting.show(callback)
    return torch.tensor(X, dtype=f64)


def run(design=None):
    """Task 3: design a cone-net arch through the hole, with the optimizer. design: a
    saved design_<...>.json to reopen. Returns the design (a dict, as saved)."""
    d = dict(DEFAULTS)
    if design is not None:
        with open(design) as file:
            d.update(json.load(file))
    Q = np.array(d["control_points"], dtype=float)
    pinned, free = [0, len(Q) - 1], list(range(1, len(Q) - 1))
    c0, scale_factors = scale_factor_parametrization(len(d["a"]), N)
    state = dict(running=False, text="", optimizer=None, saved="", flags=None, S=None)
    c = torch.tensor(d["a"], dtype=f64)

    def variables():
        q0, directrix = spline_parametrization(torch.tensor(Q, dtype=f64), pinned, N)
        return q0, directrix

    q, directrix = variables()
    P0 = scene.foot_profile()

    def target():
        return scene.target_foot(d["rotation"], d["end_radius"])

    def tube(q, c):
        X = directrix(q)
        return X, cone_net(X, scene.plane_normals(X), P0, scale_factors(c))

    def energy():
        X, S = tube(q, c)
        hc = torch.tensor(d["hole_center"], dtype=f64)
        return (end_match(S, target()) + hole_energy(S, hc, scene.WALL_NORMAL, d["hole_radius"])
                + W_A * ((scale_factors(c) - 1) ** 2).mean())

    def restart():                                      # new optimizer state after any change
        q.requires_grad_(True)
        c.requires_grad_(True)
        state["optimizer"] = torch.optim.LBFGS([q, c], max_iter=5, history_size=20, line_search_fn="strong_wolfe")

    def update():
        with torch.no_grad():
            X, S = tube(q, c)
            hc = torch.tensor(d["hole_center"], dtype=f64)
            e_end, e_hole = end_match(S, target()).item(), hole_energy(S, hc, scene.WALL_NORMAL, d["hole_radius"]).item()
        flags = torch.stack([folds(s) for s in tube_strips(S)], dim=1)
        state.update(flags=flags, S=S)
        plotting.add_curve("directrix", X, radius=0.003)
        plotting.add_tube("tube", S, flags).set_transparency(0.8)     # to see the hole through the tube
        plotting.add_target("target foot", target())
        plotting.add_wall(torch.tensor(d["hole_center"], dtype=f64), scene.WALL_NORMAL, d["hole_radius"])
        fits = show_strips(S, flags)
        a = scale_factors(c).detach()
        Xn = X.numpy()
        size = np.ptp(Xn[:, 0]) * d["scale"], Xn[:, 2].max() * d["scale"]
        state["text"] = "\n".join(m for m in [
            f"end match {e_end:.2e}, hole {e_hole:.2e}  (0 = met)",
            f"scale factors a in [{a.min().item():.3f}, {a.max().item():.3f}]",
            f"Arch: about {size[0]:.0f} mm wide, {size[1]:.0f} mm high.",
            "" if fits else "The strips do not fit on the A3 sheet: lower mm per unit.",
            "Some strips fold (red quads)." if flags.any() else "", state["saved"]] if m)

    def show_strips(S, flags):
        """As in HW 3.1: the unrolled strips, laid out on an A3 sheet at the printing scale, on the table next
        to the arch, one color per strip (as in the PDF), with its glue flap (black). Returns True if they fit."""
        state["pieces"], fits = layout([unroll(s) for s in tube_strips(S)], d["scale"], d["flap"])
        mm = 1 / d["scale"]                                             # the sheet, in model units
        gap = 0.4 * np.linalg.norm(Q[-1] - Q[0])                        # 40 % of the distance between the feet
        corner = np.array([S[..., 0].max().item() + gap, -A3[1] * mm / 2])   # beyond the end of the tube
        flat3d = lambda P: np.concatenate([P * mm + corner, np.zeros(P.shape[:-1] + (1,))], axis=-1)
        sheet = flat3d(np.array([[0, 0], [A3[0], 0], [A3[0], A3[1]], [0, A3[1]]]))
        plotting.add_curve("A3 sheet", sheet, closed=True, radius=0.001, color=(0.6, 0.6, 0.6))
        for k, (P, O) in enumerate(state["pieces"]):
            color = plotting.CORNERS[k % len(plotting.CORNERS)]
            mesh = plotting.add_surface(f"unrolled {k + 1}", flat3d(P), values=None, color=color)
            colors = np.where(flags[:, k].numpy()[:, None], plotting.FOLD, color)    # one color per quad
            mesh.add_color_quantity("folds", colors, defined_on="faces", enabled=True)
            if O is not None:                                           # flap: outer edge and prolonged rulings
                nodes = np.concatenate([flat3d(P[:, 0]), flat3d(O)])
                n = len(O)
                edges = [[n + i, n + i + 1] for i in range(n - 1)] + [[i, n + i] for i in range(n)]
                ps.register_curve_network(f"flap {k + 1}", nodes, np.array(edges), radius=0.0008, color=(0.1, 0.1, 0.1))
        return fits

    def save(path, pdf=False):
        d.update(control_points=Q.tolist(), a=c.detach().tolist())
        with torch.no_grad():
            X, S = tube(q, c)
            hc = torch.tensor(d["hole_center"], dtype=f64)
            checks = dict(end_match=end_match(S, target()).item(),
                          hole=hole_energy(S, hc, scene.WALL_NORMAL, d["hole_radius"]).item(),
                          folds=int(state["flags"].sum()))
        with open(path + ".json", "w") as file:
            json.dump({**d, "checks": checks}, file, indent=1)
        if pdf:
            pieces, fits = layout([unroll(s) for s in tube_strips(S)], d["scale"], d["flap"])     # as shown
            export_pdf(pieces, path + ".pdf", plotting.CORNERS)
            return f"Saved {path}.pdf and {path}.json." + ("" if fits else " The strips do not fit on A3: lower mm per unit.")
        return f"Saved {path}.json."

    plotting.clear()
    handles = _handles(Q, free)
    SLIDERS = ("rotation", "end_radius", "hole_radius", "hole_center")

    def snapshot():
        return dict(Q=Q.copy(), c=c.detach().clone(), **{k: list(d[k]) if isinstance(d[k], list) else d[k] for k in SLIDERS})

    def restore(s):
        nonlocal q, directrix
        Q[:] = s["Q"]
        with torch.no_grad():
            c.copy_(s["c"])
        d.update({k: list(s[k]) if isinstance(s[k], list) else s[k] for k in SLIDERS})
        q, directrix = variables()
        state.update(optimizer=None, running=False, saved="")
        for h, k in zip(handles, free):
            h.set_position(Q[k])
        update()

    history = History(snapshot, restore)

    def callback():
        nonlocal q, directrix
        history.ui()
        moved = False
        _, state["running"] = psim.Checkbox("Optimize", state["running"])
        if state["running"]:
            moved = True
            if state["optimizer"] is None:
                restart()
            state["optimizer"].step(lambda: (state["optimizer"].zero_grad(), E := energy(), E.backward(), E)[-1])
            with torch.no_grad():
                Q[free] = q.detach().numpy()
            for h, k in zip(handles, free):
                h.set_position(Q[k])
            state["saved"] = ""
            update()
        elif _dragged(handles, Q, free):
            moved = True
            q, directrix = variables()
            state["optimizer"], state["saved"] = None, ""
            update()
        changed = False
        for key, lo, hi in (("rotation", -90.0, 90.0), ("end_radius", 0.05, 0.25), ("hole_radius", 0.02, 0.15)):
            c_, d[key] = psim.SliderFloat(key.replace("_", " "), d[key], lo, hi)
            changed |= c_
        c_, d["hole_center"][1:] = psim.SliderFloat2("hole center (y, z)", d["hole_center"][1:], -0.3, 1.3)
        changed |= c_
        if psim.Button("Reset scale factors (a = 1)"):
            with torch.no_grad():
                c.fill_(1.0)
            changed = True
        if changed:
            state["optimizer"], state["saved"] = None, ""
            update()
        history.frame(moved or changed)
        changed_s, d["scale"] = psim.SliderFloat("mm per unit", d["scale"], 40.0, 200.0)       # the strips on A3
        changed_f, d["flap"] = psim.SliderFloat("flap width (mm)", d["flap"], 3.0, 15.0)
        if changed_s or changed_f:
            update()
        stamp = time.strftime("design_%Y-%m-%d_%H-%M-%S")
        if psim.Button("Save design"):
            state["saved"] = save(stamp)
            update()
        psim.SameLine()
        if psim.Button("Export PDF (A3)"):
            state["saved"] = save(stamp, pdf=True)
            update()
        psim.TextUnformatted(state["text"])

    update()
    plotting.show(callback)
    return save("design_autosave")


if __name__ == "__main__":
    run()
