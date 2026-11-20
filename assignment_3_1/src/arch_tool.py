import glob
import json
import os
import time

import numpy as np
import polyscope as ps
import polyscope.imgui as psim

import plotting
from arch import A3, arch_curve, arch_tube, tube_strips, folds, unroll, layout, export_pdf

# Provided interactive design tool for the paper arch (do not edit).
# Run it from the notebook, or as a script from the src folder: python arch_tool.py
#
# Click a red control point and drag its arrows to shape the arch. The tube is
# computed live by your monge_surface; quads where a strip would fold (your
# ruling_intersections) turn red. Next to the arch, the unrolled strips are laid
# out on an A3 sheet at the printing scale, each in the color of its 3D strip, with
# its glue flap (black): cut along the prolonged rulings, fold along the strip edge.
# Save design writes a new file arch_<date>_<time>.json, and Export PDF writes
# arch_<date>_<time>.pdf with its design. Closing the window saves the current design
# to arch_autosave.json. run() continues from the autosave; run("arch_<...>.json")
# reopens a saved design, and so does the "open design" list in the window.

CONTROL_POINTS = [[-0.8, 0, 0], [-0.6, 0, 0.9], [0.6, 0, 0.9], [0.8, 0, 0]]
# Colors of the three strips, the same in 3D and unrolled (matplotlib's C0, C1, C2);
# quads where a strip folds are red.
COLORS = [(0.122, 0.467, 0.706), (1.0, 0.498, 0.055), (0.173, 0.627, 0.173)]
FOLD = (0.839, 0.153, 0.157)


AUTOSAVE = "arch_autosave.json"


def run(design=None):
    """Opens the design tool on a saved design (a .json file), or on the autosave of
    the last session if design is None. Returns the design: control points, profile
    radius and angle, mm per unit, flap width."""
    state = dict(control_points=CONTROL_POINTS, radius=0.12, angle=0.0, scale=100.0, flap=6.0)
    design = design or AUTOSAVE
    if os.path.exists(design):
        with open(design) as file:
            state.update(json.load(file))
    elif design != AUTOSAVE:
        raise FileNotFoundError(design)
    C = np.array(state["control_points"], dtype=float)
    state.update(message="", saved="", colors=True, file=os.path.basename(design), handles=True)

    def save(path):
        state["control_points"] = C.tolist()
        keys = ("control_points", "radius", "angle", "scale", "flap")
        with open(path, "w") as file:
            json.dump({key: state[key] for key in keys}, file, indent=1)
        return {key: state[key] for key in keys}

    stamp = lambda: time.strftime("arch_%Y-%m-%d_%H-%M-%S")       # a new name for every save

    def load(path):
        with open(path) as file:
            loaded = json.load(file)
        if len(loaded["control_points"]) != len(C):
            state["saved"] = f"{path} has a different number of control points."
            return
        state.update(loaded, file=os.path.basename(path), saved=f"Opened {path}.")
        C[:] = np.array(loaded["control_points"], dtype=float)
        for k, handle in enumerate(handles, start=1):   # not while dragging: safe to move
            handle.set_position(C[k])
        update()
    plotting.clear()
    # Each control point sits at the origin of its own transform, moved to C[k]: the
    # gizmo is drawn at the transform's origin, i.e. on the point.
    handles = [ps.register_point_cloud(f"control point {k}", np.zeros((1, 3)), radius=0.012, color=(0.9, 0.1, 0.1))
               for k in range(1, len(C) - 1)]
    for k, handle in enumerate(handles, start=1):
        handle.set_position(C[k])
    for handle in handles:
        handle.set_transform_gizmo_enabled(True)

    def update():
        X = arch_curve(C)
        strips = tube_strips(arch_tube(X, state["radius"], state["angle"]))
        state["pieces"], fits = layout([unroll(strip) for strip in strips], state["scale"], state["flap"])
        plotting.add_curve("directrix", X, radius=0.002)
        mm = 1 / state["scale"]                      # the sheet, in model units, next to the arch
        corner = np.array([1.3 * np.abs(C[:, 0]).max(), -A3[1] * mm / 2])
        flat3d = lambda P: np.concatenate([P * mm + corner, np.zeros(P.shape[:-1] + (1,))], axis=-1)
        sheet = flat3d(np.array([[0, 0], [A3[0], 0], [A3[0], A3[1]], [0, A3[1]]]))
        plotting.add_curve("A3 sheet", sheet, closed=True, radius=0.001, color=(0.6, 0.6, 0.6))
        for k, (strip, (P, O)) in enumerate(zip(strips, state["pieces"])):
            colors = np.where(folds(strip).numpy()[:, None], FOLD, COLORS[k])   # one color per quad
            for name, S in ((f"strip {k + 1}", strip), (f"unrolled {k + 1}", flat3d(P))):
                mesh = plotting.add_surface(name, S, values=None, color=COLORS[k])
                mesh.add_color_quantity("folds", colors, defined_on="faces", enabled=True)
            if O is not None:                        # flap: outer edge and prolonged rulings
                nodes = np.concatenate([flat3d(P[:, 0]), flat3d(O)])
                n = len(O)
                edges = [[n + i, n + i + 1] for i in range(n - 1)] + [[i, n + i] for i in range(n)]
                ps.register_curve_network(f"flap {k + 1}", nodes, np.array(edges), radius=0.0008, color=(0.1, 0.1, 0.1))
        Xn = X.numpy()
        size = (np.ptp(Xn[:, 0]) + 2 * state["radius"]) * state["scale"], Xn[:, 2].max() * state["scale"]
        state["message"] = "\n".join(m for m in [
            f"Arch: about {size[0]:.0f} mm wide, {size[1]:.0f} mm high.",
            "" if fits else "The strips do not fit on the A3 sheet: lower mm per unit.",
            "Some strips fold (red quads)." if any(folds(s).any() for s in strips) else "",
            state["saved"]] if m)

    def callback():
        changed, state["handles"] = psim.Checkbox("show handles", state["handles"])
        if changed:
            for handle in handles:
                handle.set_transform_gizmo_enabled(state["handles"])
        moved = False
        for k, handle in enumerate(handles, start=1):   # never reset a gizmo while it is dragged
            position = handle.get_position()
            moved |= not np.allclose(position, C[k])
            C[k] = position
        changed_r, state["radius"] = psim.SliderFloat("profile radius", state["radius"], 0.02, 0.3)
        changed_a, state["angle"] = psim.SliderFloat("profile angle", state["angle"], 0.0, 2 * np.pi / 3)
        changed_s, state["scale"] = psim.SliderFloat("mm per unit", state["scale"], 40.0, 200.0)
        changed_f, state["flap"] = psim.SliderFloat("flap width (mm)", state["flap"], 3.0, 15.0)
        if moved or changed_r or changed_a or changed_s or changed_f:
            state["saved"] = ""
            update()
        _, state["colors"] = psim.Checkbox("colors in PDF", state["colors"])
        if psim.Button("Export PDF (A3)"):
            name = stamp()
            export_pdf(state["pieces"], name + ".pdf", COLORS if state["colors"] else None)
            save(name + ".json")
            state["file"] = name + ".json"
            state["saved"] = f"Saved {name}.pdf (print it on A3 at 100 % scale) and its design {name}.json."
            update()
        psim.SameLine()
        if psim.Button("Save design"):
            name = stamp()
            save(name + ".json")
            state["file"] = name + ".json"
            state["saved"] = f"Saved {name}.json."
            update()
        if psim.BeginCombo("open design", state["file"]):            # saved designs, newest first
            for path in sorted(glob.glob("arch_*.json"), reverse=True):
                if psim.Selectable(path, path == state["file"]):
                    load(path)
            psim.EndCombo()
        psim.TextUnformatted(state["message"])

    update()
    plotting.show(callback)
    return save(AUTOSAVE)                            # closing the window keeps the design


if __name__ == "__main__":
    run()
