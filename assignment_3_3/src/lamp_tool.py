"""The design tool of the lamp (provided; do not edit). From the folder assignment_3_3:

    python src/lamp_tool.py                       # start from the default sketch
    python src/lamp_tool.py design_<...>.json     # reopen a saved design

Panels, on the right:
  Design      click a red control point of the directrix or a blue corner of the base profile to select it
              (yellow; clicks reach through the tube), then drag its arrows or type its position; insert, remove
              and pin points (pinned: gray, the optimizer does not move them). The scale factors work the same
              way, with a slider for the selected value: a natural spline through values c, evenly spaced along
              the directrix. The end tangent can be pinned too. "tube opacity" (top) makes the tube see-through. The base (point 0
              and the profile) is yours to draw: the optimizer never moves it. Keep it inside the stand area.
              The arrows at the origin are the axes: x red, y green, z blue, 100 mm long.
  Optimize    tick "Optimize" to minimize the weighted sum of the energies of energies.py, starting from the
              current design: one weight per energy, and its current value (weight x energy). While it runs,
              the points follow the optimizer; untick it to edit again.
  Check       the report of check_lamp.py on the current lamp, and the numbers behind it.
  Fabricate   the pieces on their sheets, on the floor in front of the table. "Save (json)" writes
              design_<date>_<time>.json (the lamp, the weights and every step since the sketch), to resume later;
              "Export (json, obj, pdf)" also writes the OBJ and the PDF of the sheets, to submit and build.
              "Load (json)..." opens one of the designs in this folder in place of the current one (save that
              first). Closing the window saves design_autosave.json.
Undo: Cmd+Z (Ctrl+Z), redo: Cmd+Shift+Z, or the buttons. They undo changes of the design, not of the view.

Runs single-threaded (torch.set_num_threads(1)), so that the same steps give exactly the same lamp on this machine.
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import polyscope as ps
import polyscope.imgui as psim
import torch

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))                                  # check_lamp.py
import check_lamp                                                   # noqa: E402
import plotting                                                     # noqa: E402
from energies import ENERGIES                                       # noqa: E402
from fabrication import COLORS, export_obj, export_pdf, plan_sheets  # noqa: E402
from lamp import Lamp, polygon                                      # noqa: E402
from spec import SHEET, SHEET_BUDGET                                # noqa: E402

torch.set_num_threads(1)
RED, YELLOW, GREEN = (1.0, 0.35, 0.3, 1.0), (1.0, 0.8, 0.2, 1.0), (0.4, 0.85, 0.4, 1.0)
PICK_ANGLE = 0.015                                  # click tolerance, radians from the mouse ray (~1 deg)


class History:
    """Undo and redo, as in HW 3.2. snapshot() returns a copy of the design, restore(s) sets it back. A change that
    goes on over several frames (a drag, an optimizer run) is one step: it starts with the first frame that changes
    something, and ends with the first frame that changes nothing."""
    def __init__(self, snapshot, restore):
        self.snapshot, self.restore = snapshot, restore
        self.undo, self.redo, self.last, self.busy = [], [], snapshot(), False

    def frame(self, changed):
        """Call once per frame, after the frame's changes. -> True when a change has just ended."""
        ended = not changed and self.busy
        if changed and not self.busy:
            self.undo.append(self.last)
            self.redo.clear()
        elif ended:
            self.last = self.snapshot()
        self.busy = changed
        return ended

    def step(self, back):
        source, target = (self.undo, self.redo) if back else (self.redo, self.undo)
        if not source:
            return False
        target.append(self.snapshot())
        self.last, self.busy = source.pop(), False
        self.restore(self.last)
        return True

    def ui(self):
        io = psim.GetIO()
        key = (io.KeyCtrl or io.KeySuper) and psim.IsKeyPressed(psim.ImGuiKey_Z, False)
        if psim.Button("Undo") or (key and not io.KeyShift):
            self.step(back=True)
        psim.SameLine()
        if psim.Button("Redo") or (key and io.KeyShift):
            self.step(back=False)


def src_hash():
    """Fingerprint of the code in src/: saved with the design, to tell if the code changed since."""
    h = hashlib.sha256()
    for p in sorted(HERE.glob("*.py")):
        h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()[:16]


class Tool:
    def __init__(self, design=None):
        d = json.loads(Path(design).read_text()) if design else None
        self.lamp = Lamp.from_dict(d["lamp"]) if d else Lamp()
        self.defaults = {k: w for k, (_, w) in ENERGIES.items()}
        self.weights = {**self.defaults, **(d["weights"] if d else {})}
        self.steps = list(d["steps"]) if d else [dict(kind="sketch", lamp=self.lamp.to_dict())]
        self.missing = set()                       # energies that raise NotImplementedError (tasks not done yet)
        self.running, self.optimizer, self.evaluations, self.ran = False, None, 0, False
        self.report, self.measures, self.values, self.plan, self.message = [], {}, {}, None, ""
        self.point, self.corner, self.sides, self.radius = 0, 0, 3, 40.0
        self.selected = None                       # ("point", k) or ("corner", j): the handle with the arrows
        self.show_sheets, self.plan_dirty, self.frames = True, True, 0
        self.handles, self.scale, self.press, self.opacity = [], 0, None, plotting.TUBE_ALPHA
        self.curve = []                            # total energy after each optimizer step (the plot)
        self.history = History(self.lamp.to_dict, self.restore)

    # ---- energies and optimizer

    def terms(self):
        """{name: unweighted energy} of the current geometry, skipping the energies not implemented yet."""
        X, S = self.lamp.geometry()
        out = {}
        for k, (f, _) in ENERGIES.items():
            if k not in self.missing:
                try:
                    out[k] = f(self.lamp, X, S)
                except NotImplementedError:
                    self.missing.add(k)
        return out

    def energy(self):
        return sum(self.weights[k] * v for k, v in self.terms().items() if self.weights[k] > 0)

    def optimize_step(self, iterations=5):
        """A few L-BFGS iterations, continuing the current run (a new run after any edit)."""
        if self.optimizer is None:
            for v in self.lamp.variables():
                v.requires_grad_(True)
            self.optimizer = torch.optim.LBFGS(self.lamp.variables(), max_iter=iterations, history_size=20,
                                               line_search_fn="strong_wolfe")

        def closure():
            self.optimizer.zero_grad()
            E = self.energy()
            E.backward()
            self.evaluations += 1
            return E
        E = float(self.optimizer.step(closure).detach())
        self.curve = (self.curve + [E])[-300:]
        self.ran = True

    def edited(self):
        """After any change by hand: the optimizer starts afresh from the new design."""
        self.optimizer = None
        self.plan_dirty = True

    # ---- the scene

    def build_handles(self):
        for h in self.handles:
            ps.remove_point_cloud(h.get_name(), False)
        Q, P = self.lamp.Q.detach().numpy(), self.lamp.P.detach().numpy()
        pinned = self.lamp.pinned
        self.handles = []
        for k, q in enumerate(Q):
            h = plotting.add_points(f"control point {k}", np.zeros((1, 3)), radius=0.006)
            h.set_position(q)
            self.handles.append(h)
        for j, p in enumerate(P):
            h = plotting.add_points(f"profile corner {j}", np.zeros((1, 3)), radius=0.006)
            h.set_position([Q[0, 0] + p[0], Q[0, 1] + p[1], 0.0])
            self.handles.append(h)
        for h in self.handles:                                        # arrows only: no rotation rings, no scaling
            g = h.get_transformation_gizmo()
            g.set_allow_rotation(False)
            g.set_allow_scaling(False)
        self.select(self.selected)

    def select(self, which):
        """Gives the arrows to one handle (or none): ("point", k) or ("corner", j); highlights it in yellow."""
        K, M = len(self.lamp.Q), len(self.lamp.P)
        if which is not None and which[1] >= (K if which[0] == "point" else M):
            which = None
        self.selected = which
        if which is not None:
            setattr(self, which[0], which[1])                         # self.point or self.corner
        pinned = self.lamp.pinned
        for i, h in enumerate(self.handles):
            this = ("point", i) if i < K else ("corner", i - K)
            movable = (i not in pinned or i == 0) if i < K else True      # the base: by hand
            h.set_transform_gizmo_enabled(this == which and movable and not self.running)
            h.set_color((1.0, 0.85, 0.1) if this == which else plotting.HANDLE if i < K and movable
                        else plotting.PINNED if i < K else plotting.CORNERS[0])

    def pick(self):
        """Selects the point the user clicked on, if any, even inside the tube: the one closest to the ray through
        the mouse (within PICK_ANGLE). Polyscope's own pick would stop at the tube, which hides the directrix."""
        if ps.have_selection():
            ps.reset_selection()
        io = psim.GetIO()
        if io.WantCaptureMouse:
            return
        if psim.IsMouseClicked(0):
            self.press = psim.GetMousePos()
        if not psim.IsMouseReleased(0) or self.press is None:
            return
        (x, y), (x0, y0), self.press = psim.GetMousePos(), self.press, None
        if (x - x0) ** 2 + (y - y0) ** 2 > 16:                          # a drag (orbit, an arrow), not a click
            return
        o = np.array(ps.get_view_camera_parameters().get_position())
        d = np.array(ps.screen_coords_to_world_ray((x, y)))
        d /= np.linalg.norm(d)
        Q, P = self.lamp.Q.detach().numpy(), self.lamp.P.detach().numpy()
        points = [(("point", k), q) for k, q in enumerate(Q)]
        points += [(("corner", j), np.array([Q[0, 0] + p[0], Q[0, 1] + p[1], 0.0])) for j, p in enumerate(P)]
        best = None
        for which, p in points:
            t = (p - o) @ d
            if t > 0:
                angle = np.linalg.norm(p - o - t * d) / t
                if angle < PICK_ANGLE and (best is None or angle < best[0]):
                    best = (angle, which)
        if best is not None:
            self.select(best[1])

    def place_handles(self):
        Q, P = self.lamp.Q.detach().numpy(), self.lamp.P.detach().numpy()
        for h, q in zip(self.handles, Q):
            h.set_position(q)
        for h, p in zip(self.handles[len(Q):], P):
            h.set_position([Q[0, 0] + p[0], Q[0, 1] + p[1], 0.0])

    def read_handles(self):
        """Copies the dragged handles into the lamp; True if one moved."""
        Q, P = self.lamp.Q.detach().numpy().copy(), self.lamp.P.detach().numpy().copy()
        moved = False
        for j, h in enumerate(self.handles[len(Q):]):                # corners first, relative to the old base
            p = h.get_position()
            if not np.allclose(p, [Q[0, 0] + P[j, 0], Q[0, 1] + P[j, 1], 0.0]):
                P[j], moved = p[:2] - Q[0, :2], True
        for k, h in enumerate(self.handles[:len(Q)]):
            p = h.get_position()
            if not np.allclose(p, Q[k]):
                Q[k], moved = p, True
        if moved:
            Q[0, 2] = 0.0                                             # the base stays on the ground
            with torch.no_grad():
                self.lamp.Q.copy_(torch.tensor(Q))
                self.lamp.P.copy_(torch.tensor(P))
            self.place_handles()
        return moved

    def redraw(self, check=True):
        """Draws the lamp; check: also run check_lamp (skipped on most frames while the optimizer runs)."""
        with torch.no_grad():
            X, S = self.lamp.geometry()
            self.values = {k: self.weights[k] * float(v) for k, v in self.terms().items()}
        S = S.numpy()
        plotting.add_curve("directrix", X, radius=0.0015, color=(0.8, 0.1, 0.1))
        plotting.add_curve("control polygon", self.lamp.Q, radius=0.0006, color=(0.5, 0.5, 0.5))
        plotting.add_tube("lamp", S, check_lamp.folded_quads(S), transparency=self.opacity)
        if not check:
            return
        self.report, self.measures = check_lamp.check(check_lamp.Lamp([(S, True)]),
                                                      self.plan.sheets if self.plan else None)
        if self.plan_dirty and self.plan is not None:
            self.report = [l for l in self.report if "sheet" not in l] + ["(sheets: updated when you stop editing)"]

    def update_plan(self):
        with torch.no_grad():
            S = self.lamp.geometry()[1]
        try:
            self.plan = plan_sheets(S)
        except ValueError as e:
            self.plan, self.message = None, str(e)
        self.plan_dirty = False
        self.draw_sheets()
        self.redraw()

    def draw_sheets(self):
        for name in ("sheets", "pieces", "cuts"):
            for remove in (ps.remove_curve_network, ps.remove_surface_mesh):
                remove(name, False)
        if self.plan is None or not self.show_sheets:
            return
        V, F, colors, cuts = [], [], [], []
        for k in range(self.plan.sheets):
            o = plotting.sheet_origin(k)
            cuts.append(o + np.array([[0, 0], [SHEET[0], 0], [SHEET[0], SHEET[1]], [0, SHEET[1]], [0, 0]]))
        for p in self.plan.pieces:
            o = plotting.sheet_origin(p.sheet)
            outline = p.placed(p.outline()) + o
            cuts.append(np.vstack([outline, outline[:1]]))
            f = p.placed(p.flat) + o
            n = len(V)
            V += list(f.reshape(-1, 2))
            F += [[n + 2 * i, n + 2 * i + 1, n + 2 * i + 3, n + 2 * i + 2] for i in range(len(f) - 1)]
            colors += [COLORS[p.j % len(COLORS)]] * (len(f) - 1)
        lift = lambda A: np.concatenate([np.asarray(A), np.full((len(A), 1), 0.2)], 1)
        if F:
            plotting.add_quads("pieces", lift(V), F, colors, transparency=0.6)
        nodes = np.concatenate([lift(c) for c in cuts])
        sizes = np.cumsum([0] + [len(c) for c in cuts])
        edges = np.concatenate([np.stack([np.arange(a, b - 1), np.arange(a + 1, b)], 1) for a, b in zip(sizes[:-1], sizes[1:])])
        ps.register_curve_network("cuts", nodes, edges, radius=0.0005, color=(0.1, 0.1, 0.1))

    def restore(self, snapshot):
        self.lamp = Lamp.from_dict(snapshot)
        self.running = False
        self.edited()
        self.build_handles()
        self.redraw()

    # ---- saving

    def design(self):
        return dict(lamp=self.lamp.to_dict(), weights=self.weights, steps=self.steps,
                    sheets=self.plan.sheets if self.plan else None, check=self.report, src_hash=src_hash(),
                    torch=torch.__version__)

    def load(self, path):
        """Opens a saved design in place of the current one, as if the tool had been started with it: its lamp,
        weights and steps; undo starts afresh."""
        d = json.loads(Path(path).read_text())
        self.lamp = Lamp.from_dict(d["lamp"])
        self.weights = {**self.defaults, **d["weights"]}
        self.steps = list(d["steps"])
        self.running, self.selected, self.point, self.corner, self.scale = False, None, 0, 0, 0
        self.history = History(self.lamp.to_dict, self.restore)
        self.edited()
        self.build_handles()
        self.redraw()
        self.update_plan()
        return f"Loaded {Path(path).name}."

    def save(self, stem, export=False):
        if self.plan_dirty:
            self.update_plan()
        Path(stem + ".json").write_text(json.dumps(self.design(), indent=1))
        if not export:
            return f"Saved {stem}.json."
        with torch.no_grad():
            S = self.lamp.geometry()[1]
        export_obj(S, stem + ".obj", title=stem)
        if self.plan is not None:
            export_pdf(self.plan, stem + ".pdf")
        return f"Saved {stem}.json, .obj and .pdf."

    # ---- the panels

    def panels(self):
        changed = False
        self.history.ui()
        if self.message:
            psim.SameLine()
            psim.TextUnformatted(self.message)
        psim.SetNextItemOpen(True, psim.ImGuiCond_FirstUseEver)
        if psim.CollapsingHeader("Design"):
            changed |= self.design_panel()
        psim.SetNextItemOpen(True, psim.ImGuiCond_FirstUseEver)
        if psim.CollapsingHeader("Optimize"):
            changed |= self.optimize_panel()
        psim.SetNextItemOpen(True, psim.ImGuiCond_FirstUseEver)
        if psim.CollapsingHeader("Check"):
            self.check_panel()
        psim.SetNextItemOpen(True, psim.ImGuiCond_FirstUseEver)
        if psim.CollapsingHeader("Fabricate"):
            self.fabricate_panel()
        self.frames += 1
        if changed:
            self.message = ""
            self.redraw(check=not self.running or self.frames % 10 == 0)
        if self.history.frame(changed):                     # a change has just ended: record it, plan the sheets
            if self.ran:
                self.steps.append(dict(kind="optimize", weights=dict(self.weights), evaluations=self.evaluations,
                                       lamp=self.lamp.to_dict()))
            else:
                self.steps.append(dict(kind="edit", lamp=self.lamp.to_dict()))
            self.ran, self.evaluations = False, 0
            self.update_plan()

    def design_panel(self):
        lamp, changed, rebuild = self.lamp, False, False
        c, self.opacity = psim.SliderFloat("tube opacity", self.opacity, 0.2, 1.0, "%.2f")
        if c:
            ps.get_surface_mesh("lamp").set_transparency(self.opacity)
        if self.running:
            psim.TextDisabled("Optimizing: untick Optimize to edit.")
        else:
            self.pick()
            changed |= self.read_handles()
            psim.TextDisabled("Click a point to select it (clicks reach through the tube),\nthen drag its arrows.")
        psim.BeginDisabled(self.running)

        psim.SeparatorText("Directrix (red points)")
        K = len(lamp.Q)
        self.point = min(self.point, K - 1)
        c, self.point = psim.SliderInt("control point", self.point, 0, K - 1)
        if c:
            self.select(("point", self.point))
        if psim.Button("Insert after##point"):
            lamp.insert(min(self.point, K - 2))
            changed = rebuild = True
        psim.SameLine()
        if psim.Button("Remove##point"):
            lamp.remove(self.point)
            changed = rebuild = True
        psim.SameLine()
        pinned = self.point in lamp.pinned
        if self.point == 0:
            psim.TextDisabled("point 0 is the base centre")
        elif psim.Button("Unpin##point" if pinned else "Pin##point"):
            lamp.pin([k for k in lamp.pinned if k not in (0, self.point)] + ([] if pinned else [self.point]))
            changed = rebuild = True
        changed |= self.position_field("point")
        psim.BeginDisabled(lamp.end_pinned)
        c, end = psim.SliderFloat3("end tangent" + (" (pinned)" if lamp.end_pinned else ""), lamp.end.tolist(),
                                   -1.0, 1.0)
        psim.EndDisabled()
        psim.SetItemTooltip("Direction of the directrix at its last point (normalized).")
        psim.SameLine()
        if psim.Button("Unpin##end" if lamp.end_pinned else "Pin##end"):
            lamp.end_pinned = not lamp.end_pinned
            changed = True
        if c:
            with torch.no_grad():
                lamp.end.copy_(torch.tensor(end))
            changed = True

        psim.SeparatorText("Base profile (blue points, on the ground)")
        M = len(lamp.P)
        self.corner = min(self.corner, M - 1)
        c, self.corner = psim.SliderInt("corner", self.corner, 0, M - 1)
        if c:
            self.select(("corner", self.corner))
        if psim.Button("Insert after##corner"):
            lamp.insert_corner(self.corner)
            changed = rebuild = True
        psim.SameLine()
        if psim.Button("Remove##corner"):
            lamp.remove_corner(self.corner)
            changed = rebuild = True
        changed |= self.position_field("corner")
        psim.TextUnformatted("Replace by a regular polygon:")
        psim.PushItemWidth(80)
        _, self.sides = psim.SliderInt("sides", self.sides, 3, 8)
        psim.SameLine()
        _, self.radius = psim.SliderFloat("radius (mm)", self.radius, 10.0, 60.0, "%.0f")
        psim.PopItemWidth()
        psim.SameLine()
        if psim.Button("Apply##polygon"):
            lamp.P = polygon(self.radius, self.sides, 180.0)
            changed = rebuild = True
        psim.SetItemTooltip("Replaces the base profile by a regular polygon with this many sides and this\n"
                            "circumradius, a corner towards the ball. Nothing changes until you press Apply.")

        psim.SeparatorText("Scale factors (spline values c)")
        Kc = len(lamp.c)
        self.scale = min(self.scale, Kc - 1)
        _, self.scale = psim.SliderInt("value", self.scale, 0, Kc - 1)
        psim.SetItemTooltip(f"Which value: evenly spaced along the directrix, 0 at the base, {Kc - 1} at the end.")
        if psim.Button("Insert after##scale"):
            lamp.insert_c(min(self.scale, Kc - 2))
            changed = True
        psim.SameLine()
        if psim.Button("Remove##scale"):
            lamp.remove_c(self.scale)
            changed = True
        psim.SameLine()
        self.scale = min(self.scale, len(lamp.c) - 1)
        pinned = bool(lamp.c_fixed[self.scale])
        if psim.Button("Unpin##scale" if pinned else "Pin##scale"):
            lamp.pin_c([k for k in lamp.c_pinned if k != self.scale] + ([] if pinned else [self.scale]))
            changed = True
        psim.BeginDisabled(pinned)
        c, v = psim.SliderFloat(f"c{self.scale}" + (" (pinned)" if pinned else ""), float(lamp.c[self.scale].detach()),
                                0.95, 1.05, "%.4f")
        psim.EndDisabled()
        psim.SetItemTooltip("Above 1 the rings grow along the tube there, below 1 they shrink.")
        if c:
            with torch.no_grad():
                lamp.c[self.scale] = v
            changed = True
        if psim.Button("Reset all to 1"):
            with torch.no_grad():
                lamp.c.fill_(1.0)
            changed = True
        psim.SetItemTooltip("Every scale factor a = 1: a Monge tube, rings all the same size.")
        psim.EndDisabled()
        if changed:
            self.edited()
        if rebuild:
            self.build_handles()
        return changed

    def position_field(self, kind):
        """x, y, z (mm) of the selected handle if it is of this kind ("point" or "corner"): type a value or drag
        the number."""
        if self.selected is None or self.selected[0] != kind:
            psim.TextDisabled(f"position: click a {'red' if kind == 'point' else 'blue'} point")
            return False
        i = self.selected[1]
        Q, P = self.lamp.Q.detach().numpy(), self.lamp.P.detach().numpy()
        at = Q[i] if kind == "point" else np.array([Q[0, 0] + P[i, 0], Q[0, 1] + P[i, 1], 0.0])
        c, v = psim.DragFloat3(f"{kind} {i} (mm)", at.tolist(), 0.5, 0.0, 0.0, "%.1f")
        if not c:
            return False
        v = np.array(v)
        with torch.no_grad():
            if kind == "point" and (i == 0 or i not in self.lamp.pinned):
                if i == 0:
                    v[2] = 0.0                                           # the base stays on the ground
                self.lamp.Q[i] = torch.tensor(v)
            elif kind == "corner":
                self.lamp.P[i] = torch.tensor(v[:2] - Q[0, :2])
        self.place_handles()
        self.edited()
        return True

    def optimize_panel(self):
        c, self.running = psim.Checkbox("Optimize##run", self.running)
        if c:
            self.select(self.selected)                                   # no arrows while it runs
        changed = False
        if self.running:
            self.optimize_step()
            self.place_handles()
            changed = True
        psim.SameLine()
        if psim.Button("Default weights"):
            self.weights = dict(self.defaults)
            self.optimizer = None
        if self.curve:
            y = np.log10(np.maximum(self.curve, 1e-12)).astype(np.float32)
            psim.PlotLines("##energy", y, overlay_text=f"total energy {self.curve[-1]:.3g} (log scale)",
                           graph_size=(0.0, 60.0))
        psim.TextUnformatted("weight                     weight x energy")
        for k in ENERGIES:
            if k in self.missing:
                psim.TextDisabled(f"{k}: not implemented yet (energies.py)")
                continue
            c, w = psim.SliderFloat(k, self.weights[k], 0.0, 1e6, "%.3g", psim.ImGuiSliderFlags_Logarithmic)
            if c:
                self.weights[k], self.optimizer = w, None
            psim.SameLine()
            v = self.values.get(k, 0.0)
            psim.TextColored(GREEN if v < 1e-6 else YELLOW, f"{v:.1e}")
        return changed

    def check_panel(self):
        if not self.report:
            psim.TextColored(GREEN, "OK: check_lamp.py accepts this lamp")
        for line in self.report:
            psim.TextColored(RED if line.startswith("FAIL") else YELLOW if line.startswith("WARN") else (0.8, 0.8, 0.8, 1.0), line)
        m = self.measures
        psim.TextUnformatted(f"mass {m.get('mass', 0):.1f} g (paper {m.get('paper_mass', 0):.1f} g), "
                             f"tilt before tipping {m.get('tip_tilt', float('nan')):.1f} deg, "
                             f"ball held to {m.get('held_tilt') or float('nan'):.1f} deg, "
                             f"table {m.get('table_clearance', float('nan')):.0f} mm away")

    def fabricate_panel(self):
        if self.plan is None:
            psim.TextColored(RED, "no sheet plan" + (f": {self.message}" if self.message else ""))
        else:
            n = self.plan.sheets
            psim.TextColored(GREEN if n <= SHEET_BUDGET else RED,
                             f"{n}/{SHEET_BUDGET} sheets, {len(self.plan.pieces)} pieces, {self.plan.cuts} splices"
                             + (" (updated when you stop editing)" if self.plan_dirty else ""))
        c, self.show_sheets = psim.Checkbox("show the sheets", self.show_sheets)
        if c:
            self.draw_sheets()
        stamp = time.strftime("design_%Y-%m-%d_%H-%M-%S")
        if psim.Button("Save (json)"):
            self.message = self.save(stamp)
        psim.SameLine()
        if psim.Button("Export (json, obj, pdf)"):
            self.message = self.save(stamp, export=True)
        psim.SameLine()
        psim.SetNextItemWidth(220)
        if psim.BeginCombo("##load", "Load (json)..."):         # the designs in this folder, newest first
            for f in sorted(Path.cwd().glob("design*.json"), key=lambda f: f.stat().st_mtime, reverse=True):
                if psim.Selectable(f.name):
                    try:
                        self.message = self.load(f)
                    except (OSError, ValueError, KeyError) as e:
                        self.message = f"Could not load {f.name}: {e}"
            psim.EndCombo()


def run(design=None):
    """Opens the tool; returns the design (a dict, as saved) when the window is closed."""
    try:
        Lamp().geometry()
    except NotImplementedError:
        print("The tool builds the lamp with your code from HW 3.1 and 3.2 (curves.py, cone_nets.py), which is not "
              "there yet: copy it into the TODO blocks, then check it with python check_code.py.")
        return None
    tool = Tool(design)
    plotting.clear()
    plotting.add_scene()
    tool.build_handles()
    tool.redraw()
    tool.update_plan()
    plotting.show(tool.panels)
    tool.save("design_autosave")
    return tool.design()


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else None)
