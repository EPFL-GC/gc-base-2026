"""Tests your code: the functions you copied from HW 3.1 and 3.2, and your tasks in energies.py.

    python check_code.py

One line per function: OK, TODO (not written yet), or FAIL and what is wrong. Two kinds of tests:
  - reference values: your function on the random lamps of reference.json must give the values stored there
    (computed with our code), to about 1e-9;
  - properties, which say more when the values are off: unit tangents, planar quads, profiles in their planes,
    conical bands, closed forms (a straight directrix gives a prism, or a pyramid with constant scale factors), ...
Fix the first FAIL first: the later functions use the earlier ones.
"""
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "src")]
import check_lamp                                                   # noqa: E402
from cone_nets import cone_net                                      # noqa: E402
from curves import edge_tangents, turning_angles, vertex_tangents   # noqa: E402
from energies import balance_energy, holder_energy, mass_com, width_energy  # noqa: E402
from optimization import end_match, scale_energy, smoothness_energy  # noqa: E402

f64 = torch.float64
CASES = json.loads((HERE / "reference.json").read_text())
T_ = lambda x: torch.tensor(x, dtype=f64)


class Fail(Exception):
    pass


def close(name, got, want, case, rtol=1e-9):
    """got equals the reference value want, to rtol (relative to the size of the values)."""
    want = T_(want)
    if not torch.is_tensor(got):
        raise Fail(f"returns {type(got).__name__}, not a torch tensor")
    if got.dtype != f64:
        raise Fail(f"returns {got.dtype}, not float64")
    if got.shape != want.shape:
        raise Fail(f"shape {tuple(got.shape)} instead of {tuple(want.shape)} (lamp {case['seed']})")
    err = (got.detach() - want).abs()
    tol = rtol * max(1.0, float(want.abs().max()))
    if not (err <= tol).all():
        k = np.unravel_index(int(err.reshape(-1).argmax()), tuple(err.shape)) if err.dim() else ()
        raise Fail(f"{name} differs from the reference on lamp {case['seed']}"
                   + (f" at {tuple(int(i) for i in k)}" if k else "")
                   + f": {float(got.detach()[k] if k else got):.10g} instead of {float(want[k] if k else want):.10g}")


def differentiable(f, *args):
    """f(*args) is a finite scalar, with finite gradients with respect to its tensor arguments."""
    args = [a.clone().requires_grad_() if torch.is_tensor(a) else a for a in args]
    E = f(*args)
    if not torch.is_tensor(E) or E.dim() != 0:
        raise Fail("does not return a scalar tensor")
    if not torch.isfinite(E):
        raise Fail(f"returns {float(E.detach())}")
    if not E.requires_grad:
        raise Fail("torch cannot differentiate it: compute it with torch operations on the tensors you get "
                   "(no numpy, float(), .item() or .detach() on the way)")
    grads = torch.autograd.grad(E, [a for a in args if torch.is_tensor(a)], allow_unused=True)
    if any(g is not None and not torch.isfinite(g).all() for g in grads):
        raise Fail("its gradient is not finite")
    if all(g is None for g in grads):
        raise Fail("torch cannot differentiate it (no gradient reaches the surface)")
    return E


# ----------------------------------------------------------------------------- the tests

def test_edge_tangents():
    for c in CASES:
        t = edge_tangents(T_(c["X"]))
        close("edge_tangents", t, c["edge_tangents"], c)
        if not torch.allclose(t.norm(dim=1), torch.ones(len(t), dtype=f64)):
            raise Fail("the tangents are not unit vectors")


def test_vertex_tangents():
    for c in CASES:
        T = vertex_tangents(T_(c["X"]))
        if T.shape == (len(c["X"]), 3) and not torch.allclose(T.norm(dim=1), torch.ones(len(T), dtype=f64)):
            raise Fail("the tangents are not unit vectors")
        close("vertex_tangents", T, c["vertex_tangents"], c)


def test_turning_angles():
    for c in CASES:
        close("turning_angles", turning_angles(T_(c["X"])), c["turning_angles"], c)
    X = T_([[0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 1, 0]])
    a = turning_angles(X)
    if abs(float(a[1])) > 1e-12 or abs(float(a[2]) - math.pi / 2) > 1e-12:
        raise Fail(f"a straight vertex should turn by 0 and a right angle by pi/2, got {a.tolist()}")


def test_cone_net():
    # closed forms first: straight vertical directrix, horizontal planes
    X = T_([[200, 0, 10 * i] for i in range(12)])
    T = T_([[0, 0, 1]] * 12)
    P0 = X[0] + T_([[30, 0, 0], [-15, 26, 0], [-15, -26, 0]])
    S = cone_net(X, T, P0, torch.ones(11, dtype=f64))
    if not torch.is_tensor(S) or S.shape != (12, 3, 3):
        raise Fail(f"returns shape {tuple(S.shape) if torch.is_tensor(S) else type(S).__name__}, not (N, M, 3)")
    if not torch.allclose(S, P0 + (X - X[0])[:, None], atol=1e-9):
        raise Fail("with a = 1 along a straight directrix, the tube should be a prism (P0 moved along X)")
    a = 0.95
    S = cone_net(X, T, P0, torch.full((11,), a, dtype=f64))
    want = X[:, None] + a ** torch.arange(12, dtype=f64)[:, None, None] * (P0 - X[0])
    if not torch.allclose(S, want, atol=1e-9):
        raise Fail("with a constant a along a straight directrix, profile i should be a^i P0 (a pyramid)")
    for c in CASES:
        X, T, P0, a = T_(c["X"]), T_(c["T"]), T_(c["P0"]), T_(c["a"])
        S = cone_net(X, T, P0, a)
        if S.shape == (len(X), len(P0), 3):
            if not torch.allclose(S[0], P0):
                raise Fail("the first profile is not P0")
            off = ((S - X[:, None]) * T[:, None]).sum(-1).abs()
            if off.max() > 1e-8:
                i = int(off.max(1).values.argmax())
                raise Fail(f"profile {i} is not in its plane (through X[{i}], normal T[{i}]): off by {float(off.max()):.2e} mm")
            lines = []
            check_lamp.check_shape(check_lamp.Lamp([(S.detach().numpy(), True)]), 0.0, lines, {})
            lines = [l for l in lines if "planar" in l or "conical" in l]       # folds: a design matter, not a bug
            if lines:
                raise Fail(f"lamp {c['seed']}: " + lines[0])
        close("the cone-net", S, c["S"], c)


def test_end_match():
    for c in CASES:
        S, target = T_(c["S"]), T_(c["target"])
        close("end_match", end_match(S, target), c["end_match"], c)
        if abs(float(end_match(S, S[-1].clone()))) > 1e-12:
            raise Fail("is not 0 when the last profile is on the target")
        differentiable(lambda S: end_match(S, target), S)


def test_smoothness_energy():
    for c in CASES:
        close("smoothness_energy", smoothness_energy(T_(c["X"])), c["smoothness_energy"], c)
    if abs(float(smoothness_energy(T_([[0, 0, 3 * i] for i in range(10)])))) > 1e-12:
        raise Fail("is not 0 for a straight, evenly sampled polyline")


def test_scale_energy():
    for c in CASES:
        close("scale_energy", scale_energy(T_(c["a"])), c["scale_energy"], c)
    if abs(float(scale_energy(torch.ones(7, dtype=f64)))) > 1e-12:
        raise Fail("is not 0 when all the scale factors are 1")
    differentiable(scale_energy, T_(CASES[0]["a"]))


def test_mass_com():
    for c in CASES:
        S = T_(c["S"])
        m, com = mass_com(S)
        m2, com2 = check_lamp.mass_com(check_lamp.Lamp([(np.array(c["S"]), True)]))
        if abs(float(m) - m2) > 1e-9 * m2 or np.abs(com.detach().numpy() - com2).max() > 1e-9 * np.abs(com2).max():
            raise Fail(f"lamp {c['seed']}: {float(m):.6f} g at {np.round(com.detach().numpy(), 4).tolist()}, "
                       f"check_lamp.py says {m2:.6f} g at {np.round(com2, 4).tolist()}")
        close("the mass", m, c["mass"], c)
        close("the centre of mass", com, c["com"], c)
        differentiable(lambda S: mass_com(S)[1].sum(), S)


def test_balance_energy():
    for c in CASES:
        S = T_(c["S"])
        close("balance_energy", balance_energy(S), c["balance_energy"], c)
        differentiable(balance_energy, S)


def test_width_energy():
    for c in CASES:
        S = T_(c["S"])
        close("width_energy", width_energy(S), c["width_energy"], c)
        if c["width_energy"] > 0:
            differentiable(width_energy, S)
    S = T_([[[0, 0, z], [30, 0, z], [15, 26, z]] for z in (0, 10, 20)])         # strips 30 mm wide
    if abs(float(width_energy(S))) > 1e-12:
        raise Fail("is not 0 when every strip is between STRIP_MIN and STRIP_MAX wide")


def test_holder_energy():
    """Free design: only that it is a finite, non-negative scalar that torch can differentiate."""
    for c in CASES:
        E = differentiable(holder_energy, T_(c["X"]), T_(c["S"]))
        if float(E.detach()) < 0:
            raise Fail(f"is negative ({float(E.detach()):.3g}) on lamp {c['seed']}: an energy is >= 0, 0 when the ball is held")


REPORT_WORDS, REPORT_IMAGES = 800, 2                               # Tasks 4 and 7 (and the title)
EXPLORE_WORDS, EXPLORE_IMAGES = 400, 2                             # the optional Task 6, counted on its own


REPORT = HERE / "report"                                          # report.md and its images
PLACEHOLDERS = {"holder_sketch.jpg": "60fe96053aabe37a",           # sha256 prefixes of the images we give
                "lamp_photo.jpg": "c7901e0249e4db51"}


def test_report():
    """report/report.md: no TODO left, both images replaced, and its length: at most REPORT_WORDS words and REPORT_IMAGES
    images, plus EXPLORE_WORDS and EXPLORE_IMAGES in the optional Task 6 (Exploration). A word is a run of non-blank
    characters with a letter or digit in it; HTML comments, image links and the Contributions section do not count."""
    import hashlib
    import re
    text = re.sub(r"<!--.*?-->", "", (REPORT / "report.md").read_text(), flags=re.S)
    text = re.split(r"^#+\s*Contributions", text, flags=re.M | re.I)[0]
    if "TODO" in text:
        raise NotImplementedError
    for name, h in PLACEHOLDERS.items():                             # both images are required
        f = REPORT / name
        if f"({name})" not in text or not f.exists():
            raise Fail(f"report/{name} is missing: report.md must show it")
        if hashlib.sha256(f.read_bytes()).hexdigest().startswith(h):
            raise Fail(f"report/{name} is still the placeholder: replace it (same file name)")
    m = re.search(r"^#+\s*Task 6[^\n]*\n(.*?)(?=^#|\Z)", text, flags=re.M | re.S)  # optional Task 6: own budget
    main, explore = (text[:m.start()] + text[m.end():], m.group(1)) if m else (text, "")

    def count(t):
        images = len(re.findall(r"!\[[^\]]*\]\(|<img\b", t))
        t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", t)                    # image links are not words
        return len([w for w in t.split() if re.search(r"\w", w)]), images

    (words, images), (xwords, ximages) = count(main), count(explore)
    for what, n, most in (("words", words, REPORT_WORDS), ("images", images, REPORT_IMAGES),
                          ("words in Task 6", xwords, EXPLORE_WORDS), ("images in Task 6", ximages, EXPLORE_IMAGES)):
        if n > most:
            raise Fail(f"{n} {what}, at most {most} (Contributions not counted)")
    print(f"      report/report.md: {words}/{REPORT_WORDS} words, {images}/{REPORT_IMAGES} images; "
          f"Task 6: {xwords}/{EXPLORE_WORDS} words, {ximages}/{EXPLORE_IMAGES} images")


TESTS = [("edge_tangents", "HW 3.1", test_edge_tangents), ("vertex_tangents", "HW 3.1", test_vertex_tangents),
         ("turning_angles", "HW 3.1", test_turning_angles), ("cone_net", "HW 3.2", test_cone_net),
         ("end_match", "HW 3.2", test_end_match), ("smoothness_energy", "HW 3.2", test_smoothness_energy),
         ("scale_energy", "HW 3.2 notebook", test_scale_energy),
         ("mass_com", "Task 1", test_mass_com), ("balance_energy", "Task 2", test_balance_energy),
         ("width_energy", "Task 3", test_width_energy), ("holder_energy", "Task 4", test_holder_energy),
         ("report/report.md", "report", test_report)]


def main():
    failed = 0
    for name, where, test in TESTS:
        try:
            test()
            print(f"OK    {name}")
        except NotImplementedError:
            print(f"TODO  {name}: not written yet ({where})")
            failed += 1
        except Fail as e:
            print(f"FAIL  {name}: {e}")
            failed += 1
        except Exception as e:                                   # a crash in the student's code: show where
            tb = traceback.extract_tb(e.__traceback__)[-1]
            print(f"FAIL  {name}: {type(e).__name__}: {e} ({Path(tb.filename).name}, line {tb.lineno})")
            failed += 1
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
