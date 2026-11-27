"""Provided helpers of the notebook (do not edit): they call your functions."""
import math

import torch

import plotting as plot
import scene
from arch import tube_strips, folds
from cone_nets import cone_net
from curves import turning_angles
from optimization import end_match, hole_energy, optimize
from strips import monge_surface

P0 = scene.foot_profile()                # the triangular profile at foot A


def tube(X, a=None):
    """Tube along the directrix X from P0: the Monge surface, or the cone-net with scale factors a."""
    T = scene.plane_normals(X)
    return monge_surface(X, T, P0) if a is None else cone_net(X, T, P0, a)


def fold_flags(S):
    """True for the quads of the tube S where a strip folds: (N-1, M)."""
    return torch.stack([folds(s) for s in tube_strips(S)], dim=1)


def report(X, S, target, hole=False):
    """Prints the end match, the folding quads, the largest turning angle and, with hole=True, the hole energy."""
    X, S = X.detach(), S.detach()
    line = (f"end match {end_match(S, target).item():.2e}, folding quads {int(fold_flags(S).sum())}, "
            f"largest turning angle {math.degrees(turning_angles(X)[1:-1].max()):.0f} deg")
    if hole:
        line += f", hole {hole_energy(S, scene.HOLE_CENTER, scene.WALL_NORMAL, scene.HOLE_RADIUS).item():.2e}"
    print(line)


def draw_arch(X, S, target, wall=False):
    plot.add_curve("directrix", X.detach(), radius=0.003)
    mesh = plot.add_tube("tube", S.detach(), fold_flags(S.detach()))
    if wall:
        mesh.set_transparency(0.8)                  # to see the hole through the tube
    plot.add_target("target foot", target)
    if wall:
        plot.add_wall(scene.HOLE_CENTER, scene.WALL_NORMAL, scene.HOLE_RADIUS)


def optimize_in_viewer(energy, variables, arch, target, wall=False, title="", weights=None, **kwargs):
    """Your optimize(energy, variables, **kwargs), in the viewer: press Optimize, then watch the arch
    at every evaluation of the energy (the objective), or go through them with the slider. weights:
    a dict {name: value} read by energy(), each with a slider. Returns the list from optimize. arch() returns the current directrix X and scale factors a (None for a Monge tube)."""
    def redraw():
        X, a = arch()
        S = tube(X, a)
        draw_arch(X, S, target, wall)
        info = f"end match {end_match(S, target).item():.2e}"
        if wall:
            info += f", hole {hole_energy(S, scene.HOLE_CENTER, scene.WALL_NORMAL, scene.HOLE_RADIUS).item():.2e}"
        return info + f", folding quads {int(fold_flags(S).sum())}"
    plot.clear()
    return plot.optimize_in_viewer(optimize, energy, variables, redraw, title, weights, **kwargs)
