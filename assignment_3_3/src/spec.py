"""The scene and the rules, read from ../spec.json (the single source of truth; the environment variable HW3_SPEC
can name another file, to try other scenes). Units: mm, g.

    BULB, BULB_RADIUS, BULB_MASS      centre of the ball (3,), its radius and mass
    STAND_CENTER, STAND_RADIUS        the stand area: a disc on the ground, where the lamp may touch it
    TABLE_MIN, TABLE_MAX              the table, a box (3,), (3,)
    RHO, FLAP                         paper: g / mm^2, flap width (mm)
    SHEET, SHEET_BUDGET               sheet size (mm) and how many sheets you may use
"""
import json
import os
from pathlib import Path

import torch

f64 = torch.float64
SPEC = json.loads(Path(os.environ.get("HW3_SPEC") or Path(__file__).resolve().parent.parent / "spec.json").read_text())

BULB = torch.tensor(SPEC["bulb"]["center"], dtype=f64)
BULB_RADIUS, BULB_MASS = SPEC["bulb"]["radius"], SPEC["bulb"]["mass"]
STAND_CENTER = torch.tensor(SPEC["stand_area"]["center"], dtype=f64)
STAND_RADIUS = SPEC["stand_area"]["radius"]
TABLE_MIN = torch.tensor(SPEC["table"]["min"], dtype=f64)
TABLE_MAX = torch.tensor(SPEC["table"]["max"], dtype=f64)
RHO = SPEC["paper"]["gsm"] * 1e-6
FLAP = SPEC["paper"]["flap_width"]
SHEET = tuple(SPEC["paper"]["sheet"])
SHEET_BUDGET = SPEC["paper"]["sheet_budget"]
CHECKS = SPEC["checks"]                               # the tolerances of check_lamp.py
