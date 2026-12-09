"""Renders your lamp in the living room of the assignment (optional; see README.md). Blender, headless:

    blender -b -P scene/render_scene.py -- --lamp design_<date>_<time>.obj            # preview: EEVEE, 640 px, seconds
    blender -b -P scene/render_scene.py -- --lamp design_<date>_<time>.obj --final    # Cycles, 1600 px, 64 samples

Writes scene/out/scene_hero.png (--out <prefix> writes <prefix>_hero.png). Without --lamp: glowing dots where a lamp
could go; --no-lamp: the bare stage (stand area and bulb). --zoom-out 1.3 moves the camera back if a large lamp
leaves the frame (the script prints a hint). Every mesh is in world coordinates, mm, z up: the OBJ that
lamp_tool.py exports drops in as is. The other options tune the picture: blender -b -P scene/render_scene.py -- --help
"""
import argparse
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
MESHES = os.path.join(HERE, "meshes")

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--frame", default=os.path.join(MESHES, "chair_frame.obj"))
ap.add_argument("--fabric", default=os.path.join(MESHES, "chair_fabric.obj"))
ap.add_argument("--out", default=os.path.join(OUT, "scene"))
ap.add_argument("--style", choices=["solid", "cane"], default="cane")
ap.add_argument("--cell", type=float, default=0.14, help="weave cell size (model units)")
ap.add_argument("--engine", choices=["eevee", "cycles"], default=None)
ap.add_argument("--res", type=int, default=None)
ap.add_argument("--samples", type=int, default=None)
ap.add_argument("--zoom-out", type=float, default=1.0,
                help="move the camera back along its view, by this factor (e.g. 1.3), if your lamp leaves the frame; "
                     "the room fills the picture up to about 1.6")
ap.add_argument("--final", action="store_true", help="Cycles, 1600 px, 64 samples (minutes); default: the EEVEE preview, 640 px, 16 samples (seconds)")
ap.add_argument("--save-blend", action="store_true", help="also save the scene as <out>.blend (after rendering)")
ap.add_argument("--blend-only", action="store_true",
                help="build the scene and save <out>.blend without rendering (to open and navigate in Blender)")
ap.add_argument("--no-tape", action="store_true", help="without the edge tape")
ap.add_argument("--cane", default="cane_open1.3", help="cane texture set in tex/ (default cane_open1.3; the denser one: cane)")
ap.add_argument("--no-room", action="store_true", help="no floor/rug/walls (white background, shadow catcher)")
ap.add_argument("--rug", default="oatmeal_boucle", help="rug design from rugs.py (tex/rugs/<name>_color.jpg, _normal.png)")
ap.add_argument("--bulb-power", type=float, default=1.0, help="bulb point-light power (x default)")
ap.add_argument("--wall", default="none", choices=["none", "prints"],
                help="back-wall art (scene.py/wallart.py): none or prints (the chair's unrolled strips, one flat framed print)")
ap.add_argument("--lamp", default=None,
                help="lamp OBJ to render instead of the dots cue, in world coordinates like every mesh: mm, "
                     "z up; bulb centre (50, 0, 270), diameter 40 mm; stand area centre (200, 0, 0), diameter 120 mm: "
                     "the base must stay inside it. Loaded as is; aluminium; normals from the OBJ if any, else sharp "
                     "edges above 30 deg")
ap.add_argument("--no-lamp", action="store_true",
                help="no lamp and no dots: the bare stage (stand area + bulb; dots_editor.py's backdrop)")
ap.add_argument("--no-plants", action="store_true", help="without the plants and the wall shelf (meshes/plants)")
ap.add_argument("--sun-spec", type=float, default=0.35, help="strength of the sun's specular highlights (x physical)")
ap.add_argument("--pot-pores", type=float, default=0.12,
                help="snake plant's floor pot: micro-roughness bump strength (0 = smooth as before, 0.12 default, 0.25 stronger)")
ap.add_argument("--view-transform", choices=["standard", "agx"], default="standard", help="colour management")
LAMP_MATERIALS = {  # Principled inputs (linear base); same presets as lamp/materials_preview.py (out/materials.html)
    "alu": dict(base=(0.88, 0.89, 0.90), metallic=1.0, roughness=0.30),          # the chair's aluminium, exactly
    "satin_alu": dict(base=(0.86, 0.87, 0.88), metallic=1.0, roughness=0.50),
    "brass": dict(base=(0.91, 0.73, 0.42), metallic=1.0, roughness=0.32),
    "black": dict(base=(0.018, 0.018, 0.02), roughness=0.45, coat=0.25, coat_rough=0.2),
    "white_card": dict(base=(0.82, 0.81, 0.77), roughness=0.75),                   # default (2026-12-07)
    "kraft": dict(base=(0.40, 0.25, 0.13), roughness=0.85),
    "lacquer": dict(base=(0.55, 0.13, 0.03), roughness=0.30, coat=0.6, coat_rough=0.06),
    # dark paper (2026-12-07): matte, opaque, no coat, what printed / dyed card can look like (ink on uncoated paper
    # stays a charcoal, never a deep black). sRGB in comments.
    "paper_black": dict(base=(0.030, 0.030, 0.032), roughness=0.85),     # rich black print, ~#303031
    "paper_charcoal": dict(base=(0.055, 0.054, 0.052), roughness=0.85),  # neutral charcoal, ~#424140
    "paper_graphite": dict(base=(0.075, 0.082, 0.092), roughness=0.80),  # cool blue-grey, ~#4d5054
    "paper_anthracite": dict(base=(0.070, 0.062, 0.055), roughness=0.80),  # warm brown-grey, ~#4a4642
    "pure_white": dict(base=(1.0, 1.0, 1.0), roughness=0.75),             # #ffffff, ideal white (brighter than any paper)
    "paper_white": dict(base=(0.88, 0.88, 0.87), roughness=0.80),          # ~#f1f1f0, bright neutral copy paper
    "paper_light_grey": dict(base=(0.50, 0.50, 0.49), roughness=0.80),     # ~#bcbcba, light grey card
}
WALL_COLORS = {  # wall plaster base (linear): a tinted wall so the white paper lamp reads against it
    "white": (0.92, 0.92, 0.9),           # ~#f6f6f3, plaster white (the original)
    "greige": (0.4, 0.36, 0.3),           # ~#aaa295, warm grey-beige
    "sage": (0.28, 0.34, 0.26),           # ~#909e8b, muted green
    "dusty_blue": (0.22, 0.3, 0.38),      # ~#8195a6, grey-blue
    "clay": (0.48, 0.27, 0.17),           # ~#b88e73, soft terracotta
    "slate": (0.12, 0.135, 0.15),         # ~#61676c, dark blue-grey
    # dusty_blue mixed towards the white plaster in sRGB (20/40/60/80%), 2026-12-07
    "blue_mist": (0.316, 0.393, 0.464),   # ~#98a8b5, slightly fainter than dusty_blue
    "blue_haze": (0.433, 0.501, 0.557),   # ~#b0bcc5, halfway-ish to white
    "blue_pale": (0.572, 0.624, 0.661),   # ~#c7cfd4, pale pastel blue
    "blue_whisper": (0.734, 0.764, 0.775),# ~#dee2e4, barely blue
}
ap.add_argument("--wall-color", choices=list(WALL_COLORS), default="dusty_blue", help="wall colour preset (skirting stays white)")
JUG_COLORS = {  # jug glaze base (linear), coat 0.45 / 0.12 as before; "slate" = the original (same blue as dusty_blue)
    "slate": (0.205, 0.292, 0.418),     # ~#7d93ad, the original
    "terracotta": (0.50, 0.17, 0.07),   # ~#bc724a, warm orange-brown, opposite the blue wall
    "oxblood": (0.26, 0.045, 0.04),     # ~#8b3b38, deep red glaze
    "navy": (0.035, 0.060, 0.140),      # ~#354568, dark blue: same family as the wall, much darker
    "terracotta_matte": (0.60, 0.27, 0.14),  # ~#cb8f68, lighter, milder terracotta; unglazed: matte + faint pores
}
ap.add_argument("--jug-color", choices=list(JUG_COLORS), default="terracotta_matte", help="jug glaze colour preset")
FRAME_FINISHES = {  # chair frame aluminium: lower roughness = crisper, brighter reflections
    "alu": dict(base=(0.88, 0.89, 0.90), roughness=0.30),          # the original
    "alu_satin_bright": dict(base=(0.91, 0.92, 0.93), roughness=0.22),
    "alu_polished": dict(base=(0.92, 0.93, 0.94), roughness=0.15),
    "alu_mirror": dict(base=(0.93, 0.94, 0.95), roughness=0.08),
}
ap.add_argument("--frame-finish", choices=list(FRAME_FINISHES), default="alu", help="chair frame aluminium finish preset")
ap.add_argument("--lamp-material", choices=sorted(LAMP_MATERIALS), default="white_card",
                help="lamp body material preset")
ap.add_argument("--exposure", type=float, default=None, help="film exposure in stops (default -0.5 Standard, 0 AgX)")
ap.add_argument("--wb-temp", type=float, default=None, help="white balance: white point (K); e.g. 7000 = slightly warmer")
ap.add_argument("--wb-tint", type=float, default=10.0, help="white balance tint (with --wb-temp; Blender's neutral is 10)")
args = ap.parse_args(argv)
SCENE = MESHES
import json  # noqa: E402
SINFO = json.load(open(os.path.join(SCENE, "scene.json")))
TEXDIR = os.path.join(HERE, "tex")
RUGDIR = os.path.join(TEXDIR, "rugs")
os.makedirs(OUT, exist_ok=True)
TAPE = os.path.join(SCENE, "chair_tape.obj")
TAPE_PERIOD = 0.06  # textures.py: one tape tile along the tape (model units)
if args.final:                                   # --engine, --res and --samples override either mode
    args.engine, args.res, args.samples = args.engine or "cycles", args.res or 1600, args.samples or 64
else:
    args.engine, args.res, args.samples = args.engine or "eevee", args.res or 640, args.samples or 16

t_start = time.time()
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def import_obj(path, name):
    bpy.ops.wm.obj_import(filepath=path, forward_axis="Y", up_axis="Z")
    ob = bpy.context.selected_objects[0]
    ob.name = name
    return ob


def import_all(path):
    """All objects of an OBJ (one per `o` line), keeping their names."""
    bpy.ops.wm.obj_import(filepath=path, forward_axis="Y", up_axis="Z")
    return list(bpy.context.selected_objects)


frame = import_obj(args.frame, "frame")
fabric = import_obj(args.fabric, "fabric")
tape = import_obj(TAPE, "tape") if (not args.no_tape and os.path.exists(TAPE)) else None
props = import_all(os.path.join(SCENE, "table.obj")) + import_all(os.path.join(SCENE, "vases.obj"))
stage = import_all(os.path.join(SCENE, "stage.obj"))  # stand area (fill + ring) and bulb; no lamp
props += stage


def import_lamp(path):
    """The lamp OBJ, in world coordinates (no transform). Objects renamed lamp_body_* (material: white card)."""
    if not os.path.exists(path):
        sys.exit(f"lamp OBJ not found: {path}")
    obs = import_all(path)
    for k, ob in enumerate(obs):
        ob.name = f"lamp_body_{k}"
        if not ob.data.has_custom_normals and hasattr(ob.data, "set_sharp_from_angle"):
            ob.data.set_sharp_from_angle(angle=math.radians(30))  # smooth within strips, sharp at the ridges
    print(f"lamp: {path} ({len(obs)} object(s), {sum(len(o.data.polygons) for o in obs)} faces)")
    return obs


# default: the dots cue and no lamp; --lamp <obj>: that lamp and no dots (never both); --no-lamp: neither
lamp_path = None if (args.no_lamp or args.lamp in (None, "none")) else args.lamp
show_dots = not args.no_lamp and lamp_path is None
LAMP_OBJECTS = import_lamp(lamp_path) if lamp_path else []
props += LAMP_OBJECTS

# shading: the OBJs carry smooth vertex normals (strips split at the ridges), imported as custom normals
for ob in [o for o in (frame, fabric, tape) if o is not None] + props:
    for p in ob.data.polygons:
        p.use_smooth = True


# ------------------------------------------------------------------ materials
def principled(name, color, metallic=0.0, roughness=0.5):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = roughness
    return m, b


# roughness 0.30 (was 0.20): a near-mirror under Standard burnt the sun's highlight in (front rocker, backrest)
m_frame, _ = principled(f"aluminium_{args.frame_finish}", FRAME_FINISHES[args.frame_finish]["base"], metallic=1.0,
                        roughness=FRAME_FINISHES[args.frame_finish]["roughness"])
frame.data.materials.clear(); frame.data.materials.append(m_frame)

# Cane webbing and edge tape: tileable maps from textures.py (colour + alpha, tangent-space normal, roughness),
# on the fabric's UVs (model units): one cane tile = 2 x 2 cells of size --cell.
def image_node(nodes, name, colorspace):
    n = nodes.new("ShaderNodeTexImage")
    n.image = bpy.data.images.load(os.path.join(TEXDIR, name))
    n.image.colorspace_settings.name = colorspace
    n.interpolation = "Cubic"
    return n


def uv_mapping(nodes, links, su, sv):
    uvn = nodes.new("ShaderNodeUVMap")
    mp = nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (su, sv, 1.0)
    links.new(uvn.outputs["UV"], mp.inputs["Vector"])
    return mp.outputs["Vector"]


def textured(name, prefix, su, sv, roughness=None, normal_strength=1.0, alpha=False, sheen=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    b = nodes["Principled BSDF"]
    vec = uv_mapping(nodes, links, su, sv)
    col = image_node(nodes, f"{prefix}_color.png", "sRGB")
    links.new(vec, col.inputs["Vector"])
    links.new(col.outputs["Color"], b.inputs["Base Color"])
    if alpha:
        links.new(col.outputs["Alpha"], b.inputs["Alpha"])
        if hasattr(m, "surface_render_method"):  # EEVEE Next: dithered transparency
            m.surface_render_method = "DITHERED"
    nrm = image_node(nodes, f"{prefix}_normal.png", "Non-Color")
    links.new(vec, nrm.inputs["Vector"])
    nm = nodes.new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = normal_strength
    links.new(nrm.outputs["Color"], nm.inputs["Color"])
    links.new(nm.outputs["Normal"], b.inputs["Normal"])
    rpath = os.path.join(TEXDIR, f"{prefix}_rough.png")
    if os.path.exists(rpath):
        rg = image_node(nodes, f"{prefix}_rough.png", "Non-Color")
        links.new(vec, rg.inputs["Vector"])
        links.new(rg.outputs["Color"], b.inputs["Roughness"])
    elif roughness is not None:
        b.inputs["Roughness"].default_value = roughness
    b.inputs["Sheen Weight"].default_value = sheen
    return m


m_fab = textured("cane", args.cane, 1.0 / (2 * args.cell), 1.0 / (2 * args.cell), alpha=(args.style == "cane"), sheen=0.1)
if tape is not None:
    m_tape = textured("tape", "tape", 1.0 / TAPE_PERIOD, 1.0, roughness=0.8, normal_strength=1.5, sheen=0.4)
    tape.data.materials.clear(); tape.data.materials.append(m_tape)
fabric.data.materials.clear(); fabric.data.materials.append(m_fab)


def wood(name, ob, light, seed=0):
    """Solid wood, one board per C-tube strip (each strip is its own object, scene.py): grain along the strip, its
    own figure per strip (seed), so the grain breaks at the gluing curves. Light = ash, dark = cherry.
    Strip frame: object coordinates moved to the strip's centroid and rotated onto its principal axes (x = along
    the strip), pith off the strip (y, z offset). Growth rings = distance r from the pith axis, made irregular:
    r is warped by a low-frequency noise (curved, wandering veins), the ring spacing varies along the board, each
    ring gets its own latewood strength (white noise of the ring index), latewood rises gradually and ends
    sharply. On top: broad tone variation across the board, fine fibre streaks along x, sparse dark pores."""
    import numpy as np
    from mathutils import Matrix
    P = np.array([v.co[:] for v in ob.data.vertices])
    c = P.mean(0)
    E = np.linalg.svd(P - c)[2]
    if np.linalg.det(E) < 0:
        E[2] *= -1
    rs = np.random.default_rng(seed)
    m = bpy.data.materials.new(name); m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    b = nodes["Principled BSDF"]
    b.inputs["Coat Weight"].default_value = 0.12; b.inputs["Coat Roughness"].default_value = 0.3  # oiled

    def math(op, x, y=None, z=None, clamp=False):
        n = nodes.new("ShaderNodeMath"); n.operation = op; n.use_clamp = clamp
        for i, v in enumerate((x, y, z)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                links.new(v, n.inputs[i])
        return n.outputs[0]

    def noise(vec, scale_xyz, scale=1.0, detail=4.0, rough=0.55, offset=(0, 0, 0)):
        mp = nodes.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = scale_xyz
        mp.inputs["Location"].default_value = offset
        links.new(vec, mp.inputs["Vector"])
        nz = nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = scale
        nz.inputs["Detail"].default_value = detail; nz.inputs["Roughness"].default_value = rough
        links.new(mp.outputs["Vector"], nz.inputs["Vector"])
        return nz.outputs["Fac"]

    def map_range(x, a, b_, c_=0.0, d=1.0, smooth=False):
        n = nodes.new("ShaderNodeMapRange"); n.clamp = True
        if smooth:
            n.interpolation_type = "SMOOTHSTEP"
        n.inputs["From Min"].default_value, n.inputs["From Max"].default_value = a, b_
        n.inputs["To Min"].default_value, n.inputs["To Max"].default_value = c_, d
        links.new(x, n.inputs["Value"])
        return n.outputs["Result"]

    tc = nodes.new("ShaderNodeTexCoord")
    m1 = nodes.new("ShaderNodeMapping"); m1.inputs["Location"].default_value = tuple(-c)
    m2 = nodes.new("ShaderNodeMapping")
    m2.inputs["Rotation"].default_value = Matrix(E.tolist()).to_euler()
    m2.inputs["Location"].default_value = (rs.uniform(0, 500), rs.uniform(45, 110), rs.uniform(10, 50))
    links.new(tc.outputs["Object"], m1.inputs["Vector"]); links.new(m1.outputs["Vector"], m2.inputs["Vector"])
    v = m2.outputs["Vector"]
    off = tuple(rs.uniform(0, 100, 3))
    sep = nodes.new("ShaderNodeSeparateXYZ"); links.new(v, sep.inputs["Vector"])
    r = math("SQRT", math("ADD", math("MULTIPLY", sep.outputs["Y"], sep.outputs["Y"]),
                                 math("MULTIPLY", sep.outputs["Z"], sep.outputs["Z"])))
    warp = math("MULTIPLY", math("SUBTRACT", noise(v, (0.004, 0.03, 0.03), 1.0, 4.0, 0.55, off), 0.5),
                rs.uniform(9.0, 14.0))                                   # mm: wandering, curved veins
    period = math("MULTIPLY_ADD", noise(v, (0.003, 0.012, 0.012), 1.0, 2.0, 0.5, off), 2.4,
                  rs.uniform(0.9, 1.4))                                 # ring spacing ~1.5-3.8 mm
    phase = math("DIVIDE", math("ADD", r, warp), period)
    frac, ring = math("FRACT", phase), math("FLOOR", phase)
    wn = nodes.new("ShaderNodeTexWhiteNoise"); wn.noise_dimensions = "1D"
    links.new(math("ADD", ring, float(seed) * 13.7), wn.inputs["W"])
    late = math("MULTIPLY", map_range(frac, rs.uniform(0.45, 0.6), 0.97, smooth=True),
                math("MULTIPLY_ADD", wn.outputs["Value"], 0.75, 0.25))  # per-ring latewood strength
    late_c, early_c = ((0.50, 0.34, 0.20), (0.78, 0.62, 0.43)) if light else ((0.19, 0.085, 0.045), (0.37, 0.19, 0.11))
    mx = nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"
    links.new(late, mx.inputs["Factor"])
    mx.inputs[6].default_value = (*early_c, 1); mx.inputs[7].default_value = (*late_c, 1)
    col = mx.outputs[2]
    # broad tone (heartwood/sapwood-like drifts, mineral streaks) and fibres
    tone = map_range(noise(v, (0.002, 0.015, 0.015), 1.0, 3.0, 0.6, off), 0.3, 0.7, 0.80, 1.18)
    sc = nodes.new("ShaderNodeVectorMath"); sc.operation = "SCALE"
    links.new(col, sc.inputs[0]); links.new(tone, sc.inputs["Scale"])
    fib = noise(v, (0.012, 1.6, 1.6), 1.6, 10.0, 0.6, off)
    ov = nodes.new("ShaderNodeMix"); ov.data_type = "RGBA"; ov.blend_type = "OVERLAY"
    ov.inputs["Factor"].default_value = 0.22
    links.new(sc.outputs[0], ov.inputs[6]); links.new(fib, ov.inputs[7])
    pores = map_range(noise(v, (0.18, 4.5, 4.5), 1.0, 2.0, 0.5, off), 0.64, 0.72)
    pm = nodes.new("ShaderNodeMix"); pm.data_type = "RGBA"; pm.blend_type = "MULTIPLY"
    links.new(math("MULTIPLY", pores, 0.35), pm.inputs["Factor"])
    links.new(ov.outputs[2], pm.inputs[6]); pm.inputs[7].default_value = (0.45, 0.35, 0.28, 1)
    links.new(pm.outputs[2], b.inputs["Base Color"])
    links.new(math("MULTIPLY_ADD", late, -0.10, 0.50), b.inputs["Roughness"])  # latewood a little denser/shinier
    h = math("ADD", math("MULTIPLY", late, 0.5), math("SUBTRACT", math("MULTIPLY", fib, 0.4), pores))
    bp = nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = 0.25
    links.new(h, bp.inputs["Height"]); links.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m


def satin_glass(name="glass"):
    """Clear glass with a light satin finish: fully transmissive, slightly rough, faint cool tint."""
    m, b = principled(name, (0.97, 0.99, 0.99), roughness=0.08)
    b.inputs["Transmission Weight"].default_value = 1.0
    b.inputs["IOR"].default_value = 1.45
    if hasattr(m, "surface_render_method"):  # EEVEE: transmission needs raytraced refraction
        m.surface_render_method = "DITHERED"
    out = m.node_tree.nodes["Material Output"]
    if "Thickness" in out.inputs:  # EEVEE Next: slab thickness for refraction (mm)
        out.inputs["Thickness"].default_value = 6.0
    return m


def glass_edge(name="glass_edge"):
    """The 6 mm side faces of the top: a pale, slightly green frosted band, as real glass edges look. Rendered
    as clear glass they show internal reflections that EEVEE cannot trace and Cycles cuts off: dark band, black
    corners."""
    m, b = principled(name, (0.86, 0.93, 0.91), roughness=0.35)
    b.inputs["Transmission Weight"].default_value = 0.55
    b.inputs["IOR"].default_value = 1.45
    if hasattr(m, "surface_render_method"):
        m.surface_render_method = "DITHERED"
    return m


def ceramic(name, color, roughness, coat=0.2, coat_rough=0.22):
    """Satin glaze. A glossy coat (0.35, mirror-sharp) burnt the sun into the gourd and drew a white line along the
    pillow's ruled faces (a developable strip reflects a point-like source as a line along its rulings)."""
    m, b = principled(name, color, roughness=roughness)
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Coat Roughness"].default_value = coat_rough
    return m


def porous(m, pore_scale=6.0, pore_depth=0.12, mottle=0.03, pit_dark=0.06):
    """Make material m read as unglazed, porous fired clay, keeping its base colour (texture or flat): matte, fine
    micro-roughness: a fine grain plus tiny pits (bump), the pits barely darker/rougher, faint colour mottling.
    Object coordinates are mm, so pore_scale 6 = pits ~0.17 mm apart; pore_depth = bump strength (0.12 default;
    the first version, 1.6 / 0.35, read as a shading artefact)."""
    nodes, links = m.node_tree.nodes, m.node_tree.links
    b = nodes["Principled BSDF"]
    if "Coat Weight" in b.inputs:
        b.inputs["Coat Weight"].default_value = 0.0
    if "Specular IOR Level" in b.inputs:
        b.inputs["Specular IOR Level"].default_value = 0.35
    base_in = b.inputs["Base Color"]
    if base_in.is_linked:
        src = base_in.links[0].from_socket
    else:
        rgb = nodes.new("ShaderNodeRGB"); rgb.outputs[0].default_value = base_in.default_value; src = rgb.outputs[0]
    tc = nodes.new("ShaderNodeTexCoord")
    # pits: Voronoi F1 distance is small at the cell centres; the ramp keeps only the centres -> small round pits
    vo = nodes.new("ShaderNodeTexVoronoi"); vo.inputs["Scale"].default_value = pore_scale
    links.new(tc.outputs["Object"], vo.inputs["Vector"])
    pr = nodes.new("ShaderNodeValToRGB")
    pr.color_ramp.elements[0].position = 0.0; pr.color_ramp.elements[0].color = (0, 0, 0, 1)
    pr.color_ramp.elements[1].position = 0.22; pr.color_ramp.elements[1].color = (1, 1, 1, 1)
    links.new(vo.outputs["Distance"], pr.inputs["Fac"])
    # height = pits + a fine grain (fired-clay tooth)
    gr = nodes.new("ShaderNodeTexNoise"); gr.inputs["Scale"].default_value = 3.0 * pore_scale; gr.inputs["Detail"].default_value = 6.0
    links.new(tc.outputs["Object"], gr.inputs["Vector"])
    h = nodes.new("ShaderNodeMath"); h.operation = "MULTIPLY_ADD"; h.inputs[1].default_value = 0.6  # grain weighs in
    links.new(gr.outputs["Fac"], h.inputs[0]); links.new(pr.outputs["Color"], h.inputs[2])
    bp = nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = pore_depth
    bp.inputs["Distance"].default_value = 0.05
    links.new(h.outputs["Value"], bp.inputs["Height"]); links.new(bp.outputs["Normal"], b.inputs["Normal"])
    # colour: soft mottling (patches ~10 mm), then the pits a touch darker
    mo = nodes.new("ShaderNodeTexNoise"); mo.inputs["Scale"].default_value = 0.1; mo.inputs["Detail"].default_value = 2.0
    links.new(tc.outputs["Object"], mo.inputs["Vector"])
    mr = nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.35; mr.inputs["From Max"].default_value = 0.65
    mr.inputs["To Min"].default_value = 1 - mottle; mr.inputs["To Max"].default_value = 1 + mottle
    links.new(mo.outputs["Fac"], mr.inputs["Value"])
    c1 = nodes.new("ShaderNodeMix"); c1.data_type = "RGBA"; c1.blend_type = "MULTIPLY"; c1.inputs["Factor"].default_value = 1.0
    links.new(src, c1.inputs[6]); links.new(mr.outputs["Result"], c1.inputs[7])
    c2 = nodes.new("ShaderNodeMix"); c2.data_type = "RGBA"; c2.blend_type = "MULTIPLY"; c2.inputs["Factor"].default_value = pit_dark
    links.new(c1.outputs[2], c2.inputs[6]); links.new(pr.outputs["Color"], c2.inputs[7])
    links.new(c2.outputs[2], base_in)
    rr = nodes.new("ShaderNodeMapRange")  # pits a touch rougher (0.9), surface 0.8
    rr.inputs["To Min"].default_value = 0.9; rr.inputs["To Max"].default_value = 0.8
    links.new(pr.outputs["Color"], rr.inputs["Value"]); links.new(rr.outputs["Result"], b.inputs["Roughness"])
    return m


BULB_RGB = (1.0, 0.95, 0.84)  # white, very slightly warm
if props:
    m_bulb = bpy.data.materials.new("bulb"); m_bulb.use_nodes = True
    bb = m_bulb.node_tree.nodes["Principled BSDF"]
    bb.inputs["Base Color"].default_value = (1, 1, 1, 1)
    bb.inputs["Emission Color"].default_value = (*BULB_RGB, 1); bb.inputs["Emission Strength"].default_value = 12.0
    m_fill, bf = principled("stand_area_fill", (0.97, 0.96, 0.93), roughness=0.6)
    bf.inputs["Alpha"].default_value = 0.55
    if hasattr(m_fill, "surface_render_method"):
        m_fill.surface_render_method = "DITHERED"
    m_ring, _ = principled("stand_area_ring", (0.20, 0.19, 0.18), roughness=0.5)
    # lamp: white card, what it is made of
    lm = LAMP_MATERIALS[args.lamp_material]
    m_lamp, bl = principled(f"lamp_{args.lamp_material}", lm["base"], metallic=lm.get("metallic", 0.0), roughness=lm["roughness"])
    if lm.get("coat") and "Coat Weight" in bl.inputs:
        bl.inputs["Coat Weight"].default_value = lm["coat"]; bl.inputs["Coat Roughness"].default_value = lm["coat_rough"]
    mats = {"table_top_edge": glass_edge(), "table_top": satin_glass(), "lamp_bulb": m_bulb, "lamp_stand_area_fill": m_fill, "lamp_stand_area_ring": m_ring, "lamp_body": m_lamp,
            # gourd: right under the bulb, so its sheen glowed (read as translucent): matte, no coat; the alternate
            # strips a clear step darker (was 0.84, 0.70, 0.35)
            "vase_gourd_b": ceramic("glaze_pastel_yellow_dark", (0.76, 0.60, 0.27), 0.6, coat=0.0),
            "vase_gourd": ceramic("glaze_pastel_yellow", (0.90, 0.78, 0.42), 0.6, coat=0.0),
            # sage + terracotta: a notch glossier than the satin 0.4 / coat 0.2 (they read flat, pasted on): soft
            # sheen + a clearer coat; safe now that the sun's specular is scaled down (--sun-spec)
            "vase_pillow": ceramic("glaze_sage", (0.43, 0.55, 0.43), 0.30, coat=0.45, coat_rough=0.12),
            "vase_jug": (porous(ceramic(f"clay_{args.jug_color}", JUG_COLORS[args.jug_color], 0.80, coat=0.0), pore_depth=0.08)
                         if args.jug_color.endswith("_matte") else  # unglazed: opaque, matte, faint grain (2026-12-07)
                         ceramic(f"glaze_{args.jug_color}", JUG_COLORS[args.jug_color], 0.30, coat=0.45, coat_rough=0.12))}
    for ob in props:
        if ob.name.startswith("table_leg"):
            light = "light" in ob.name
            seed = sum(map(ord, ob.name)) % 97
            mats[ob.name] = wood(f"{'ash' if light else 'cherry'}_{ob.name}", ob, light, seed)
        key = next((k for k in mats if ob.name.startswith(k)), None)
        if key:
            ob.data.materials.clear(); ob.data.materials.append(mats[key])
        else:
            print("no material for", ob.name)

# ------------------------------------------------------------------ stage
if "light_frame" in SINFO:  # fixed in scene.json: any --lamp leaves the lighting as is
    center, radius = Vector(SINFO["light_frame"]["center"]), SINFO["light_frame"]["radius"]
else:
    co = [v.co for ob in [frame] + props for v in ob.data.vertices]  # furniture + stage (room not built yet)
    lo = Vector((min(c.x for c in co), min(c.y for c in co), min(c.z for c in co)))
    hi = Vector((max(c.x for c in co), max(c.y for c in co), max(c.z for c in co)))
    center = (lo + hi) / 2
    radius = (hi - lo).length / 2
K = radius / 9.0  # scene size relative to the chair alone in model units (lights were tuned there)

def parquet_floor():
    """Oak herringbone parquet: one seamless tile (colour, normal, roughness) from parquet.py (via scene.py),
    repeated by object (= world, mm) coordinates from (0, 0); side = scene.json floor_tex.tile."""
    ft = SINFO["floor_tex"]
    T = ft["tile"]
    m = bpy.data.materials.new("parquet"); m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    b = nodes["Principled BSDF"]; b.inputs["Roughness"].default_value = 0.38
    b.inputs["Coat Weight"].default_value = 0.2; b.inputs["Coat Roughness"].default_value = 0.3  # satin varnish
    tc = nodes.new("ShaderNodeTexCoord")
    mp = nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1 / T, 1 / T, 1.0)
    links.new(tc.outputs["Object"], mp.inputs["Vector"])
    def img(path, cs):
        n = nodes.new("ShaderNodeTexImage")
        n.image = bpy.data.images.load(os.path.join(HERE, path)); n.image.colorspace_settings.name = cs
        n.interpolation = "Cubic"; n.extension = "REPEAT"
        links.new(mp.outputs["Vector"], n.inputs["Vector"])
        return n
    links.new(img(ft["color"], "sRGB").outputs["Color"], b.inputs["Base Color"])
    nm = nodes.new("ShaderNodeNormalMap"); nm.inputs["Strength"].default_value = 1.0
    links.new(img(ft["normal"], "Non-Color").outputs["Color"], nm.inputs["Color"])
    nm.inputs["Strength"].default_value = 1.0
    if "rough" in ft and os.path.exists(os.path.join(HERE, ft["rough"])):  # per-slat varnish sheen
        links.new(img(ft["rough"], "Non-Color").outputs["Color"], b.inputs["Roughness"])
    links.new(nm.outputs["Normal"], b.inputs["Normal"])
    return m


def plaster(name, color):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    b = nodes["Principled BSDF"]; b.inputs["Roughness"].default_value = 0.9
    b.inputs["Base Color"].default_value = (*color, 1)
    nz = nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 0.08; nz.inputs["Detail"].default_value = 10.0
    tc = nodes.new("ShaderNodeTexCoord"); links.new(tc.outputs["Object"], nz.inputs["Vector"])
    bp = nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = 0.04
    links.new(nz.outputs["Fac"], bp.inputs["Height"]); links.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m


def rug_material(name):
    """Rug from rugs.py: colour + normal maps covering the whole rug (UVs = rug rectangle), wool sheen."""
    m = bpy.data.materials.new(f"rug_{name}"); m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    b = nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = 0.95
    b.inputs["Sheen Weight"].default_value = 0.6; b.inputs["Sheen Roughness"].default_value = 0.6
    uvn = nodes.new("ShaderNodeUVMap")
    def img(suffix, cs):
        n = nodes.new("ShaderNodeTexImage")
        path = os.path.join(RUGDIR, f"{name}_{suffix}.jpg")  # rugs.py: colour JPG, normals PNG (older designs: PNG)
        if not os.path.exists(path):
            path = path[:-4] + ".png"
        n.image = bpy.data.images.load(path)
        n.image.colorspace_settings.name = cs
        n.interpolation = "Cubic"; n.extension = "EXTEND"
        links.new(uvn.outputs["UV"], n.inputs["Vector"])
        return n
    links.new(img("color", "sRGB").outputs["Color"], b.inputs["Base Color"])
    nm = nodes.new("ShaderNodeNormalMap"); nm.inputs["Strength"].default_value = 1.0
    links.new(img("normal", "Non-Color").outputs["Color"], nm.inputs["Color"])
    links.new(nm.outputs["Normal"], b.inputs["Normal"])
    return m


def build_room():
    """Room and rug from scene.py (meshes/room.obj, rug.obj): oak floor, plaster walls (back +y, left -x),
    skirting, textured rug. Returns the walls + skirting."""
    room = import_all(os.path.join(MESHES, "room.obj"))
    rug = import_obj(os.path.join(MESHES, "rug.obj"), "rug")
    m_wall, m_skirt = plaster(f"plaster_{args.wall_color}", WALL_COLORS[args.wall_color]), principled("skirting", (0.95, 0.95, 0.93), roughness=0.4)[0]
    m_floor = parquet_floor()
    for ob in room + [rug]:
        for pg in ob.data.polygons:
            pg.use_smooth = True
        mat = (m_floor if ob.name.startswith("floor") else m_wall if ob.name.startswith("wall")
               else m_skirt if ob.name.startswith("skirt") else rug_material(args.rug))
        ob.data.materials.clear(); ob.data.materials.append(mat)
    return [ob for ob in room if ob.name.startswith(("wall", "skirt"))]


walls = []
if args.no_room:
    # floor: shadow catcher in Cycles, hidden in EEVEE (no shadow catcher there)
    bpy.ops.mesh.primitive_plane_add(size=radius * 30, location=(center.x, center.y, SINFO.get("ground_z", 0.0)))
    floor = bpy.context.object
    floor.is_shadow_catcher = True
    if args.engine == "eevee":
        floor.hide_render = True
else:
    walls = build_room()
    XW, YW = SINFO["walls"]["x"], SINFO["walls"]["y"]

# world: sky/ground gradient (seen only in reflections and as ambient light; the film is transparent)
world = bpy.data.worlds.new("world"); scene.world = world
world.use_nodes = True
wn, wl = world.node_tree.nodes, world.node_tree.links
bg = wn["Background"]
tc = wn.new("ShaderNodeTexCoord")
sz = wn.new("ShaderNodeSeparateXYZ"); wl.new(tc.outputs["Generated"], sz.inputs["Vector"])
ramp = wn.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].position = 0.40; ramp.color_ramp.elements[0].color = (0.10, 0.10, 0.11, 1)  # ground
ramp.color_ramp.elements[1].position = 0.75; ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1)     # sky
mid = ramp.color_ramp.elements.new(0.52); mid.color = (0.55, 0.56, 0.58, 1)                            # horizon
# world Generated coordinates = ray direction; map its z from [-1, 1] to the ramp's [0, 1]
zr = wn.new("ShaderNodeMapRange")
zr.inputs["From Min"].default_value = -1.0; zr.inputs["From Max"].default_value = 1.0
zr.inputs["To Min"].default_value = 0.0; zr.inputs["To Max"].default_value = 1.0
wl.new(sz.outputs["Z"], zr.inputs["Value"])
wl.new(zr.outputs["Result"], ramp.inputs["Fac"])
wl.new(ramp.outputs["Color"], bg.inputs["Color"])
bg.inputs["Strength"].default_value = 0.6


def aim(ob, target):
    ob.rotation_euler = (target - ob.location).to_track_quat("-Z", "Y").to_euler()


bpy.ops.object.light_add(type="SUN", location=center + K * Vector((8, -10, 14)))
sun = bpy.context.object; sun.data.energy = 3.0; sun.data.angle = math.radians(22); aim(sun, center)
sun.data.color = (1.0, 0.95, 0.88)  # warm, but not yellow on the white walls under Standard
# the sun's mirror image burns out in the aluminium (backrest, rocker) and the satin glazes: its specular part is
# scaled by --sun-spec. Cycles has no per-light specular factor, so the sun is split: full strength for diffuse,
# shadows, transmission; a copy seen only by glossy rays at --sun-spec strength. EEVEE: the light's specular factor.
if args.engine == "eevee":
    sun.data.specular_factor = args.sun_spec
else:
    sun_g = bpy.data.objects.new("sun_glossy", sun.data.copy()); scene.collection.objects.link(sun_g)
    sun_g.matrix_world = sun.matrix_world.copy()
    sun_g.data.energy = sun.data.energy * args.sun_spec
    sun.visible_glossy = False
    sun_g.visible_diffuse = sun_g.visible_transmission = sun_g.visible_volume_scatter = False
fill_dir = Vector((-12, 10, 12)) if args.no_room else Vector((-3, -12, 11))  # in front of the walls with the room
bpy.ops.object.light_add(type="AREA", location=center + K * fill_dir)
soft = bpy.context.object; soft.data.energy = 1500 * K ** 2; soft.data.size = 10 * K; aim(soft, center)
# the fill is a big soft box: seen in mirror-like surfaces it makes a flat, hot patch (aluminium backrest);
# keep it for diffuse light only
if hasattr(soft, "visible_glossy"):
    soft.visible_glossy = False
# bulb: warm point light inside the emissive sphere (the sphere itself casts no shadow); irradiance on the top
# ~ P / (4 pi d^2) with d in scene units (mm), ~1.5 W/m^2 at the tabletop (half the sun)
bulb_ob = next((o for o in props if o.name.startswith("lamp_bulb")), None)
if bulb_ob is not None:
    bulb_ob.visible_shadow = False
    bc, bd = Vector(SINFO["bulb"]["center"]), SINFO["bulb"]["diameter"]
    bpy.ops.object.light_add(type="POINT", location=bc)
    bl = bpy.context.object; bl.data.color = BULB_RGB; bl.data.shadow_soft_size = 0.45 * bd
    bl.data.energy = 1.5 * 4 * math.pi * (bc.z - SINFO["top_z"]) ** 2 * args.bulb_power

# ------------------------------------------------------------------ render settings
engines = [i.identifier for i in scene.render.bl_rna.properties["engine"].enum_items]
if args.engine == "eevee":
    scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = args.samples
    if hasattr(scene.eevee, "use_raytracing"):
        scene.eevee.use_raytracing = True
    # volumes (none now; was the fog cue): EEVEE only renders them between volumetric_start/end, default 0.1-100 scene units = mm here
    if hasattr(scene.eevee, "volumetric_end"):
        scene.eevee.volumetric_start, scene.eevee.volumetric_end = 10.0, 6000.0
        scene.eevee.volumetric_tile_size = "4"
else:
    scene.render.engine = "CYCLES"
    scene.cycles.samples = args.samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 12
    scene.cycles.transmission_bounces = 12
    scene.cycles.transparent_max_bounces = 16
    scene.cycles.device = "CPU"
    try:  # GPU if there is one (Metal needs the native arm64 build on Apple Silicon)
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
            try:
                prefs.compute_device_type = kind
            except TypeError:
                continue
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type != "CPU"]
            if gpus:
                for d in prefs.devices:
                    d.use = True
                scene.cycles.device = "GPU"
                break
    except Exception as e:  # noqa: BLE001
        print("GPU setup failed:", e)
    print("Cycles device:", scene.cycles.device)
scene.render.use_persistent_data = True
scene.render.resolution_x = scene.render.resolution_y = args.res
scene.render.resolution_percentage = 100
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
# colour management: Standard by default (AgX desaturates and greys the whites: the scene looked tinted). Standard
# has no highlight roll-off, so the exposure is lowered (-1 with the white walls: at -0.35 they, ~1.2 in scene-linear,
# clipped: cream, burnt-out frame; -0.5 since the dusty-blue walls, 2026-12-08); cosiness comes from the warm sun and bulb, plus
# an optional white balance (--wb-temp: white point in K; above 6500 warms the picture, below cools it).
if args.view_transform == "agx":
    scene.view_settings.view_transform = "AgX" if "AgX" in [
        i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items] else "Filmic"
    looks = [i.identifier for i in scene.view_settings.bl_rna.properties["look"].enum_items]
    for lk in ("AgX - Medium High Contrast", "Medium High Contrast"):
        if lk in looks:
            scene.view_settings.look = lk
            break
else:
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
scene.view_settings.exposure = args.exposure if args.exposure is not None else (-0.5 if args.view_transform == "standard" else 0.0)
if args.wb_temp is not None:
    if hasattr(scene.view_settings, "white_balance_temperature"):  # Blender >= 4.3
        scene.view_settings.use_white_balance = True
        scene.view_settings.white_balance_temperature = args.wb_temp
        scene.view_settings.white_balance_tint = args.wb_tint
    else:
        print("this Blender has no white balance in colour management (needs 4.3+); --wb-temp ignored")
print(f"view transform {scene.view_settings.view_transform}, exposure {scene.view_settings.exposure:+.2f}")



def over_white(path):
    """Composite the saved RGBA PNG over white in display space (compositing before the view transform
    would map white to AgX grey ~0.8; also kept with Standard). Byte images: Image.pixels are the raw stored values / 255."""
    import numpy as np
    img = bpy.data.images.load(path, check_existing=False)
    px = np.empty(len(img.pixels), dtype=np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(-1, 4)
    a = px[:, 3:4]
    px[:, :3] = px[:, :3] * a + (1.0 - a)
    px[:, 3] = 1.0
    img.pixels.foreach_set(px.ravel())
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


# ------------------------------------------------------------------ dots cue (placeholder for the lamp)
# meshes/cue_dots.obj (cues.py via scene.py): glowing amber specks arching from the bulb to the stand area, four objects
# cue_dots_0..3 by brightness. Shown by default; --lamp <obj> replaces it with that lamp, --no-lamp drops it.
# Amber, moderate strengths: under Standard strong emission clips to white and vanishes on the white wall.
DOT_STRENGTH = (1.6, 2.4, 3.4, 4.8)
has_lamp = bool(LAMP_OBJECTS)
dots_path = os.path.join(MESHES, "cue_dots.obj")
DOT_OBJECTS = []
if show_dots and os.path.exists(dots_path):
    for ob in import_all(dots_path):
        band = int(ob.name.split(".")[0].rsplit("_", 1)[1])
        m, b = principled(f"cue_dot_{band}", (1.0, 0.55, 0.18), roughness=0.5)
        b.inputs["Emission Color"].default_value = (1.0, 0.55, 0.18, 1)
        b.inputs["Emission Strength"].default_value = DOT_STRENGTH[band]
        ob.data.materials.clear(); ob.data.materials.append(m)
        ob.visible_shadow = False
        for pg in ob.data.polygons:
            pg.use_smooth = True
        DOT_OBJECTS.append(ob)
if show_dots and not DOT_OBJECTS:
    print("WARNING: no meshes/cue_dots.obj for the dots cue (model it with dots_editor.py)")
print(f"lamp body: {'yes' if has_lamp else 'no'}; dots cue: {len(DOT_OBJECTS)} objects")


# ------------------------------------------------------------------ plants + wall shelf
# meshes/plants/placements.json: OBJs already in scene coordinates (mm), one colour atlas each (the unrolled C-tube
# pieces' colours); a satin, non-metallic finish (painted/printed sheet), both sides shaded alike.
PLANT_OBJECTS = []
POROUS_POTS = {"snake_trifasciata"}  # the floor pot on the right: unglazed, porous (--pot-pores)
if not args.no_plants:
    PDIR = os.path.join(MESHES, "plants")
    for pl in json.load(open(os.path.join(PDIR, "placements.json")))["plants"]:
        m, b = principled(f"plant_{pl['name']}", (1, 1, 1), roughness=0.55)
        if "Specular IOR Level" in b.inputs:
            b.inputs["Specular IOR Level"].default_value = 0.3
        tx = m.node_tree.nodes.new("ShaderNodeTexImage")
        tx.image = bpy.data.images.load(os.path.join(PDIR, pl["texture"])); tx.interpolation = "Cubic"
        uvn = m.node_tree.nodes.new("ShaderNodeUVMap")
        m.node_tree.links.new(uvn.outputs["UV"], tx.inputs["Vector"])
        m.node_tree.links.new(tx.outputs["Color"], b.inputs["Base Color"])
        m_pot = None
        if pl["name"] in POROUS_POTS and args.pot_pores > 0:  # unglazed clay pot: same atlas colour + pores
            m_pot = porous(m.copy(), pore_depth=args.pot_pores); m_pot.name = f"plant_{pl['name']}_pot_porous"
        for ob in import_all(os.path.join(PDIR, pl["obj"])):
            part = ob.name.split(".")[0]
            ob.name = f"plant_{pl['name']}_{ob.name}"
            ob.data.materials.clear(); ob.data.materials.append(m_pot if (m_pot and part.startswith("pot")) else m)
            for pg in ob.data.polygons:
                pg.use_smooth = True
            PLANT_OBJECTS.append(ob)
    print(f"plants: {len(PLANT_OBJECTS)} objects")

# ------------------------------------------------------------------ wall art
WALL_OBJECTS = {}
if args.wall != "none":
    m_oak = principled("frame_oak", (0.56, 0.41, 0.26), roughness=0.5)[0]
    m_print, bp = principled("print_paper", (1, 1, 1), roughness=0.85)
    tx = m_print.node_tree.nodes.new("ShaderNodeTexImage")
    tx.image = bpy.data.images.load(os.path.join(TEXDIR, "print_chair.png")); tx.interpolation = "Cubic"
    uvn = m_print.node_tree.nodes.new("ShaderNodeUVMap")
    m_print.node_tree.links.new(uvn.outputs["UV"], tx.inputs["Vector"])
    m_print.node_tree.links.new(tx.outputs["Color"], bp.inputs["Base Color"])
    for w in ("prints",):
        path = os.path.join(MESHES, f"wall_{w}.obj")
        if not os.path.exists(path):
            continue
        obs = import_all(path)
        for ob in obs:
            for pg in ob.data.polygons:
                pg.use_smooth = True
            mat = m_print if ob.name.startswith("print_paper") else m_oak
            ob.data.materials.clear(); ob.data.materials.append(mat)
            ob.hide_render = True
        WALL_OBJECTS[w] = obs


def set_wall(w):
    for k, obs in WALL_OBJECTS.items():
        for ob in obs:
            ob.hide_render = k != w


# ------------------------------------------------------------------ camera: the hero view only
# the framed scene camera from scene.py (scene.json "hero": landscape, the same picture as the numpy preview and the
# dots editor). Other views (side, front, back, top, inset, hero_angled, hero_wide) were dropped on 2026-12-06.
c = SINFO["cameras"]["hero"]
cam_data = bpy.data.cameras.new("cam"); cam_data.lens = c["lens"]; cam_data.sensor_fit = "HORIZONTAL"
cam_data.clip_start, cam_data.clip_end = 0.01 * radius, 100 * radius  # scene units are mm
cam = bpy.data.objects.new("cam", cam_data); scene.collection.objects.link(cam); scene.camera = cam
scene.render.resolution_x = args.res
scene.render.resolution_y = int(round(args.res / c["aspect"]))
cam.location = Vector(c["target"]) + args.zoom_out * (Vector(c["eye"]) - Vector(c["target"]))  # --zoom-out
aim(cam, Vector(c["target"]))
bpy.context.view_layer.update()


def frame_extent():
    """How far the lamp reaches from the centre of the picture: 1 = its edge (largest over the vertices), 0 if no lamp."""
    from bpy_extras.object_utils import world_to_camera_view
    e = 0.0
    for ob in LAMP_OBJECTS:
        if ob.type == "MESH":
            for v in ob.data.vertices:
                p = world_to_camera_view(scene, cam, ob.matrix_world @ v.co)
                e = max(e, abs(2 * p.x - 1), abs(2 * p.y - 1))
    return e


extent = frame_extent()
if extent > 0.98:
    print(f"NOTE your lamp leaves the frame: try --zoom-out {math.ceil(args.zoom_out * extent * 1.08 * 10) / 10:.1f}")
set_wall(args.wall)
scene.render.filepath = f"{args.out}_hero.png"  # always <out>_hero.png, whatever the flags (--out to rename)
print(f"setup {time.time() - t_start:.1f}s  engine {scene.render.engine}  res {args.res}  samples {args.samples}")
if not args.blend_only:
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    with open(f"{args.out}_hero.json", "w") as fj:  # what is in the picture (export_scene.py ships lamp-free ones only)
        json.dump(dict(lamp=lamp_path, dots=bool(DOT_OBJECTS), argv=argv), fj)
    over_white(scene.render.filepath)
    print(f"wrote {scene.render.filepath}  ({time.time() - t0:.1f}s)")
if args.save_blend or args.blend_only:
    # 1 scene unit = 1 mm: make Blender's UI say so (display only; rendering uses raw units, so images are unchanged)
    us = scene.unit_settings
    us.system, us.scale_length, us.length_unit = "METRIC", 0.001, "MILLIMETERS"
    # viewport clipping in raw units (defaults 0.01-1000 would cut the ~m-sized room)
    for scr in bpy.data.screens:
        for area in scr.areas:
            for sp in area.spaces:
                if sp.type == "VIEW_3D":
                    sp.clip_start, sp.clip_end = 1.0, 100000.0
                    # open on the hero view (free perspective view, so orbiting/zooming starts from the hero shot)
                    sp.lens = c["lens"]
                    r3d = sp.region_3d
                    r3d.view_perspective = "PERSP"
                    r3d.view_location = Vector(c["target"])
                    r3d.view_rotation = cam.rotation_euler.to_quaternion()
                    r3d.view_distance = (cam.location - Vector(c["target"])).length
    bpy.ops.wm.save_as_mainfile(filepath=f"{args.out}.blend")
    print("saved", f"{args.out}.blend")
