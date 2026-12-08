"""Avatarul 3D (versiunea 2): un personaj construit și randat în Blender, din
pozițiile exportate de export_avatar3d.py. Rulează ÎN Blender, fără fereastră:

    blender.exe --background --factory-startup --python src\\sign_output\\render_avatar3d.py -- \\
        data\\avatar3d\\poses data\\avatar3d\\frames [SEMN ...] [--max N] [--jpg] [--missing]

Față de prima versiune (cilindri și sfere separate), corpul, brațele și mâinile
sunt acum suprafețe NETEDE și CONTINUE, făcute cu modificatorul Skin din Blender:
se dă un „schelet” (puncte + legături între ele) și o grosime în fiecare punct,
iar Blender construiește în jurul lui o piele, netezită apoi cu Subdivision.
La fiecare cadru se mută doar punctele scheletului (cele 21 de puncte ale mâinii,
cotul, încheietura), iar pielea se reface singură.

Rezultat: data/avatar3d/frames/<SEMN>/0000.jpg ... și .../letters/<LITERA>.jpg
Prima versiune a scriptului este păstrată în render_avatar3d_v1.py.
"""
import glob
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
# căi absolute: Blender interpretează altfel căile relative
POSES, OUT = os.path.abspath(argv[0]), os.path.abspath(argv[1])
MAX = int(argv[argv.index("--max") + 1]) if "--max" in argv else None
JPG = "--jpg" in argv
MISSING = "--missing" in argv
EXT = ".jpg" if JPG else ".png"
ONLY = [a for a in argv[2:] if not a.startswith("--") and not a.isdigit()]

FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]
PALM = [0, 1, 5, 9, 13, 17]
HAND_EDGES = [(0, 1), (0, 5), (0, 9), (0, 13), (0, 17), (5, 9), (9, 13), (13, 17), (1, 5)] + \
    [(c[i], c[i + 1]) for c in FINGERS for i in range(len(c) - 1)]
HAND_SCALE = 1.30           # mâinile puțin mai mari decât în realitate, ca să se vadă clar


# ------------------------------------------------------------------ materiale
def material(name, rgb, rough=0.55, sss=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1.0)
    b.inputs["Roughness"].default_value = rough
    for key in ("Subsurface Weight", "Subsurface"):
        if key in b.inputs and sss:
            b.inputs[key].default_value = sss
            break
    return m


def finish(obj, mat, subsurf=2):
    obj.data.materials.append(mat)
    if subsurf:
        s = obj.modifiers.new("neted", "SUBSURF")
        s.levels = s.render_levels = subsurf
    for p in obj.data.polygons:
        p.use_smooth = True
    return obj


def sphere(r, loc, mat, scale=(1, 1, 1)):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=loc, segments=32, ring_count=16)
    o = bpy.context.object
    o.scale = scale
    return finish(o, mat, 0)


def skin_object(name, verts, edges, radii, mat, subsurf=2):
    """Suprafață netedă în jurul unui schelet (puncte + legături)."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(v) for v in verts], edges, [])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    sk = obj.modifiers.new("piele", "SKIN")
    sk.use_smooth_shade = True
    sk.branch_smoothing = 0.6
    data = obj.data.skin_vertices[0].data
    for i, r in enumerate(radii):
        data[i].radius = (r, r) if np.isscalar(r) else tuple(r)
    data[0].use_root = True
    obj.data.materials.append(mat)
    s = obj.modifiers.new("neted", "SUBSURF")
    s.levels = s.render_levels = subsurf
    return obj


def move(obj, verts):
    for v, p in zip(obj.data.vertices, verts):
        v.co = tuple(p)
    obj.data.update()


def curve(points, mat, bevel):
    cu = bpy.data.curves.new("linie", "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = bevel
    sp = cu.splines.new("BEZIER")
    sp.bezier_points.add(len(points) - 1)
    for bp, p in zip(sp.bezier_points, points):
        bp.co = p
        bp.handle_left_type = bp.handle_right_type = "AUTO"
    o = bpy.data.objects.new("linie", cu)
    bpy.context.scene.collection.objects.link(o)
    o.data.materials.append(mat)
    return o


# ------------------------------------------------------------------ scena
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
scene.render.resolution_x, scene.render.resolution_y = 640, 480
scene.render.image_settings.file_format = "JPEG" if JPG else "PNG"
if JPG:
    scene.render.image_settings.quality = 92
try:
    scene.eevee.taa_render_samples = 24
except AttributeError:
    pass
try:
    scene.view_settings.view_transform = "Standard"
except TypeError:
    pass

world = bpy.data.worlds.new("fundal")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (0.022, 0.03, 0.042, 1)
bg.inputs["Strength"].default_value = 1.0

SKIN = material("piele", (0.62, 0.36, 0.25), 0.5, sss=0.15)
SHIRT = material("bluza", (0.05, 0.11, 0.24), 0.8)
HAIR = material("par", (0.05, 0.025, 0.012), 0.55)
WHITE = material("alb_ochi", (0.95, 0.95, 0.95), 0.3)
IRIS = material("iris", (0.10, 0.06, 0.04), 0.2)
LIPS = material("buze", (0.42, 0.12, 0.10), 0.5)
BROW = material("sprancene", (0.04, 0.02, 0.01), 0.8)

d0 = np.load(os.path.join(POSES, "letters.npz"))
SH = d0["shoulders"]
HEAD = d0["head"]
PALM_M = float(d0["palm"])
cx, sz = 0.0, SH[0][2]

# Mâna „în repaus” (când semnul nu folosește mâna respectivă): forma literei B
# (palmă dreaptă, degete lipite), rotită să continue antebrațul în jos, cu
# degetul mare înainte. Fără ea, brațul care atârnă se termina ca un ciot.
_B = d0["hands"][list(d0["names"]).index("B")][1]
TEMPLATE = (_B - _B[0])


def _frame(a, b):
    a = a / np.linalg.norm(a)
    b = b - a * np.dot(a, b)
    b = b / np.linalg.norm(b)
    return np.stack([a, b, np.cross(a, b)], axis=1)


def relaxed_hand(k, el, wr):
    t = TEMPLATE * [1 if k == 1 else -1, 1, 1]           # mâna stângă = oglindită
    src = _frame(t[9], t[5] - t[17])                     # direcția palmei, latul palmei
    down = (wr - el) / np.linalg.norm(wr - el)
    width = np.array([0.0, -1.0, 0.0])                   # arătătorul spre cameră
    dst = _frame(down, width)
    if k == 0:
        dst[:, 2] *= -1                                  # păstrăm orientarea oglindită
    rot = dst @ np.linalg.inv(src)
    return wr + (t @ rot.T) * 0.95

# ---- corpul: un trunchi neted (bazin, talie, piept, umeri, gât)
body_v = [(cx, 0.02, sz - 0.62), (cx, 0.02, sz - 0.36), (cx, 0.015, sz - 0.12),
          (cx, 0.01, sz + 0.09), SH[0] + [0.02, 0.01, -0.02], SH[1] + [-0.02, 0.01, -0.02]]
body_e = [(0, 1), (1, 2), (2, 3), (2, 4), (2, 5)]
body_r = [(0.165, 0.105), (0.15, 0.095), (0.17, 0.105), (0.07, 0.065), (0.07, 0.065), (0.07, 0.065)]
skin_object("corp", body_v, body_e, body_r, SHIRT)
neck = skin_object("gat", [(cx, 0.01, sz - 0.02), (cx, 0.01, HEAD[2] - 0.08)], [(0, 1)],
                   [0.056, 0.05], SKIN, 1)

# ---- capul: față cu ochi, sprâncene, nas, gură, urechi, păr
head = sphere(0.1, HEAD, SKIN, (0.95, 0.97, 1.15))
fy = HEAD[1] - 0.093                                    # partea din față a capului
for sx in (-1, 1):
    sphere(0.017, HEAD + [sx * 0.036, -0.082, 0.012], WHITE, (1.0, 0.6, 1.0))
    sphere(0.0095, HEAD + [sx * 0.036, -0.092, 0.012], IRIS)
    curve([HEAD + [sx * 0.018, -0.088, 0.04], HEAD + [sx * 0.036, -0.092, 0.047],
           HEAD + [sx * 0.054, -0.086, 0.042]], BROW, 0.004)
    sphere(0.022, HEAD + [sx * 0.093, 0.0, 0.0], SKIN, (0.45, 0.8, 1.1))   # urechi
sphere(0.014, HEAD + [0, -0.1, -0.012], SKIN, (0.8, 0.9, 1.1))           # nas
curve([HEAD + [-0.026, -0.088, -0.05], HEAD + [0, -0.096, -0.06],
       HEAD + [0.026, -0.088, -0.05]], LIPS, 0.0045)                       # zâmbet
hair = sphere(0.104, HEAD + [0, 0.012, 0.03], HAIR, (0.95, 0.98, 0.9))
bpy.ops.mesh.primitive_uv_sphere_add(radius=1, location=(0, 0, 0))       # tăiem fața din păr
cutter = bpy.context.object
cutter.scale = (0.12, 0.08, 0.075)
cutter.location = HEAD + [0, -0.075, -0.015]
cutter.hide_render = True
boolean = hair.modifiers.new("fata", "BOOLEAN")
boolean.operation, boolean.object = "DIFFERENCE", cutter

# ---- brațele (mâneca + antebrațul gol) și mâinile: schelete cu piele
r_f = PALM_M * HAND_SCALE * 0.105                      # grosimea unui deget
finger_r = []
for i in range(21):
    if i == 0:
        finger_r.append(r_f * 2.1)
    elif i in (1, 5, 9, 13, 17):
        finger_r.append(r_f * (1.5 if i == 1 else 1.35))
    else:
        k = (i - 1) % 4                                # 1..3 = falangele spre vârf
        finger_r.append(r_f * (1.25 if i <= 4 else 1.0) * (1.0 - 0.1 * k))
arms, hands = [], []
for k in range(2):
    sleeve = skin_object(f"maneca{k}", [SH[k], SH[k], SH[k]], [(0, 1), (1, 2)],
                         [0.062, 0.05, 0.044], SHIRT)
    fore = skin_object(f"antebrat{k}", [SH[k], SH[k]], [(0, 1)], [0.036, r_f * 2.1], SKIN)
    hand = skin_object(f"mana{k}", np.zeros((21, 3)), HAND_EDGES, finger_r, SKIN)
    bpy.ops.mesh.primitive_plane_add()                 # palma plină (umple golurile)
    palm = bpy.context.object
    palm.data.clear_geometry()
    palm.data.from_pydata([(0, 0, 0)] * 6, [], [list(range(6))])
    sol = palm.modifiers.new("grosime", "SOLIDIFY")
    sol.thickness, sol.offset = r_f * 2.0, 0.0
    finish(palm, SKIN, 2)
    arms.append((sleeve, fore))
    hands.append((hand, palm))

# ---- lumini (lumină principală caldă, lumină de umplere, contur) și camera
for loc, power, size, color in (((-1.4, -2.4, 2.4), 260, 2.5, (1.0, 0.95, 0.88)),
                                ((1.8, -1.8, 1.4), 90, 3.0, (0.85, 0.9, 1.0)),
                                ((0.6, 1.6, 2.4), 160, 1.5, (0.8, 0.88, 1.0))):
    bpy.ops.object.light_add(type="AREA", location=loc)
    light = bpy.context.object
    light.data.energy, light.data.size, light.data.color = power, size, color
    light.rotation_mode = "QUATERNION"
    light.rotation_quaternion = Vector((0, 0, -1)).rotation_difference(Vector((0, 0, 1.35)) - Vector(loc))
bpy.ops.object.camera_add(location=(0.02, -2.7, 1.36))
cam = bpy.context.object
cam.rotation_euler = (np.radians(90), 0, 0)
cam.data.lens = 70
scene.camera = cam


def set_pose(hands_xyz, elbows, wrists):
    for k in range(2):
        sleeve, fore = arms[k]
        sh, el, wr = SH[k], np.array(elbows[k]), np.array(wrists[k])
        cuff = el + (wr - el) * 0.35                   # mâneca se termină după cot
        move(sleeve, [sh, el, cuff])
        hand, palm = hands[k]
        if np.isnan(hands_xyz[k]).any():
            p = relaxed_hand(k, el, wr)                  # mâna atârnă relaxată
        else:
            p = hands_xyz[k]
            p = p[0] + (p - p[0]) * HAND_SCALE
        move(fore, [cuff - (wr - el) * 0.05, p[0]])
        move(hand, p)
        move(palm, [p[i] for i in PALM])


def render(path):
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


t0 = time.time()
n = 0
for f in sorted(glob.glob(os.path.join(POSES, "*.npz"))):
    name = os.path.splitext(os.path.basename(f))[0]
    if ONLY and name not in ONLY:
        continue
    if MISSING and glob.glob(os.path.join(OUT, name, "*.*")):
        continue
    d = np.load(f)
    if name == "letters":
        for i, ch in enumerate(d["names"]):
            set_pose(d["hands"][i], d["elbows"][i], d["wrists"][i])
            render(os.path.join(OUT, "letters", f"{ch}{EXT}"))
            n += 1
        continue
    count = len(d["hands"]) if MAX is None else min(MAX, len(d["hands"]))
    step = max(1, len(d["hands"]) // count)
    for i in range(0, len(d["hands"]), step)[:count]:
        set_pose(d["hands"][i], d["elbows"][i], d["wrists"][i])
        render(os.path.join(OUT, name, f"{i:04d}{EXT}"))
        n += 1
    print(f"RANDAT {name}: {count} cadre ({time.time() - t0:.0f} s)", flush=True)
print(f"GATA: {n} imagini in {time.time() - t0:.0f} s", flush=True)
