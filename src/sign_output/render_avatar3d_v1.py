"""Avatarul 3D: un manechin construit și randat în Blender, din pozițiile
exportate de export_avatar3d.py. Rulează ÎN Blender, fără fereastră:

    blender.exe --background --factory-startup --python src\\sign_output\\render_avatar3d.py -- \\
        data\\avatar3d\\poses data\\avatar3d\\frames [SEMN ...] [--max N]

Manechinul are cap, gât, corp, umeri, brațe (braț + antebraț) și mâini cu
fiecare deget (cilindri între articulații + sfere la încheieturi). La fiecare
cadru, segmentele sunt mutate și rotite între punctele 3D, apoi scena se
randează într-o imagine PNG (640 x 480).
Rezultat: data/avatar3d/frames/<SEMN>/0000.png ... și .../letters/<LITERA>.png
"""
import glob
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
# căi absolute: Blender interpretează altfel căile relative (le punea în C:\data)
POSES, OUT = os.path.abspath(argv[0]), os.path.abspath(argv[1])
MAX = int(argv[argv.index("--max") + 1]) if "--max" in argv else None
JPG = "--jpg" in argv            # JPEG: de ~4 ori mai mic decât PNG
MISSING = "--missing" in argv    # randează doar semnele care nu au încă imagini
EXT = ".jpg" if JPG else ".png"
ONLY = [a for a in argv[2:] if not a.startswith("--") and not a.isdigit()]

FINGER_CHAINS = [[0, 1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]
PALM = [0, 1, 5, 9, 13, 17]
SEGMENTS = [(c[i], c[i + 1]) for c in FINGER_CHAINS for i in range(len(c) - 1)] + [(5, 9), (9, 13), (13, 17)]


# ------------------------------------------------------------------ materiale
def material(name, rgb, rough=0.55):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    return m


def add(obj, mat):
    obj.data.materials.append(mat)
    bpy.ops.object.shade_smooth()
    return obj


def sphere(r, loc, mat, scale=(1, 1, 1)):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=loc, segments=32, ring_count=16)
    o = bpy.context.object
    o.scale = scale
    return add(o, mat)


def cylinder(r, mat):
    """Cilindru de lungime 1 pe axa Z, centrat; îl întindem între 2 puncte.
    Fără capace: capetele sunt acoperite de sfere (articulații), iar capacele
    întinse făceau dungi întunecate pe degete."""
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=1.0, vertices=20, end_fill_type="NOTHING")
    return add(bpy.context.object, mat)


def place(obj, a, b):
    a, b = Vector(a), Vector(b)
    d = b - a
    obj.location = (a + b) / 2
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(d.normalized() if d.length > 1e-6 else Vector((0, 0, 1)))
    obj.scale = (1, 1, max(d.length, 1e-4))


# ------------------------------------------------------------------ scena
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
scene.render.resolution_x, scene.render.resolution_y = 640, 480
scene.render.image_settings.file_format = "JPEG" if JPG else "PNG"
if JPG:
    scene.render.image_settings.quality = 90
try:
    scene.eevee.taa_render_samples = 16
except AttributeError:
    pass
HAND_SCALE = 1.35          # mâinile puțin mai mari decât în realitate, ca să se vadă clar

world = bpy.data.worlds.new("fundal")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.035, 0.045, 0.065, 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0

SKIN = material("piele", (0.80, 0.58, 0.45))
SHIRT = material("tricou", (0.06, 0.14, 0.30))
SLEEVE = material("maneca", (0.10, 0.22, 0.42))
HAIR = material("par", (0.07, 0.05, 0.045), 0.7)
DARK = material("ochi", (0.02, 0.02, 0.02), 0.3)

d0 = np.load(os.path.join(POSES, "letters.npz"))
SH = d0["shoulders"]                        # umerii (2, 3)
HEAD = d0["head"]                           # centrul capului
PALM_M = float(d0["palm"])

# corpul (fix)
sphere(0.105, HEAD, SKIN, (0.95, 0.95, 1.15))
sphere(0.11, HEAD + [0, 0.012, 0.035], HAIR, (0.98, 0.98, 0.78))
for sx in (-0.036, 0.036):
    sphere(0.011, HEAD + [sx, -0.098, -0.005], DARK)
neck = cylinder(0.045, SKIN)
place(neck, HEAD + [0, 0, -0.11], HEAD + [0, 0, -0.20])
bpy.ops.mesh.primitive_cylinder_add(radius=1.0, depth=1.0, vertices=48)
torso = add(bpy.context.object, SHIRT)
torso.scale = (abs(SH[1][0] - SH[0][0]) / 2 + 0.03, 0.11, 0.60)
torso.location = (0, 0.02, SH[0][2] - 0.27)
mod = torso.modifiers.new("rotunjire", "BEVEL")
mod.width, mod.segments = 0.05, 6
for s in SH:
    sphere(0.058, s, SLEEVE)

# brațele și mâinile (se mișcă)
arms = [[cylinder(0.042, SLEEVE), cylinder(0.036, SLEEVE), sphere(0.042, (0, 0, 0), SLEEVE),
         sphere(0.036, (0, 0, 0), SLEEVE)] for _ in range(2)]
r_finger = PALM_M * HAND_SCALE * 0.15
hands = []
for _ in range(2):
    segs = [cylinder(r_finger * (1.15 if a < 5 else 1.0), SKIN) for a, b in SEGMENTS]
    joints = [sphere(r_finger * (1.15 if i < 5 else 1.0), (0, 0, 0), SKIN) for i in range(21)]
    mesh = bpy.data.meshes.new("palma")
    palm = bpy.data.objects.new("palma", mesh)
    scene.collection.objects.link(palm)
    palm.data.materials.append(SKIN)
    sol = palm.modifiers.new("grosime", "SOLIDIFY")
    sol.thickness, sol.offset = r_finger * 2.0, 0.0
    sub = palm.modifiers.new("neted", "SUBSURF")
    sub.levels = sub.render_levels = 2
    hands.append((segs, joints, palm))

# lumini și camera
for loc, power, size in (((-1.2, -2.2, 2.6), 160, 2.0), ((1.6, -1.6, 1.6), 50, 2.0),
                         ((0.0, 1.8, 2.4), 90, 1.5)):
    bpy.ops.object.light_add(type="AREA", location=loc)
    light = bpy.context.object
    light.data.energy, light.data.size = power, size
    light.rotation_mode = "QUATERNION"
    light.rotation_quaternion = (Vector((0, 0, -1))).rotation_difference(Vector((0, 0, 1.35)) - Vector(loc))
bpy.ops.object.camera_add(location=(0.03, -2.6, 1.40))
cam = bpy.context.object
cam.rotation_euler = (np.radians(90), 0, 0)
cam.data.lens = 72
scene.camera = cam


def set_pose(hands_xyz, elbows, wrists):
    for k in range(2):
        up, fore, ejoint, wjoint = arms[k]
        place(up, SH[k], elbows[k])
        place(fore, elbows[k], wrists[k])
        ejoint.location, wjoint.location = elbows[k], wrists[k]
        segs, joints, palm = hands[k]
        visible = not np.isnan(hands_xyz[k]).any()
        for o in segs + joints + [palm]:
            o.hide_render = not visible
        wjoint.hide_render = visible           # manșeta, doar când mâna nu se vede
        if not visible:
            continue
        p = hands_xyz[k]
        p = p[0] + (p - p[0]) * HAND_SCALE          # mărim mâna în jurul încheieturii
        for o, (a, b) in zip(segs, SEGMENTS):
            place(o, p[a], p[b])
        for o, q in zip(joints, p):
            o.location = q
        verts = [tuple(p[i]) for i in PALM]
        palm.data.clear_geometry()
        palm.data.from_pydata(verts, [], [list(range(len(PALM)))])
        palm.data.update()


def render(path):
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


t0 = time.time()
n = 0
files = sorted(glob.glob(os.path.join(POSES, "*.npz")))
for f in files:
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
