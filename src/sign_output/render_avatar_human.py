"""Avatarul 3D realist: personajul MPFB din data/avatar3d/human.blend, mișcat
după pozițiile semnelor (data/avatar3d/poses) și randat cadru cu cadru.
Rulează ÎN Blender (fără fereastră; fără --factory-startup, ca să existe MPFB):

    blender.exe --background --python src\\sign_output\\render_avatar_human.py -- \\
        data\\avatar3d\\human.blend data\\avatar3d\\poses data\\avatar3d\\frames [SEMN ...] [--max N] [--missing]

Cum se mișcă scheletul (constrângeri Blender, recalculate la fiecare cadru):
- brațul: IK (cinematică inversă) pe lanțul umăr–cot–încheietură, cu ținta la
  încheietura din date și cotul orientat spre poziția cotului din date;
- palma: osul încheieturii se orientează spre baza degetului mijlociu (punctul 9),
  iar rotația în jurul lui o dă direcția arătător–deget mic (punctele 5 și 17);
- degetele: fiecare falangă „privește” spre punctul următor de pe deget.
Ținta unei falange e pusă departe (2 m) pe direcția din date, ca orientarea să nu
depindă de mărimea mâinii personajului (diferită de a persoanei înregistrate).
Când semnul nu folosește o mână, constrângerile ei de mână se opresc și mâna
atârnă relaxată, cu brațul în jos.
"""
import glob
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
BLEND, POSES, OUT = (os.path.abspath(a) for a in argv[:3])
MAX = int(argv[argv.index("--max") + 1]) if "--max" in argv else None
MISSING = "--missing" in argv
ONLY = [a for a in argv[3:] if not a.startswith("--") and not a.isdigit()]

bpy.ops.wm.open_mainfile(filepath=BLEND)
scene = bpy.context.scene
rig = next(o for o in scene.objects if o.type == "ARMATURE")

# ------------------------------------------------------------------ randare
scene.render.engine = "BLENDER_EEVEE"
scene.render.resolution_x, scene.render.resolution_y = 640, 480
scene.render.image_settings.file_format = "JPEG"
scene.render.image_settings.quality = 92
try:
    scene.eevee.taa_render_samples = 24
    scene.view_settings.view_transform = "Standard"
except (AttributeError, TypeError):
    pass
world = bpy.data.worlds.new("fundal")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.022, 0.03, 0.042, 1)
for loc, power, size, color in (((-1.4, -2.4, 2.4), 300, 2.5, (1.0, 0.94, 0.88)),
                                ((1.8, -1.8, 1.4), 180, 3.0, (0.88, 0.92, 1.0)),
                                ((0.6, 1.6, 2.4), 180, 1.5, (0.85, 0.9, 1.0))):
    bpy.ops.object.light_add(type="AREA", location=loc)
    light = bpy.context.object
    light.data.energy, light.data.size, light.data.color = power, size, color
    light.rotation_mode = "QUATERNION"
    light.rotation_quaternion = Vector((0, 0, -1)).rotation_difference(Vector((0, 0, 1.35)) - Vector(loc))
bpy.ops.object.camera_add(location=(0.0, -2.7, 1.38))
cam = bpy.context.object
cam.rotation_euler = (np.radians(90), 0, 0)
cam.data.lens = 72
scene.camera = cam

# ------------------------------------------------------------------ date -> personaj
d0 = np.load(os.path.join(POSES, "letters.npz"))
SH = d0["shoulders"]
model_sh = np.array([rig.matrix_world @ rig.data.bones[f"upperarm01.{s}"].head_local for s in "RL"])
OFFSET = model_sh.mean(axis=0) - SH.mean(axis=0)        # datele și personajul au aceeași scară
# Pe verticală însă proporțiile diferă: în date nasul e la 1,60 m (centrul capului
# avatarului vechi), iar la omul MakeHuman nasul e mai sus față de umeri. Fără
# corecție, semnele de la față (Mulțumesc, Apă, Mâncare) ieșeau ~8 cm prea jos.
# Întindem înălțimea față de linia umerilor: nasul din date -> nasul modelului.
_eyes = [rig.matrix_world @ rig.data.bones[f"eye.{s}"].head_local for s in "LR"
         if f"eye.{s}" in rig.data.bones]
MODEL_NOSE_Z = (sum(e.z for e in _eyes) / len(_eyes) - 0.035) if _eyes else 1.66
SH_Z_DATA, SH_Z_MODEL = float(SH[:, 2].mean()), float(model_sh[:, 2].mean())
KZ = (MODEL_NOSE_Z - SH_Z_MODEL) / (float(d0["head"][2]) - SH_Z_DATA)
print("SCARA VERTICALA", round(KZ, 3), "nas model", round(MODEL_NOSE_Z, 3))


def to_model(v):
    """Un punct din date -> locul lui pe personaj."""
    v = np.array(v, float) + OFFSET
    v[..., 2] = SH_Z_MODEL + (np.asarray(v[..., 2]) - (SH_Z_DATA + OFFSET[2])) * KZ
    return v
SIDE = {0: "R", 1: "L"}                                  # mâna din stânga ecranului = dreapta avatarului


def empty(name):
    o = bpy.data.objects.new(name, None)
    scene.collection.objects.link(o)
    return o


FINGERS = {  # os -> (punctul de început, punctul spre care privește)
    "finger1-1": (1, 2), "finger1-2": (2, 3), "finger1-3": (3, 4),
    "metacarpal1": (0, 5), "finger2-1": (5, 6), "finger2-2": (6, 7), "finger2-3": (7, 8),
    "metacarpal2": (0, 9), "finger3-1": (9, 10), "finger3-2": (10, 11), "finger3-3": (11, 12),
    "metacarpal3": (0, 13), "finger4-1": (13, 14), "finger4-2": (14, 15), "finger4-3": (15, 16),
    "metacarpal4": (0, 17), "finger5-1": (17, 18), "finger5-2": (18, 19), "finger5-3": (19, 20),
}
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="POSE")
ctl = {}
for k, s in SIDE.items():
    pb = rig.pose.bones
    wrist_t, elbow_t = empty(f"tinta_incheietura.{s}"), empty(f"tinta_cot.{s}")
    ik = pb[f"lowerarm02.{s}"].constraints.new("IK")
    ik.target, ik.chain_count, ik.use_tail = wrist_t, 4, True
    ik.pole_target, ik.pole_angle = elbow_t, np.radians(-90)
    hand_dir, hand_side = empty(f"tinta_palma.{s}"), empty(f"tinta_lat.{s}")
    c1 = pb[f"wrist.{s}"].constraints.new("DAMPED_TRACK")
    c1.target, c1.track_axis = hand_dir, "TRACK_Y"
    c2 = pb[f"wrist.{s}"].constraints.new("LOCKED_TRACK")
    c2.target, c2.lock_axis = hand_side, "LOCK_Y"
    fing = {}
    for bone in FINGERS:
        t = empty(f"tinta_{bone}.{s}")
        c = pb[f"{bone}.{s}"].constraints.new("DAMPED_TRACK")
        c.target, c.track_axis = t, "TRACK_Y"
        fing[bone] = (t, c)
    ctl[k] = dict(wrist=wrist_t, elbow=elbow_t, dir=hand_dir, side=hand_side,
                  hand_cons=[c1, c2], fing=fing)
bpy.ops.object.mode_set(mode="OBJECT")

# axa locală a osului încheieturii care arată spre arătător (pentru Locked Track)
for k, s in SIDE.items():
    b = rig.data.bones[f"wrist.{s}"]
    to_index = (b.matrix_local.inverted() @ rig.data.bones[f"metacarpal1.{s}"].head_local)
    ax = max(("X", "Z"), key=lambda a: abs(getattr(to_index, a.lower())))
    sign = "" if getattr(to_index, ax.lower()) > 0 else "NEGATIVE_"
    ctl[k]["hand_cons"][1].track_axis = f"TRACK_{sign}{ax}"
    print("AXA LAT", s, ctl[k]["hand_cons"][1].track_axis)


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def set_pose(hands, elbows, wrists):
    for k, c in ctl.items():
        el, wr = to_model(elbows[k]), to_model(wrists[k])
        sh = to_model(SH[k])
        # ținta cotului: în jos și puțin în afară, ca la un om care semnează
        # (altfel cotul se ridica lateral, „în aripă”)
        out = np.array([0.35 if k == 1 else -0.35, 0.15, -1.0])
        c["elbow"].location = tuple(el + out * 0.4)
        c["wrist"].location = tuple(wr)
        p = hands[k]
        visible = not np.isnan(p).any()
        for con in c["hand_cons"] + [con for _, con in c["fing"].values()]:
            con.influence = 1.0 if visible else 0.0
        if not visible:
            continue
        p = p - p[0] + wr                                   # mâna lipită de încheietura țintă
        c["dir"].location = tuple(wr + unit(p[9] - p[0]) * 2.0)
        c["side"].location = tuple(wr + unit(p[5] - p[17]) * 2.0)
        for bone, (t, _) in c["fing"].items():
            a, b = FINGERS[bone]
            t.location = tuple(p[a] + unit(p[b] - p[a]) * 2.0)
        _ = sh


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
            render(os.path.join(OUT, "letters", f"{ch}.jpg"))
            n += 1
        continue
    count = len(d["hands"]) if MAX is None else min(MAX, len(d["hands"]))
    step = max(1, len(d["hands"]) // count)
    for i in range(0, len(d["hands"]), step)[:count]:
        set_pose(d["hands"][i], d["elbows"][i], d["wrists"][i])
        render(os.path.join(OUT, name, f"{i:04d}.jpg"))
        n += 1
    print(f"RANDAT {name}: {count} cadre ({time.time() - t0:.0f} s)", flush=True)
print(f"GATA: {n} imagini in {time.time() - t0:.0f} s", flush=True)
