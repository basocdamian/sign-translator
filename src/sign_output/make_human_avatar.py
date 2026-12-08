"""Creează personajul 3D realist pentru avatar, cu MPFB (MakeHuman pentru Blender),
și îl salvează în data/avatar3d/human.blend. Rulează ÎN Blender (fără fereastră):

    blender.exe --background --python src\\sign_output\\make_human_avatar.py -- data\\avatar3d\\human.blend

Personajul: bărbat tânăr, piele, ochi, sprâncene, gene, păr scurt, haine casual
(toate din pachetul gratuit „makehuman_system_assets”, licență CC0) și scheletul
„default”, care are oase pentru fiecare deget. Scriptul render_avatar_human.py
mișcă apoi acest schelet după pozițiile semnelor.
"""
import os
import sys

import bpy
from bl_ext.blender_org.mpfb.services import HumanService, LocationService

OUT = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
DATA = LocationService.get_user_data()


def asset(kind, name, ext):
    return os.path.join(DATA, kind, name, f"{name}.{ext}")


bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()

macros = {"gender": 1.0, "age": 0.5, "muscle": 0.5, "weight": 0.5, "height": 0.5,
          "proportions": 0.5, "cupsize": 0.5, "firmness": 0.5,
          "race": {"african": 0.0, "asian": 0.0, "caucasian": 1.0}}
human = HumanService.create_human(macro_detail_dict=macros)
rig = HumanService.add_builtin_rig(human, "default")
HumanService.set_character_skin(asset("skins", "young_caucasian_male", "mhmat"), human,
                                skin_type="MAKESKIN")
for kind, name in (("eyes", "high-poly"), ("eyebrows", "eyebrow001"), ("eyelashes", "eyelashes01"),
                   ("hair", "short02"), ("clothes", "male_casualsuit01")):
    HumanService.add_mhclo_asset(asset(kind, name, "mhclo"), human,
                                 asset_type=kind.capitalize().rstrip("s") if kind != "clothes"
                                 else "Clothes", material_type="MAKESKIN")

print("OASE:", ", ".join(b.name for b in rig.data.bones))
mw = rig.matrix_world
for n in ("upperarm01.L", "upperarm01.R", "head", "hand.L", "hand.R", "lowerarm01.L"):
    if n in rig.data.bones:
        b = rig.data.bones[n]
        print("OS", n, tuple(round(v, 3) for v in mw @ b.head_local), "->",
              tuple(round(v, 3) for v in mw @ b.tail_local))
bpy.ops.wm.save_as_mainfile(filepath=OUT)
print("SALVAT", OUT)
