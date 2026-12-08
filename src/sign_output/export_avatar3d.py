"""Exportă pozițiile 3D ale mâinilor și brațelor, cadru cu cadru, pentru
avatarul 3D randat în Blender (vezi render_avatar3d.py).

Folosește exact aceeași pregătire ca avatarul 2D (text_to_sign.py): netezire,
cadre lipsă completate, viteză reală, mâini așezate față de corp. Fiecare semn
devine un clip: mâinile urcă din repaus, fac semnul, apoi coboară.
Pentru litere se exportă câte o singură poziție (forma mâinii, nemișcată).

Coordonatele 3D (în metri, ca în Blender):
  X = dreapta, Z = în sus, Y = adâncime (negativ = spre cameră).
  Adâncimea degetelor vine din coordonata z a MediaPipe.

Rulare (din folderul sign-translator):
    venv\\Scripts\\python.exe src\\sign_output\\export_avatar3d.py
Rezultat: data/avatar3d/poses/<SEMN>.npz și data/avatar3d/poses/letters.npz
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import text_to_sign as ts  # noqa: E402

OUT = os.path.join("data", "avatar3d", "poses")

# scara: lățimea umerilor din avatarul 2D = 0,38 m
PPM = (2 * ts.SHOULDER_DX * ts.W * ts.SS) / 0.38      # pixeli pe metru
HEAD_PX = np.array(ts._p(*ts.HEAD_C), float)
HEAD_Z = 1.60                                          # înălțimea capului (m)
PALM_M = ts.PALM_LEN * ts.H * ts.SS / PPM              # lungimea palmei în metri
HAND_Y = -0.22                                         # mâinile, în fața corpului
ELBOW_Y = -0.08


def to_world(px):
    """Pixeli (avatarul 2D, mărit) -> metri (X, Z)."""
    px = np.asarray(px, float)
    x = (px[..., 0] - HEAD_PX[0]) / PPM
    z = HEAD_Z - (px[..., 1] - HEAD_PX[1]) / PPM
    return x, z


def hand_3d(pose):
    """(puncte în pixeli, adâncime relativă) -> (21, 3) în metri."""
    pts, zrel = pose
    x, z = to_world(pts)
    y = HAND_Y + zrel * PALM_M
    return np.stack([x, y, z], axis=1)


def frame_record(avatar, pose):
    """Un cadru: mâinile (2, 21, 3) cu NaN dacă lipsesc, plus coatele și
    încheieturile (2, 3) - calculate ca în avatarul 2D."""
    hands = np.full((2, 21, 3), np.nan)
    elbows = np.zeros((2, 3))
    wrists = np.zeros((2, 3))
    a, b = ts.UPPER_ARM * ts.H * ts.SS, ts.FOREARM * ts.H * ts.SS
    for k, (side, shoulder) in enumerate((("L", avatar._shoulders[0]), ("R", avatar._shoulders[1]))):
        p = pose[side]
        wrist_px = p[0][0] if p is not None else avatar._rest[side]
        outward = 1.0 if shoulder[0] > HEAD_PX[0] else -1.0
        elbow_px = ts._elbow(shoulder, wrist_px, a, b, outward)
        ex, ez = to_world(elbow_px)
        wx, wz = to_world(wrist_px)
        elbows[k] = (ex, ELBOW_Y if p is not None else 0.0, ez)
        wrists[k] = (wx, HAND_Y if p is not None else 0.02, wz)
        if p is not None:
            hands[k] = hand_3d(p)
            wrists[k] = hands[k][0]
    return hands, elbows, wrists


def sign_clip(avatar, sign):
    rest = {"L": None, "R": None}
    poses = [pose for pose, _ in avatar._sign_poses(sign, {})]
    clip = list(avatar._transition(rest, poses[0], {}, ts.TRANS))
    clip += [(p, {}) for p in poses]
    clip += list(avatar._transition(poses[-1], rest, {}, ts.TRANS))
    return [frame_record(avatar, p) for p, _ in clip]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    av = ts.SignAvatar()
    sl, sr = (np.array(to_world(np.array(s, float))) for s in av._shoulders)
    common = dict(shoulders=np.array([[sl[0], 0.0, sl[1]], [sr[0], 0.0, sr[1]]]),
                  head=np.array([0.0, 0.0, HEAD_Z]), palm=PALM_M)
    for sign in sorted(av.sign_anim):
        frames = sign_clip(av, sign)
        np.savez(os.path.join(OUT, f"{sign}.npz"),
                 hands=np.array([f[0] for f in frames]),
                 elbows=np.array([f[1] for f in frames]),
                 wrists=np.array([f[2] for f in frames]), **common)
        print(f"{sign}: {len(frames)} cadre")
    # poziția de repaus (mâinile jos), pentru momentele fără semn
    rest = frame_record(av, {"L": None, "R": None})
    np.savez(os.path.join(OUT, "_REST.npz"), hands=np.array([rest[0]]),
             elbows=np.array([rest[1]]), wrists=np.array([rest[2]]), **common)
    letters, recs = sorted(av.letters), []
    for ch in letters:
        # puțin mai jos și spre centru decât la 2D: mâna 3D e mărită și altfel
        # ar intra sub caseta cu litera din colțul din dreapta sus
        pose = {"L": None, "R": av._pose(av.letters[ch], palm=0.13, center_at=(0.64, 0.46))}
        recs.append(frame_record(av, pose))
    np.savez(os.path.join(OUT, "letters.npz"), names=np.array(letters),
             hands=np.array([r[0] for r in recs]), elbows=np.array([r[1] for r in recs]),
             wrists=np.array([r[2] for r in recs]), **common)
    print(f"litere: {len(letters)}")
