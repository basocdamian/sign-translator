"""Conversia setului public Google ISLR (Kaggle, asl-signs.zip) în formatul nostru.

Setul Kaggle conține semne ASL de la 21 de persoane, înregistrate cu MediaPipe
Holistic (puncte pentru față, corp și mâini), câte un fișier .parquet pentru
fiecare exemplu. Noi folosim doar mâinile, în același format ca datele proprii:
132 de numere pe cadru = [mâna stângă (66), mâna dreaptă (66)], unde fiecare
mână are forma normalizată (63) + poziția încheieturii (3).

Diferențe față de datele noastre, tratate aici:
- imaginea NU e oglindită (la noi camera e în oglindă)  -> parametrul `flip`;
- etichetele stânga/dreapta pot fi inversate              -> parametrul `swap`;
- unele persoane semnează cu mâna stângă                  -> `dominant_right`
  (mâna folosită mai mult devine mâna dreaptă, prin oglindire);
- secvențele conțin doar semnul (~0,5 s), nu o fereastră de 1,6 s -> build_window.

Arhiva NU se dezarhivează: fișierele sunt citite direct din .zip.
"""
import io
import zipfile

import numpy as np
import pandas as pd

KAGGLE_FPS = 30.0        # cadre pe secundă în setul Kaggle (telefoane)
WINDOW_SEC = 1.6         # fereastra modelului nostru (vezi word_recognizer.py)
SEQ_LEN = 30


def read_index(zip_path):
    z = zipfile.ZipFile(zip_path)
    df = pd.read_csv(io.BytesIO(z.read("train.csv")))
    return z, df


def hand_block(points):
    """points: (21, 3) cu coordonatele unei mâini -> 66 de numere (ca la noi)."""
    wrist = points[0].copy()
    shape = points - points[0]
    scale = np.max(np.linalg.norm(shape[:, :2], axis=1))
    if scale > 0:
        shape = shape / scale
    return np.concatenate([shape.flatten(), wrist])


def parquet_to_sequence(raw, flip=True, swap=False, dominant_right=True, with_pose=False):
    """Transformă un exemplu Kaggle (tabel parquet) în (cadre, 132).
    Cu with_pose=True întoarce și reperele corpului (nas, umăr stâng, umăr
    drept: 6 numere, media pe cadre), folosite de avatar ca să așeze mâinile
    corect față de cap și umeri."""
    frames = np.sort(raw["frame"].unique())
    pose = raw[raw["type"] == "pose"]
    ref = []
    for idx in (0, 11, 12):                       # nasul și umerii (MediaPipe Pose)
        pt = pose[pose["landmark_index"] == idx][["x", "y"]].mean().to_numpy(dtype=float)
        if flip:
            pt[0] = 1.0 - pt[0]
        ref.append(pt)
    ref = np.concatenate(ref)
    hands = {}
    for kind in ("left_hand", "right_hand"):
        part = raw[raw["type"] == kind].sort_values(["frame", "landmark_index"])
        arr = part[["x", "y", "z"]].to_numpy(dtype=float).reshape(len(frames), 21, 3)
        if flip:                                  # oglindim, ca la camera noastră
            arr[:, :, 0] = 1.0 - arr[:, :, 0]
        hands[kind] = arr
    left, right = hands["left_hand"], hands["right_hand"]
    if swap:
        left, right = right, left
    seen_l = ~np.isnan(left[:, 0, 0])
    seen_r = ~np.isnan(right[:, 0, 0])
    if dominant_right and seen_l.sum() > seen_r.sum():
        # persoană care semnează cu stânga: o „oglindim” ca să pară dreptace
        left, right = right.copy(), left.copy()
        left[:, :, 0] = 1.0 - left[:, :, 0]
        right[:, :, 0] = 1.0 - right[:, :, 0]
        seen_l, seen_r = seen_r, seen_l
        ref[0::2] = 1.0 - ref[0::2]               # și reperele corpului, oglindite
    out = np.zeros((len(frames), 132), dtype=np.float32)
    for t in range(len(frames)):
        if seen_l[t]:
            out[t, :66] = hand_block(left[t])
        if seen_r[t]:
            out[t, 66:] = hand_block(right[t])
    return (out, ref) if with_pose else out


def build_window(seq, src_fps=KAGGLE_FPS, position=0.5, pad="zeros"):
    """Pune un semn scurt într-o fereastră de WINDOW_SEC secunde, eșantionată
    în 30 de cadre (ca la recunoașterea live).
    position: 0 = semnul la începutul ferestrei, 1 = la sfârșit.
    pad: ce punem înainte și după semn:
      "zeros" = mâna nu se vede (implicit);
      "hold"  = se repetă primul/ultimul cadru (mâna stă nemișcată).
    ATENȚIE: varianta "hold" a învățat modelul că o mână nemișcată e un
    cuvânt, iar aplicația afișa mereu „WATER” când mâna stătea pe loc."""
    n = len(seq)
    duration = (n - 1) / src_fps
    targets = np.linspace(0, WINDOW_SEC, SEQ_LEN)
    if duration >= WINDOW_SEC:                    # semn lung: îl comprimăm
        idx = np.round(np.linspace(0, n - 1, SEQ_LEN)).astype(int)
        return seq[idx]
    start = (WINDOW_SEC - duration) * position
    idx = np.round((targets - start) * src_fps).astype(int)
    out = seq[np.clip(idx, 0, n - 1)].copy()
    if pad == "zeros":
        out[(idx < 0) | (idx > n - 1)] = 0.0
    return out


def load_example(z, path, **kw):
    raw = pd.read_parquet(io.BytesIO(z.read(path)), columns=["frame", "type", "landmark_index", "x", "y", "z"])
    return parquet_to_sequence(raw, **kw)
