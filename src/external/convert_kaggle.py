"""Extrage din asl-signs.zip (Kaggle) cuvintele alese și le salvează în
data/external/kaggle/<CUVANT>.npz, în formatul nostru (132 de numere pe cadru).

Varianta de conversie (oglindire, mâna dominantă) a fost aleasă experimental:
cu ea, modelul antrenat doar pe datele proprii recunoaște cel mai bine
semnele Kaggle comune (28,7%, față de 6–17% pentru celelalte variante).

Rulare (din folderul sign-translator):
    venv\\Scripts\\python.exe src\\external\\convert_kaggle.py C:\\Users\\...\\asl-signs.zip
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kaggle_data import load_example, read_index  # noqa: E402

# semnul din Kaggle -> eticheta noastră
SIGNS = {
    "hello": "HELLO", "thankyou": "THANKYOU", "yes": "YES", "no": "NO",
    "please": "PLEASE", "water": "WATER",
    "food": "EAT",            # în ASL, „mâncare” și „a mânca” au același semn
    "where": "WHERE", "who": "WHO", "why": "WHY", "wait": "WAIT",
    "finish": "FINISH", "drink": "DRINK", "hungry": "HUNGRY", "thirsty": "THIRSTY",
    "fine": "FINE", "sick": "SICK", "owie": "HURT", "potty": "TOILET",
    "home": "HOME", "go": "GO",
}
OPTIONS = dict(flip=True, swap=False, dominant_right=True)
OUT = os.path.join("data", "external", "kaggle")

_zip = None


def _init(zip_path):
    global _zip
    from kaggle_data import read_index as ri
    _zip, _ = ri(zip_path)


def _convert(path):
    try:
        return load_example(_zip, path, with_pose=True, **OPTIONS)
    except Exception:                     # fișier defect: îl sărim
        return None


if __name__ == "__main__":
    zip_path = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    _, df = read_index(zip_path)
    df = df[df.sign.isin(SIGNS)]
    print(f"{len(df)} exemple de convertit, {len(SIGNS)} semne", flush=True)
    t0 = time.time()
    with Pool(8, initializer=_init, initargs=(zip_path,)) as pool:
        for k, (sign, label) in enumerate(SIGNS.items(), 1):
            rows = df[df.sign == sign]
            seqs = pool.map(_convert, rows.path.tolist(), chunksize=8)
            keep = [(s, p) for s, p in zip(seqs, rows.participant_id)
                    if s is not None and len(s[0]) >= 3]
            data = np.concatenate([s for (s, _), _ in keep]).astype(np.float32)
            lengths = np.array([len(s) for (s, _), _ in keep])
            poses = np.stack([r for (_, r), _ in keep]).astype(np.float32)
            people = np.array([p for _, p in keep])
            np.savez_compressed(os.path.join(OUT, f"{label}.npz"), data=data,
                                lengths=lengths, participants=people, poses=poses)
            print(f"[{k}/{len(SIGNS)}] {label}: {len(keep)} exemple "
                  f"({time.time() - t0:.0f} s)", flush=True)
    print("Gata.", flush=True)
