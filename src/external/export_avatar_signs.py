"""Extrage din asl-signs.zip câte 60 de exemple pentru fiecare semn din
vocabularul suplimentar al avatarului (src/sign_output/vocabulary_kaggle.py).

Aceste date sunt folosite DOAR de avatar (text -> semne): din cele 60 de
exemple, avatarul alege unul „tipic”. Modelul de recunoaștere nu le folosește.
Exemplele vin doar de la persoanele de antrenare (nu de la cele de test).

Rulare (din folderul sign-translator):
    venv\\Scripts\\python.exe src\\external\\export_avatar_signs.py C:\\...\\asl-signs.zip
Rezultat: data/external/kaggle_avatar/<ETICHETA>.npz
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "sign_output")]
from convert_kaggle import OPTIONS, _convert, _init  # noqa: E402
from kaggle_data import read_index  # noqa: E402
from vocabulary_kaggle import KAGGLE_TO_LABEL  # noqa: E402

PER_SIGN = 60
TEST_PEOPLE = {55372, 61333, 62590}
OUT = os.path.join("data", "external", "kaggle_avatar")

if __name__ == "__main__":
    zip_path = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    _, df = read_index(zip_path)
    df = df[df.sign.isin(KAGGLE_TO_LABEL) & ~df.participant_id.isin(TEST_PEOPLE)]
    t0 = time.time()
    with Pool(8, initializer=_init, initargs=(zip_path,)) as pool:
        for k, (sign, label) in enumerate(KAGGLE_TO_LABEL.items(), 1):
            rows = df[df.sign == sign].sample(min(PER_SIGN, (df.sign == sign).sum()), random_state=1)
            res = pool.map(_convert, rows.path.tolist(), chunksize=4)
            keep = [(r, p) for r, p in zip(res, rows.participant_id) if r is not None and len(r[0]) >= 3]
            if not keep:
                continue
            np.savez_compressed(
                os.path.join(OUT, f"{label}.npz"),
                data=np.concatenate([s for (s, _), _ in keep]).astype(np.float32),
                lengths=np.array([len(s) for (s, _), _ in keep]),
                participants=np.array([p for _, p in keep]),
                poses=np.stack([r for (_, r), _ in keep]).astype(np.float32))
            if k % 25 == 0:
                print(f"[{k}/{len(KAGGLE_TO_LABEL)}] {time.time() - t0:.0f} s", flush=True)
    print(f"Gata: {len(KAGGLE_TO_LABEL)} semne in {time.time() - t0:.0f} s", flush=True)
