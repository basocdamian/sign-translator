"""Antrenarea LSTM pe datele PROPRII + setul public Google ISLR (Kaggle).

De ce: datele proprii sunt de la o singură persoană. Setul Kaggle aduce
aceleași cuvinte (și altele noi) de la 21 de persoane, deci modelul învață
să recunoască semnul la oricine, nu doar la cine l-a înregistrat.

Date:
- proprii:  data/sequences/<CUVANT>/*.npy      (30 x 132, fereastră de ~1,6 s)
- Kaggle:   data/external/kaggle/<CUVANT>.npz  (secvențe de lungimi diferite,
            ~30 cadre/s; vezi src/external/convert_kaggle.py)

Testare cinstită, în două feluri:
1. Kaggle: 3 PERSOANE întregi sunt păstrate deoparte -> test pe oameni noi;
2. proprii: aceeași împărțire 80/20 ca în train_lstm.py.

Modelul anterior (doar date proprii) se păstrează în models/backup_own_only/.

Rulare (din folderul sign-translator):
    venv\\Scripts\\python.exe src\\gesture\\train_combined.py
"""
import glob
import os
import shutil
import sys

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "external"))
from kaggle_data import build_window  # noqa: E402

rng = np.random.default_rng(42)
TEST_PEOPLE = 3            # câte persoane Kaggle păstrăm doar pentru test
KAGGLE_COPIES = 2          # câte ferestre (poziții diferite) din fiecare exemplu Kaggle
OWN_COPIES = 8             # câte variante augmentate din fiecare exemplu propriu


def augment(seq):
    """Aceeași augmentare ca în train_lstm.py: poziție, formă, mărime, viteză."""
    seq = seq.copy()
    for start in (0, 66):
        hand = seq[:, start:start + 66]
        present = np.any(hand != 0, axis=1)
        if not present.any():
            continue
        hand[present, 63:65] += rng.uniform(-0.06, 0.06, size=2)
        hand[present, :63] += rng.normal(0, 0.02, (present.sum(), 63))
        hand[present, :63] *= rng.uniform(0.9, 1.1)
    speed = rng.uniform(0.8, 1.2)
    idx = np.clip(np.round(np.arange(len(seq)) * speed), 0, len(seq) - 1).astype(int)
    return seq[idx]


# ------------------------------------------------------------------ date proprii
own_X, own_y = [], []
for folder in sorted(glob.glob("data/sequences/*")):
    files = glob.glob(os.path.join(folder, "*.npy"))
    if files:
        lab = os.path.basename(folder)
        own_X += [np.load(f) for f in files]
        own_y += [lab] * len(files)

# ------------------------------------------------------------------ date Kaggle
kag = {}
for f in sorted(glob.glob("data/external/kaggle/*.npz")):
    d = np.load(f)
    seqs = np.split(d["data"], np.cumsum(d["lengths"])[:-1])
    kag[os.path.splitext(os.path.basename(f))[0]] = (seqs, d["participants"])

labels = sorted(set(own_y) | set(kag))
lab_id = {l: i for i, l in enumerate(labels)}
print(f"{len(labels)} clase: {' '.join(labels)}")

# împărțirea datelor proprii (ca în train_lstm.py)
oy = np.array([lab_id[l] for l in own_y])
oX = np.array(own_X, dtype=np.float32)
oX_tr, oX_te, oy_tr, oy_te = train_test_split(oX, oy, test_size=0.2, random_state=42, stratify=oy)

# împărțirea Kaggle pe PERSOANE
people = sorted({int(p) for _, ps in kag.values() for p in ps})
test_people = set(people[-TEST_PEOPLE:])
kX_tr, ky_tr, kX_te, ky_te = [], [], [], []
for lab, (seqs, ps) in kag.items():
    for s, p in zip(seqs, ps):
        if int(p) in test_people:
            kX_te.append(build_window(s, position=0.5))
            ky_te.append(lab_id[lab])
        else:
            for _ in range(KAGGLE_COPIES):
                fps = 30.0 * rng.uniform(0.8, 1.25)          # semn puțin mai rapid/lent
                kX_tr.append(build_window(s, src_fps=fps, position=rng.uniform(0.15, 0.85)))
                ky_tr.append(lab_id[lab])
print(f"Kaggle: {len(people)} persoane, test pe {sorted(test_people)}; "
      f"{len(kX_tr)} ferestre antrenare, {len(kX_te)} test")


# ------------------------------------------------------------------ exemple NIMIC
def still_windows(n):
    """Ferestre „fără semn”: mâna stă (aproape) nemișcată, cu tremurul
    obișnuit al MediaPipe, uneori alunecă ușor, intră sau iese din imagine.
    Fără ele, modelul învăța că orice mână ținută pe loc e un cuvânt."""
    frames = [f for s in own_X for f in s if np.any(f != 0)]
    frames += [f for seqs, _ in kag.values() for s in seqs[::5] for f in s[::3] if np.any(f != 0)]
    frames = np.array(frames, dtype=np.float32)
    out = []
    for _ in range(n):
        a = frames[rng.integers(len(frames))]
        w = np.repeat(a[None], SEQ_LEN, axis=0)
        drift = rng.uniform(-0.04, 0.04, size=2) * np.linspace(0, 1, SEQ_LEN)[:, None]
        for start in (0, 66):
            if np.any(a[start:start + 66] != 0):
                w[:, start:start + 63] += rng.normal(0, 0.012, (SEQ_LEN, 63))
                w[:, start + 63:start + 65] += drift + rng.normal(0, 0.003, (SEQ_LEN, 2))
        cut = rng.random()
        if cut < 0.2:                               # mâna intră în imagine
            w[: rng.integers(5, 20)] = 0
        elif cut < 0.4:                             # mâna iese din imagine
            w[rng.integers(10, 25):] = 0
        out.append(w)
    return out


SEQ_LEN = 30
nimic_id = lab_id["NIMIC"]
X_still = still_windows(4000)
print(f"NIMIC: {len(X_still)} ferestre cu mâna nemișcată adăugate")

# setul de antrenare: Kaggle + proprii (augmentate, ca să nu fie „înecate”)
X_tr = list(kX_tr) + list(oX_tr) + [augment(s) for s in oX_tr for _ in range(OWN_COPIES)] + X_still
y_tr = list(ky_tr) + list(oy_tr) + [y for y in oy_tr for _ in range(OWN_COPIES)] + [nimic_id] * len(X_still)
X_tr = np.array(X_tr, dtype=np.float32)
y_tr = np.array(y_tr)
order = rng.permutation(len(y_tr))
X_tr, y_tr = X_tr[order], y_tr[order]
print(f"Antrenare: {len(y_tr)} exemple în total")

# ponderi pe clase: clasele cu puține exemple (doar proprii) contează la fel
counts = np.bincount(y_tr, minlength=len(labels))
class_weight = {i: len(y_tr) / (len(labels) * max(c, 1)) for i, c in enumerate(counts)}

# ------------------------------------------------------------------ modelul
model = keras.Sequential([
    layers.Input(shape=(30, 132)),
    layers.LSTM(96, return_sequences=True),
    layers.LSTM(96),
    layers.Dropout(0.3),
    layers.Dense(64, activation="relu"),
    layers.Dense(len(labels), activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()
stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)
model.fit(X_tr, y_tr, epochs=60, batch_size=64, validation_split=0.1,
          class_weight=class_weight, callbacks=[stop], verbose=2)


# ------------------------------------------------------------------ evaluare
def report(name, X, y):
    pred = np.argmax(model.predict(np.array(X, dtype=np.float32), verbose=0), axis=1)
    y = np.array(y)
    acc = float(np.mean(pred == y))
    present = sorted(set(y))
    rep = classification_report(y, pred, labels=present,
                                target_names=[labels[i] for i in present], digits=3, zero_division=0)
    return acc, f"=== {name}: acuratete {acc * 100:.2f}% pe {len(y)} exemple ===\n{rep}\n", pred


acc_k, txt_k, pred_k = report("Kaggle, persoane NEVAZUTE la antrenare", kX_te, ky_te)
acc_o, txt_o, pred_o = report("Date proprii (test 20%)", oX_te, oy_te)
print(txt_k)
print(txt_o)

# test nou: mâna nemișcată trebuie să dea NIMIC, nu un cuvânt
still_test = still_windows(500)
p_still = model.predict(np.array(still_test, dtype=np.float32), verbose=0)
sure = p_still.max(axis=1) >= 0.8
false_words = int(np.sum(sure & (p_still.argmax(axis=1) != nimic_id)))
txt_s = (f"=== Mâna nemișcată (500 de ferestre): {false_words} cuvinte false sigure "
         f"({false_words / 5:.1f}%) ===\n")
print(txt_s)
txt_o += "\n" + txt_s

# ------------------------------------------------------------------ salvare
os.makedirs("models/backup_own_only", exist_ok=True)
for f in ("gesture_lstm.keras", "gesture_lstm.npz", "labels_lstm.txt"):
    src = os.path.join("models", f)
    dst = os.path.join("models", "backup_own_only", f)
    if os.path.exists(src) and not os.path.exists(dst):
        shutil.copy(src, dst)                  # modelul vechi rămâne salvat
model.save("models/gesture_lstm.keras")
with open("models/labels_lstm.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(labels))
from numpy_models import export_keras  # noqa: E402
export_keras(model, "models/gesture_lstm.npz")
os.makedirs("results", exist_ok=True)
with open("results/evaluare_combinat.txt", "w", encoding="utf-8") as f:
    f.write(f"Clase: {' '.join(labels)}\n")
    f.write(f"Kaggle: {len(people)} persoane; test pe persoanele {sorted(test_people)}\n\n")
    f.write(txt_k + "\n" + txt_o)
    f.write("\nMatricea de confuzie (Kaggle, persoane noi):\n")
    f.write(np.array2string(confusion_matrix(ky_te, pred_k, labels=range(len(labels))),
                            max_line_width=250))
print("Model salvat. Rezultate: results/evaluare_combinat.txt")
