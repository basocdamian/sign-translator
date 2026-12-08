"""Graficele și cifrele FINALE pentru raport (versiunea cu date proprii + Kaggle).

Produce în results/figuri_final/:
  f_dataset.png        - exemple pe clase (proprii / Kaggle)
  f_confuzie_cuvinte.png - matricea de confuzie LSTM pe persoane nevăzute
  f_confuzie_litere.png  - matricea de confuzie CNN (litere)
  f_indicatori.png     - acuratețe / precizie / recall
  f_timp.png           - timpul de procesare pe etape (modelele NumPy)
  f_flux.png           - recunoașterea în flux continuu: decizia veche vs nouă
  f_decizie.png        - cum decide programul la sfârșitul semnului (un exemplu)
și results/rezultate_finale.txt cu toate cifrele.

Rulare (din folderul sign-translator):
    venv\\Scripts\\python.exe src\\evaluation\\make_figures_final.py
"""
import glob
import os
import sys
import time

sys.modules["tensorflow"] = None
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "gesture"), os.path.join(HERE, "..", "external"), HERE]

import cv2  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix,  # noqa: E402
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split  # noqa: E402

import word_recognizer as wr  # noqa: E402
from kaggle_data import build_window  # noqa: E402
from numpy_models import NumpyModel  # noqa: E402

OUT = os.path.join("results", "figuri_final")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})
C1, C2, C3, C4 = "#2a6fdb", "#7fa8e8", "#c9d9f5", "#c79a1e"
TEST_PEOPLE = {55372, 61333, 62590}
report = []


def say(line=""):
    print(line)
    report.append(line)


# ------------------------------------------------------------------ date
labels = open("models/labels_lstm.txt", encoding="utf-8").read().split()
lab_id = {l: i for i, l in enumerate(labels)}
own_X, own_y = [], []
for folder in sorted(glob.glob("data/sequences/*")):
    files = glob.glob(os.path.join(folder, "*.npy"))
    if files:
        own_X += [np.load(f) for f in files]
        own_y += [os.path.basename(folder)] * len(files)
oy = np.array([lab_id[l] for l in own_y])
oX = np.array(own_X, dtype=np.float32)
_, oX_te, _, oy_te = train_test_split(oX, oy, test_size=0.2, random_state=42, stratify=oy)

kag_count, kX_te, ky_te = {}, [], []
for f in sorted(glob.glob("data/external/kaggle/*.npz")):
    lab = os.path.splitext(os.path.basename(f))[0]
    d = np.load(f)
    seqs = np.split(d["data"], np.cumsum(d["lengths"])[:-1])
    kag_count[lab] = len(seqs)
    for s, p in zip(seqs, d["participants"]):
        if int(p) in TEST_PEOPLE:
            kX_te.append(build_window(s, position=0.5))
            ky_te.append(lab_id[lab])
own_count = {l: own_y.count(l) for l in labels}

# Figura: setul de date
fig, ax = plt.subplots(figsize=(12, 4))
x = np.arange(len(labels))
a = [own_count.get(l, 0) for l in labels]
b = [kag_count.get(l, 0) for l in labels]
ax.bar(x, a, color=C1, label="date proprii")
ax.bar(x, b, bottom=a, color=C2, label="Google ISLR (Kaggle)")
ax.set_xticks(x, labels, rotation=55, ha="right", rotation_mode="anchor")
ax.set_ylabel("Număr de secvențe")
ax.legend(frameon=False)
fig.savefig(os.path.join(OUT, "f_dataset.png"))
plt.close(fig)
say(f"Cuvinte: {len(labels)} clase; secvente proprii {len(own_y)}, Kaggle {sum(kag_count.values())}")

# ------------------------------------------------------------------ modele
lstm = NumpyModel("models/gesture_lstm.npz")
cnn = NumpyModel("models/letters_cnn.npz")
letters = open("models/labels_letters.txt", encoding="utf-8").read().split()


def predict(model, X):
    return np.array([np.argmax(model.predict_one(x)) for x in X])


def metrics(y, p):
    # media macro doar pe clasele care există în setul de test
    lab = np.unique(y)
    return (accuracy_score(y, p) * 100,
            precision_score(y, p, labels=lab, average="macro", zero_division=0) * 100,
            recall_score(y, p, labels=lab, average="macro", zero_division=0) * 100)


pk = predict(lstm, kX_te)
po = predict(lstm, oX_te)
m_k, m_o = metrics(ky_te, pk), metrics(oy_te, po)

lX, ly = [], []
for f in sorted(glob.glob("data/letters/*/*.csv")):
    lab = os.path.splitext(os.path.basename(f))[0]
    dd = pd.read_csv(f, header=None).values.astype("float32").reshape(-1, 21, 3)
    cut = int(len(dd) * 0.8)
    lX += list(dd[cut:])
    ly += [letters.index(lab)] * (len(dd) - cut)
pl = predict(cnn, lX)
m_l = metrics(ly, pl)
say(f"LSTM persoane noi (Kaggle): acc {m_k[0]:.2f} prec {m_k[1]:.2f} rec {m_k[2]:.2f} pe {len(ky_te)}")
say(f"LSTM date proprii:          acc {m_o[0]:.2f} prec {m_o[1]:.2f} rec {m_o[2]:.2f} pe {len(oy_te)}")
say(f"CNN litere:                 acc {m_l[0]:.2f} prec {m_l[1]:.2f} rec {m_l[2]:.2f} pe {len(ly)}")
for lab in ("J", "Z"):
    if lab in lab_id:
        mask = oy_te == lab_id[lab]
        say(f"  litera {lab} (test propriu): {int((po[mask] == lab_id[lab]).sum())}/{int(mask.sum())}")


def confusion(y, p, names, title, path, size):
    present = sorted(set(y) | set(p))
    cm = confusion_matrix(y, p, labels=present)
    pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100
    fig, ax = plt.subplots(figsize=size)
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    nm = [names[i] for i in present]
    ax.set_xticks(range(len(nm)), nm, rotation=60, ha="right", rotation_mode="anchor", fontsize=9)
    ax.set_yticks(range(len(nm)), nm, fontsize=9)
    ax.set_xlabel("Clasa prezisă")
    ax.set_ylabel("Clasa reală")
    for i in range(len(nm)):
        for j in range(len(nm)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if pct[i, j] > 60 else "#1a1a1a")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="% din clasa reală")
    fig.savefig(path)
    plt.close(fig)


confusion(ky_te, pk, labels, "", os.path.join(OUT, "f_confuzie_cuvinte.png"), (9, 7.5))
confusion(ly, pl, letters, "", os.path.join(OUT, "f_confuzie_litere.png"), (9, 7.5))

# Figura: indicatori
fig, ax = plt.subplots(figsize=(8, 3.8))
groups = ["CNN – litere", "LSTM – date proprii", "LSTM – persoane noi"]
vals = [m_l, m_o, m_k]
xx = np.arange(3)
for k, (name, color) in enumerate((("Acuratețe", C1), ("Precizie", C2), ("Recall", C3))):
    bars = ax.bar(xx + (k - 1) * 0.26, [v[k] for v in vals], 0.24, label=name, color=color)
    ax.bar_label(bars, fmt="%.1f", fontsize=9)
ax.set_xticks(xx, groups)
ax.set_ylabel("%")
ax.set_ylim(0, 112)
ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.3))
fig.savefig(os.path.join(OUT, "f_indicatori.png"))
plt.close(fig)

# ------------------------------------------------------------------ timp de răspuns
import mediapipe as mp  # noqa: E402
cap = cv2.VideoCapture(0)
frames = []
for _ in range(80):
    ok, fr = cap.read()
    if ok:
        frames.append(cv2.cvtColor(cv2.flip(fr, 1), cv2.COLOR_BGR2RGB))
cap.release()
src = "camera" if frames else "imagini goale"
frames = frames or [np.zeros((480, 640, 3), np.uint8)]


def bench(fn, n):
    for _ in range(5):
        fn()
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t))


hands = mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
it = iter(range(10 ** 9))
t_mp = bench(lambda: hands.process(frames[next(it) % len(frames)]), 100)
t_cnn = bench(lambda: cnn.predict_one(lX[0]), 300)
t_lstm = bench(lambda: lstm.predict_one(oX_te[0]), 300)
fig, ax = plt.subplots(figsize=(7.5, 2.8))
names = ["MediaPipe Hands", "CNN (o literă)", "LSTM (un cuvânt)", "Total pe cadru"]
vv = [t_mp, t_cnn, t_lstm, t_mp + t_lstm]
bars = ax.barh(names, vv, color=[C2, C2, C2, C1])
ax.bar_label(bars, fmt="%.1f ms", padding=4, fontsize=10)
ax.invert_yaxis()
ax.axvline(33.3, color="#999999", ls="--", lw=1)
ax.text(33.3, -0.6, " limita pentru 30 cadre/s", color="#666666", fontsize=9, va="bottom")
ax.set_xlim(0, max(max(vv) * 1.3, 40))
ax.set_xlabel("Timp pe cadru, ms (mediana)")
fig.savefig(os.path.join(OUT, "f_timp.png"))
plt.close(fig)
say(f"Timp ({src}): MediaPipe {t_mp:.2f} ms, CNN {t_cnn:.2f} ms, LSTM {t_lstm:.2f} ms, total {t_mp + t_lstm:.2f} ms")

# ------------------------------------------------------------------ flux continuu
import simulate_stream as ss  # noqa: E402
streams = [ss.make_stream(6) for _ in range(60)]
rec = wr.WordRecognizer()
res = {}
for key, end in (("vechi", False), ("nou", True)):
    wr.END_OF_SIGN, wr.SMOOTH_SEC, wr.CONFIDENCE_MIN = end, 0.0, 0.85
    wr.MIN_PREDICTIONS = 3
    tot, s, d, i = ss.run(streams, rec)
    res[key] = [100 * (tot - s - d) / tot, 100 * s / tot, 100 * d / tot, 100 * i / tot]
    say(f"Flux continuu ({key}): corecte {res[key][0]:.1f}, gresite {res[key][1]:.1f}, "
        f"ratate {res[key][2]:.1f}, in plus {res[key][3]:.1f} ({tot} semne)")
wr.END_OF_SIGN = True
fig, ax = plt.subplots(figsize=(8, 3.6))
cats = ["Corecte", "Greșite", "Ratate", "În plus"]
xx = np.arange(4)
for k, (key, name, color) in enumerate((("vechi", "decizie în timpul semnului", C3),
                                         ("nou", "decizie la sfârșitul semnului", C1))):
    bars = ax.bar(xx + (k - 0.5) * 0.38, res[key], 0.36, label=name, color=color)
    ax.bar_label(bars, fmt="%.1f", fontsize=9)
ax.set_xticks(xx, cats)
ax.set_ylabel("% din semnele executate")
ax.legend(frameon=False)
fig.savefig(os.path.join(OUT, "f_flux.png"))
plt.close(fig)

# Figura: decizia la sfârșitul semnului, pe un exemplu
ss.rng = np.random.default_rng(3)
frames_s, truth = ss.make_stream(3)
rec.reset()
T, A, P, D = [], [], [], []
for t in np.arange(0, len(frames_s) / ss.SRC_FPS, 1 / ss.CAMERA_FPS):
    info = rec.step(frames_s[min(int(t * ss.SRC_FPS), len(frames_s) - 1)], t)
    T.append(t)
    A.append(rec.activity)
    P.append(info["confidence"] if info["current"] not in ("-", "NIMIC") else 0)
    if info["new_word"]:
        D.append((t, info["new_word"]))
fig, ax = plt.subplots(figsize=(9, 3.2))
ax.plot(T, np.clip(A, 0, 3) / 3, color=C2, label="mișcarea mâinii (normalizată)")
ax.plot(T, P, color=C1, label="siguranța modelului")
ax.axhline(0.85, color="#999999", ls="--", lw=1)
for t, w in D:
    ax.axvline(t, color=C4, lw=1.5)
    ax.text(t, 1.03, w, color=C4, ha="center", fontsize=10)
ax.set_ylim(0, 1.12)
ax.set_xlabel("Timp, s")
ax.legend(frameon=False, loc="upper right", fontsize=9, bbox_to_anchor=(1, -0.18), ncol=2)
fig.savefig(os.path.join(OUT, "f_decizie.png"))
plt.close(fig)
say(f"Exemplu decizie: adevarat {truth}, gasit {[w for _, w in D]}")

with open(os.path.join("results", "rezultate_finale.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(report) + "\n")
print("Grafice in", OUT)
