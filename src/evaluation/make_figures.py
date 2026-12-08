"""Generează graficele și tabelul de rezultate pentru RAPORT.

Ce face:
1. Grafic cu numărul de exemple din dataset (cuvinte și litere).
2. Matricea de confuzie pentru LSTM (cuvinte) și pentru CNN (litere),
   pe ACELEAȘI date de test ca la antrenare (train_lstm.py / train_letters.py).
3. Grafic cu acuratețea, precizia și recall-ul celor două modele.
4. Timpul de răspuns al fiecărei etape (MediaPipe, CNN, LSTM), măsurat
   pe imagini reale de la cameră (dacă e disponibilă).
5. Tabel text cu toate cifrele: results/rezultate_raport.txt

Imaginile se salvează în results/figuri/ (PNG, 200 dpi, font Times New Roman,
gata de pus în raport).

Rulare (din folderul sign-translator):
    venv\\Scripts\\python.exe src\\evaluation\\make_figures.py
"""
import glob
import os
import time

import cv2
import matplotlib
matplotlib.use("Agg")                     # desenăm direct în fișiere, fără fereastră
import matplotlib.pyplot as plt           # noqa: E402
import mediapipe as mp                    # noqa: E402
import numpy as np                        # noqa: E402
import pandas as pd                       # noqa: E402
import tensorflow as tf                   # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix,  # noqa: E402
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split  # noqa: E402
from tensorflow import keras              # noqa: E402

OUT = os.path.join("results", "figuri")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 100,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})
BAR = "#2a6fdb"
BAR2 = "#7fa8e8"
BAR3 = "#c9d9f5"


# ---------------------------------------------------------------------------
# 1. Datele (exact ca la antrenare)
# ---------------------------------------------------------------------------
def load_words():
    labels = sorted(d for d in os.listdir("data/sequences")
                    if glob.glob(os.path.join("data/sequences", d, "*.npy")))
    X, y = [], []
    for i, label in enumerate(labels):
        for f in glob.glob(os.path.join("data/sequences", label, "*.npy")):
            X.append(np.load(f))
            y.append(i)
    X, y = np.array(X, dtype="float32"), np.array(y)
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2,
                                            random_state=42, stratify=y)
    return labels, y, X_test, y_test


def load_letters():
    files = sorted(glob.glob("data/letters/*/*.csv"))
    labels = sorted({os.path.splitext(os.path.basename(f))[0] for f in files})
    counts = {l: 0 for l in labels}
    X_test, y_test = [], []
    for f in files:
        letter = os.path.splitext(os.path.basename(f))[0]
        data = pd.read_csv(f, header=None).values.astype("float32").reshape(-1, 21, 3)
        counts[letter] += len(data)
        cut = int(len(data) * 0.8)
        X_test.extend(data[cut:])
        y_test.extend([labels.index(letter)] * (len(data) - cut))
    return labels, counts, np.array(X_test), np.array(y_test)


w_labels, w_y_all, w_X_test, w_y_test = load_words()
l_labels, l_counts, l_X_test, l_y_test = load_letters()

# Figura 1: dataset
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8),
                         gridspec_kw={"width_ratios": [len(w_labels), len(l_labels)]})
w_counts = [int(np.sum(w_y_all == i)) for i in range(len(w_labels))]
for ax, labels, counts, title in (
    (axes[0], w_labels, w_counts, "Cuvinte (secvențe, LSTM)"),
    (axes[1], l_labels, [l_counts[l] for l in l_labels], "Litere (cadre, CNN)"),
):
    bars = ax.bar(labels, counts, color=BAR, width=0.7)
    ax.bar_label(bars, fontsize=9)
    ax.set_title(title)
    ax.set_ylabel("Număr de exemple")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
fig.savefig(os.path.join(OUT, "fig1_dataset.png"))
plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Predicții + matrice de confuzie
# ---------------------------------------------------------------------------
def confusion_figure(y_true, y_pred, labels, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100
    size = 0.55 * len(labels) + 2
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Clasa prezisă")
    ax.set_ylabel("Clasa reală")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                        color="white" if pct[i, j] > 60 else "#1a1a1a")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="% din clasa reală")
    fig.savefig(path)
    plt.close(fig)


lstm = keras.models.load_model("models/gesture_lstm.keras")
cnn = keras.models.load_model("models/letters_cnn.keras")
w_pred = np.argmax(lstm.predict(w_X_test, verbose=0), axis=1)
l_pred = np.argmax(cnn.predict(l_X_test, verbose=0), axis=1)

confusion_figure(w_y_test, w_pred, w_labels, "Matricea de confuzie – LSTM (cuvinte)",
                 os.path.join(OUT, "fig2_confuzie_cuvinte.png"))
confusion_figure(l_y_test, l_pred, l_labels, "Matricea de confuzie – CNN (litere)",
                 os.path.join(OUT, "fig3_confuzie_litere.png"))


def metrics(y_true, y_pred):
    return (accuracy_score(y_true, y_pred) * 100,
            precision_score(y_true, y_pred, average="macro", zero_division=0) * 100,
            recall_score(y_true, y_pred, average="macro", zero_division=0) * 100)


m_words = metrics(w_y_test, w_pred)
m_letters = metrics(l_y_test, l_pred)

# Figura 4: indicatori
fig, ax = plt.subplots(figsize=(7, 3.8))
x = np.arange(2)
for k, (name, color) in enumerate((("Acuratețe", BAR), ("Precizie", BAR2),
                                   ("Recall (rata de recunoaștere)", BAR3))):
    vals = [m_words[k], m_letters[k]]
    bars = ax.bar(x + (k - 1) * 0.26, vals, 0.24, label=name, color=color)
    ax.bar_label(bars, fmt="%.1f", fontsize=9)
ax.set_xticks(x, ["LSTM – cuvinte", "CNN – litere"])
ax.set_ylabel("%")
ax.set_ylim(0, 112)
ax.legend(loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.32))
ax.set_title("Indicatori de performanță pe setul de test")
fig.savefig(os.path.join(OUT, "fig4_indicatori.png"))
plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Timpul de răspuns pe etape
# ---------------------------------------------------------------------------
def bench(fn, n):
    for _ in range(5):
        fn()
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t))


frames = []
cap = cv2.VideoCapture(0)
for _ in range(60):
    ok, fr = cap.read()
    if ok:
        frames.append(cv2.cvtColor(cv2.flip(fr, 1), cv2.COLOR_BGR2RGB))
cap.release()
source = "camera" if frames else "imagine goala (camera indisponibila)"
if not frames:
    frames = [np.zeros((480, 640, 3), np.uint8)]

hands = mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
it = iter(range(10 ** 9))
t_mp = bench(lambda: hands.process(frames[next(it) % len(frames)]), 100)
lstm_fn = tf.function(lambda a: lstm(a, training=False), reduce_retracing=True)
cnn_fn = tf.function(lambda a: cnn(a, training=False), reduce_retracing=True)
xs = tf.constant(w_X_test[:1])
xl = tf.constant(l_X_test[:1])
t_lstm = bench(lambda: lstm_fn(xs).numpy(), 200)
t_cnn = bench(lambda: cnn_fn(xl).numpy(), 200)

fig, ax = plt.subplots(figsize=(7, 3))
names = ["MediaPipe Hands\n(puncte mână)", "CNN\n(o literă)", "LSTM\n(un cuvânt)",
         "Total cadru\n(cuvinte)"]
vals = [t_mp, t_cnn, t_lstm, t_mp + t_lstm]
bars = ax.barh(names, vals, color=[BAR2, BAR2, BAR2, BAR])
ax.bar_label(bars, fmt="%.1f ms", padding=4, fontsize=10)
ax.invert_yaxis()
ax.set_xlabel("Timp per cadru (ms, mediana)")
ax.set_xlim(0, max(max(vals) * 1.3, 40))
ax.axvline(33.3, color="#999999", linestyle="--", linewidth=1)
ax.text(33.3, -0.55, " limita pentru 30 cadre/s", color="#666666", fontsize=9,
        va="bottom")
ax.set_title("Timpul de răspuns pe etape")
fig.savefig(os.path.join(OUT, "fig5_timp_raspuns.png"))
plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Tabelul de rezultate
# ---------------------------------------------------------------------------
text = f"""REZULTATE PENTRU RAPORT
=======================

Dataset
  Cuvinte (LSTM): {len(w_y_all)} secvente, {len(w_labels)} clase: {', '.join(w_labels)}
  Litere  (CNN):  {sum(l_counts.values())} exemple, {len(l_labels)} clase: {' '.join(l_labels)}

Indicatori pe setul de test        Acuratete  Precizie  Recall
  LSTM - cuvinte ({len(w_y_test)} ex.)            {m_words[0]:6.2f}%  {m_words[1]:6.2f}%  {m_words[2]:6.2f}%
  CNN  - litere  ({len(l_y_test)} ex.)           {m_letters[0]:6.2f}%  {m_letters[1]:6.2f}%  {m_letters[2]:6.2f}%

Timp de raspuns (mediana, masurat pe: {source})
  MediaPipe Hands:     {t_mp:6.2f} ms
  CNN (o litera):      {t_cnn:6.2f} ms
  LSTM (un cuvant):    {t_lstm:6.2f} ms
  Total per cadru:     {t_mp + t_lstm:6.2f} ms  (~{1000 / (t_mp + t_lstm):.0f} cadre/s posibile)

Observatie: testul LSTM foloseste exemple din aceeasi sesiune de inregistrare
(scor optimist); testul CNN foloseste ultimele 20% din fiecare litera.
"""
with open(os.path.join("results", "rezultate_raport.txt"), "w", encoding="utf-8") as f:
    f.write(text)
print(text)
print(f"Grafice salvate in {OUT}")
