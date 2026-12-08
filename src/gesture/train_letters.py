"""Antrenarea CNN-ului pe literele ASL (semne statice).

Aceeași arhitectură CNN ca în train_static.py (care rămâne pentru gesturile
de test), dar pe datele din data/letters/<SESIUNE>/<LITERA>.csv.

Două lucruri în plus față de train_static.py:
1. Testare mai cinstită: din fiecare literă, ULTIMELE 20% exemple (în ordinea
   înregistrării) merg la test. Cadrele vecine seamănă foarte mult, așa că o
   împărțire la întâmplare ar da un scor prea bun.
   Dacă există mai multe sesiuni, se poate testa pe o sesiune întreagă:
       venv\\Scripts\\python.exe src\\gesture\\train_letters.py --test-session sesiune2
2. Augmentare: din fiecare exemplu de antrenare facem variante ușor rotite,
   mărite/micșorate și cu mic zgomot (mâna nu e niciodată ținută identic).

Rezultate: models/letters_cnn.keras, models/labels_letters.txt,
           results/evaluare_litere.txt

Rulare (din folderul sign-translator):
    venv\\Scripts\\python.exe src\\gesture\\train_letters.py
"""
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_score, recall_score)
from tensorflow import keras
from tensorflow.keras import layers

AUGMENT_COPIES = 3
rng = np.random.default_rng(42)

test_session = None
if "--test-session" in sys.argv:
    test_session = sys.argv[sys.argv.index("--test-session") + 1].lower()


def augment(x):
    """x = (21, 3). Rotire mică în planul imaginii, mărime și zgomot."""
    angle = np.radians(rng.uniform(-15, 15))
    c, s = np.cos(angle), np.sin(angle)
    x = x.copy()
    x[:, :2] = x[:, :2] @ np.array([[c, -s], [s, c]])   # rotim în jurul încheieturii
    x *= rng.uniform(0.92, 1.08)
    x += rng.normal(0, 0.015, x.shape)
    return x


# 1. Citim datele
files = sorted(glob.glob("data/letters/*/*.csv"))
labels = sorted({os.path.splitext(os.path.basename(f))[0] for f in files})
X_train, y_train, X_test, y_test = [], [], [], []
for f in files:
    session = os.path.basename(os.path.dirname(f))
    label = labels.index(os.path.splitext(os.path.basename(f))[0])
    data = pd.read_csv(f, header=None).values.astype("float32").reshape(-1, 21, 3)
    if test_session:                      # o sesiune întreagă pentru test
        dest = (X_test, y_test) if session == test_session else (X_train, y_train)
        dest[0].extend(data)
        dest[1].extend([label] * len(data))
    else:                                 # ultimele 20% din fiecare fișier -> test
        cut = int(len(data) * 0.8)
        X_train.extend(data[:cut])
        y_train.extend([label] * cut)
        X_test.extend(data[cut:])
        y_test.extend([label] * (len(data) - cut))

X_train, y_train = np.array(X_train), np.array(y_train)
X_test, y_test = np.array(X_test), np.array(y_test)
print(f"Litere: {' '.join(labels)}")
print(f"Antrenare: {len(y_train)} exemple reale, test: {len(y_test)}")

# 2. Augmentare (doar antrenarea)
X_aug = np.array([augment(x) for x in X_train for _ in range(AUGMENT_COPIES)])
y_aug = np.repeat(y_train, AUGMENT_COPIES)
X_train = np.concatenate([X_train, X_aug]).astype("float32")
y_train = np.concatenate([y_train, y_aug])
order = rng.permutation(len(y_train))
X_train, y_train = X_train[order], y_train[order]

# 3. Modelul CNN (ca în train_static.py)
model = keras.Sequential([
    layers.Input(shape=(21, 3)),
    layers.Conv1D(32, 3, activation="relu", padding="same"),
    layers.Conv1D(64, 3, activation="relu", padding="same"),
    layers.Flatten(),
    layers.Dropout(0.3),
    layers.Dense(64, activation="relu"),
    layers.Dense(len(labels), activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=8,
                                     restore_best_weights=True)
model.fit(X_train, y_train, epochs=60, batch_size=32, validation_split=0.1,
          callbacks=[stop], verbose=2)

# 4. Evaluare
pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
acc = accuracy_score(y_test, pred)
prec = precision_score(y_test, pred, average="macro", zero_division=0)
rec = recall_score(y_test, pred, average="macro", zero_division=0)
times = []
for i in range(100):
    t0 = time.perf_counter()
    model(X_test[i % len(X_test)][None], training=False)
    times.append((time.perf_counter() - t0) * 1000)
cm = pd.DataFrame(confusion_matrix(y_test, pred, labels=range(len(labels))),
                  index=labels, columns=labels)
text = (
    f"Test: {'sesiunea ' + test_session if test_session else 'ultimele 20% din fiecare litera'}\n"
    f"Exemple test: {len(y_test)}\n\n"
    f"Acuratete:         {acc * 100:.2f}%\n"
    f"Precizie (medie):  {prec * 100:.2f}%\n"
    f"Recall (medie):    {rec * 100:.2f}%\n"
    f"Timp de raspuns:   {np.median(times):.2f} ms (mediana)\n\n"
    f"{classification_report(y_test, pred, labels=range(len(labels)), target_names=labels, digits=3, zero_division=0)}\n"
    f"Matricea de confuzie (randuri = real, coloane = prezis):\n{cm.to_string()}\n"
)
print("\n" + text)

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)
model.save("models/letters_cnn.keras")
# aceleași ponderi și pentru aplicație, care rulează modelul cu NumPy (fără TensorFlow)
from numpy_models import export_keras  # noqa: E402
export_keras(model, "models/letters_cnn.npz")
with open("models/labels_letters.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(labels))
with open("results/evaluare_litere.txt", "w", encoding="utf-8") as f:
    f.write(text)
print("Model salvat in models/letters_cnn.keras")
