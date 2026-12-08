"""Evaluarea modelului static (CNN) deja antrenat.

Ce face:
1. Citește datele din data/raw și le împarte EXACT ca train_static.py
   (aceeași împărțire 80/20, random_state=42), ca să testăm doar pe
   exemplele pe care modelul NU le-a văzut la antrenare.
2. Calculează acuratețea, precizia, recall-ul (rata de recunoaștere) și F1.
3. Afișează matricea de confuzie (ce gest e confundat cu care).
4. Măsoară timpul de răspuns al modelului pentru un singur cadru.
5. Salvează rezultatele în folderul results/ (pentru raport).

Rulare (din folderul sign-translator):
    python src\\gesture\\evaluate.py
"""
import glob
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from tensorflow import keras

# 1. Modelul și lista de gesturi salvate de train_static.py
model = keras.models.load_model("models/gesture_cnn.keras")
with open("models/labels.txt", encoding="utf-8") as f:
    labels = f.read().splitlines()

# 2. Datele, citite în aceeași ordine ca la antrenare
X, y = [], []
for path in sorted(glob.glob("data/raw/*.csv")):
    label = os.path.splitext(os.path.basename(path))[0]
    data = pd.read_csv(path, header=None).values.astype("float32")
    X.append(data)
    y.extend([labels.index(label)] * len(data))
X = np.concatenate(X).reshape(-1, 21, 3)
y = np.array(y)

_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Indicatorii de calitate
pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
acc = accuracy_score(y_test, pred)
prec = precision_score(y_test, pred, average="macro")
rec = recall_score(y_test, pred, average="macro")
report = classification_report(y_test, pred, target_names=labels, digits=3)
cm = confusion_matrix(y_test, pred)

# 4. Timpul de răspuns: câte milisecunde durează o predicție pe un cadru
#    (exact cum se face în live_recognition.py)
sample = X_test[:1]
for _ in range(10):                 # încălzire: primele apeluri sunt mai lente
    model(sample, training=False)
times = []
for i in range(200):
    x = X_test[i % len(X_test)].reshape(1, 21, 3)
    t0 = time.perf_counter()
    model(x, training=False)
    times.append((time.perf_counter() - t0) * 1000)
t_mean, t_max = np.mean(times), np.max(times)

# 5. Afișare + salvare
cm_table = pd.DataFrame(cm, index=[f"real:{l}" for l in labels],
                        columns=[f"prezis:{l}" for l in labels])
text = (
    f"Exemple de test: {len(y_test)} (din {len(y)} in total)\n\n"
    f"Acuratete:          {acc * 100:.2f}%\n"
    f"Precizie (medie):   {prec * 100:.2f}%\n"
    f"Recall (medie):     {rec * 100:.2f}%\n"
    f"Timp de raspuns:    {t_mean:.2f} ms medie, {t_max:.2f} ms maxim\n\n"
    f"Raport pe gesturi:\n{report}\n"
    f"Matricea de confuzie (randuri = gestul real, coloane = gestul prezis):\n"
    f"{cm_table.to_string()}\n"
)
print(text)

os.makedirs("results", exist_ok=True)
with open("results/evaluare_cnn.txt", "w", encoding="utf-8") as f:
    f.write(text)
cm_table.to_csv("results/matrice_confuzie_cnn.csv")
print("Rezultate salvate in results/evaluare_cnn.txt si results/matrice_confuzie_cnn.csv")
