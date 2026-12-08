"""Antrenarea modelului LSTM pentru semnele CU MIȘCARE (cuvinte).

Ce face:
1. Citește exemplele din data/sequences/<CUVANT>/*.npy (fiecare = 30 cadre x 132 numere).
2. Le împarte: 80% pentru antrenare, 20% pentru testare.
3. Antrenează rețeaua LSTM. LSTM "citește" cadrele unul după altul și ține minte
   ce a văzut înainte, de aceea înțelege mișcarea (nu doar o poză).
4. Afișează rezultatele pe test și le salvează în results/evaluare_lstm.txt.
5. Salvează modelul în models/gesture_lstm.keras și lista de cuvinte
   în models/labels_lstm.txt.

Rulare (din folderul sign-translator):
    venv\\Scripts\\python.exe src\\gesture\\train_lstm.py
"""
import glob
import os

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

AUGMENT_COPIES = 4    # câte variante modificate creăm din fiecare exemplu
rng = np.random.default_rng(42)


def augment(seq):
    """Creează o variantă ușor modificată a unui exemplu (30 x 132), ca și cum
    semnul ar fi fost făcut de altcineva sau în alt loc:
    - mâna puțin mai sus/jos/stânga/dreapta în imagine;
    - forma mâinii cu mici abateri (zgomot);
    - semnul puțin mai rapid sau mai lent.
    Mâinile care lipsesc (zerouri) rămân zerouri."""
    seq = seq.copy()
    for start in (0, 66):                       # mâna stângă, apoi dreapta
        hand = seq[:, start:start + 66]
        present = np.any(hand != 0, axis=1)     # cadrele în care mâna se vede
        if not present.any():
            continue
        shift = rng.uniform(-0.06, 0.06, size=2)
        hand[present, 63:65] += shift                               # poziția
        hand[present, :63] += rng.normal(0, 0.02, (present.sum(), 63))  # forma
        hand[present, :63] *= rng.uniform(0.9, 1.1)                 # mărimea
    # viteza: luăm cadrele "întinse" sau "strânse" în timp
    speed = rng.uniform(0.8, 1.2)
    idx = np.clip(np.round(np.arange(len(seq)) * speed), 0, len(seq) - 1).astype(int)
    return seq[idx]


# 1. Citim datele: fiecare subfolder din data/sequences = un cuvânt
#    (folderele goale, ex. un cuvânt sărit la înregistrare, sunt ignorate)
labels = sorted(d for d in os.listdir("data/sequences")
                if glob.glob(os.path.join("data/sequences", d, "*.npy")))
X, y = [], []
for i, label in enumerate(labels):
    files = glob.glob(os.path.join("data/sequences", label, "*.npy"))
    for f in files:
        X.append(np.load(f))
        y.append(i)
    print(f"{label}: {len(files)} exemple")

X = np.array(X, dtype="float32")   # (exemple, 30 cadre, 132 numere)
y = np.array(y)
seq_len, n_features = X.shape[1], X.shape[2]

# 2. Împărțim: 80% antrenare, 20% testare
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# augmentare DOAR pe datele de antrenare (testul rămâne cu exemple reale)
X_aug = [augment(s) for s in X_train for _ in range(AUGMENT_COPIES)]
y_aug = [lbl for lbl in y_train for _ in range(AUGMENT_COPIES)]
X_train = np.concatenate([X_train, np.array(X_aug, dtype="float32")])
y_train = np.concatenate([y_train, np.array(y_aug)])
order = rng.permutation(len(y_train))   # amestecăm (validarea ia ultimele 15%)
X_train, y_train = X_train[order], y_train[order]
print(f"Antrenare: {len(y_train)} exemple (cu augmentare), test: {len(y_test)}")

# 3. Modelul LSTM
model = keras.Sequential([
    layers.Input(shape=(seq_len, n_features)),
    layers.LSTM(64, return_sequences=True),  # primul strat: citește tot filmulețul
    layers.LSTM(64),                          # al doilea: rezumă mișcarea
    layers.Dropout(0.3),                      # „uită” aleator, ca să nu tocească
    layers.Dense(32, activation="relu"),
    layers.Dense(len(labels), activation="softmax"),  # probabilitate per cuvânt
])
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

# 4. Antrenare. EarlyStopping oprește antrenarea când nu mai învață nimic nou
#    și păstrează cea mai bună variantă a modelului.
stop = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=20, restore_best_weights=True
)
model.fit(X_train, y_train, epochs=200, batch_size=32,
          validation_split=0.15, shuffle=True, callbacks=[stop], verbose=2)

# 5. Evaluare pe datele de test (neîntâlnite la antrenare)
pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
acc = float(np.mean(pred == y_test))
report = classification_report(y_test, pred, labels=range(len(labels)),
                               target_names=labels, digits=3, zero_division=0)
cm = confusion_matrix(y_test, pred, labels=range(len(labels)))
text = (
    f"Exemple: {len(y)} in total, {len(y_test)} pentru test\n"
    f"Acuratete pe test: {acc * 100:.2f}%\n\n"
    f"Raport pe cuvinte:\n{report}\n"
    f"Matricea de confuzie (randuri = real, coloane = prezis), ordinea: {labels}\n"
    f"{cm}\n"
)
print("\n" + text)

# 6. Salvăm modelul, lista de cuvinte și rezultatele
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)
model.save("models/gesture_lstm.keras")
# aceleași ponderi și pentru aplicație, care rulează modelul cu NumPy (fără TensorFlow)
from numpy_models import export_keras  # noqa: E402
export_keras(model, "models/gesture_lstm.npz")
with open("models/labels_lstm.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(labels))
with open("results/evaluare_lstm.txt", "w", encoding="utf-8") as f:
    f.write(text)
print("Model salvat in models/gesture_lstm.keras")
