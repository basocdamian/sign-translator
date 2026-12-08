import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

# 1. Citim toate fișierele CSV din data/raw
X, y, labels = [], [], []
for path in sorted(glob.glob("data/raw/*.csv")):
    label = os.path.splitext(os.path.basename(path))[0]
    data = pd.read_csv(path, header=None).values.astype("float32")
    labels.append(label)
    X.append(data)
    y.extend([len(labels) - 1] * len(data))
    print(f"{label}: {len(data)} exemple")

X = np.concatenate(X).reshape(-1, 21, 3)  # (exemple, 21 puncte, 3 coordonate)
y = np.array(y)

# 2. Împărțim: 80% antrenare, 20% testare
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Modelul CNN
model = keras.Sequential([
    layers.Input(shape=(21, 3)),
    layers.Conv1D(32, 3, activation="relu", padding="same"),
    layers.Conv1D(64, 3, activation="relu", padding="same"),
    layers.Flatten(),
    layers.Dropout(0.3),
    layers.Dense(64, activation="relu"),
    layers.Dense(len(labels), activation="softmax"),
])
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

# 4. Antrenare
model.fit(X_train, y_train, epochs=30, batch_size=32, validation_split=0.1)

# 5. Evaluare pe datele de test (neîntâlnite la antrenare)
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nAcuratete pe test: {acc * 100:.1f}%")

pred = np.argmax(model.predict(X_test), axis=1)
print("\nRaport pe gesturi:")
print(classification_report(y_test, pred, target_names=labels))
print("Matricea de confuzie:")
print(confusion_matrix(y_test, pred))

# 6. Salvăm modelul și lista de gesturi
os.makedirs("models", exist_ok=True)
model.save("models/gesture_cnn.keras")
with open("models/labels.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(labels))
print("\nModel salvat in models/gesture_cnn.keras")