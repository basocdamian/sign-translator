"""Rularea modelelor CNN și LSTM cu NumPy, FĂRĂ TensorFlow.

De ce: TensorFlow are nevoie de 20–50 de secunde doar ca să se încarce, iar
aplicația îl folosea doar pentru câteva înmulțiri de matrice. Rețelele noastre
sunt mici, așa că aceleași calcule se pot face direct cu NumPy, care se încarcă
într-o secundă.

Cum funcționează:
1. După antrenare (cu TensorFlow), ponderile modelului se salvează într-un
   fișier .npz (funcția export_keras).
2. Aplicația încarcă fișierul .npz și face exact aceleași calcule ca Keras:
   - CNN:  Conv1D -> Conv1D -> Flatten -> Dense -> Dense(softmax)
   - LSTM: LSTM -> LSTM -> Dense -> Dense(softmax)
   (Dropout nu contează la utilizare: e activ doar la antrenare.)

Verificare: venv\\Scripts\\python.exe src\\gesture\\numpy_models.py
            (exportă modelele și compară rezultatele NumPy cu cele Keras)
"""
import numpy as np


# ------------------------------------------------------------- export (cu TF)
def export_keras(model, path):
    """Salvează ponderile unui model Keras într-un fișier .npz."""
    arrays, kinds = {}, []
    for i, layer in enumerate(model.layers):
        name = layer.__class__.__name__
        weights = layer.get_weights()
        if not weights:
            continue                        # Dropout, Flatten, Input: fără ponderi
        kinds.append(name)
        for j, w in enumerate(weights):
            arrays[f"l{len(kinds) - 1}_{j}"] = w
        if name == "Dense":
            act = layer.get_config()["activation"]
            arrays[f"l{len(kinds) - 1}_act"] = np.array(act)
        if name == "LSTM":
            seq = layer.get_config()["return_sequences"]
            arrays[f"l{len(kinds) - 1}_seq"] = np.array(seq)
    arrays["kinds"] = np.array(kinds)
    np.savez(path, **arrays)


# ------------------------------------------------------------- funcții de bază
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def relu(x):
    return np.maximum(x, 0.0)


ACTIVATIONS = {"relu": relu, "softmax": softmax, "linear": lambda x: x}


def conv1d_same(x, kernel, bias):
    """x: (pași, canale_in); kernel: (K, canale_in, canale_out). Padding 'same'."""
    k = kernel.shape[0]
    pad = (k - 1) // 2
    xp = np.pad(x, ((pad, k - 1 - pad), (0, 0)))
    steps = x.shape[0]
    # fiecare poziție vede k puncte vecine: (pași, K, canale_in)
    windows = np.stack([xp[i:i + steps] for i in range(k)], axis=1)
    return relu(np.einsum("tkc,kco->to", windows, kernel) + bias)


def lstm(x, kernel, recurrent, bias, return_sequences):
    """x: (pași, intrări). Ordinea porților în Keras: i, f, c, o."""
    units = recurrent.shape[0]
    h = np.zeros(units, dtype=np.float32)
    c = np.zeros(units, dtype=np.float32)
    xw = x @ kernel + bias                  # partea de intrare, calculată o dată
    outputs = np.empty((x.shape[0], units), dtype=np.float32)
    u2, u3 = 2 * units, 3 * units
    for t in range(x.shape[0]):
        z = xw[t] + np.dot(h, recurrent)
        s = 1.0 / (1.0 + np.exp(-z))        # sigmoida pentru toate porțile odată
        c = s[units:u2] * c + s[:units] * np.tanh(z[u2:u3])
        h = s[u3:] * np.tanh(c)
        outputs[t] = h
    return outputs if return_sequences else h


# ------------------------------------------------------------- modelul
class NumpyModel:
    """Încarcă un model exportat cu export_keras și calculează predicția."""

    def __init__(self, path):
        data = np.load(path)
        self.layers = []
        for n, kind in enumerate(data["kinds"]):
            w = [data[f"l{n}_{j}"].astype(np.float32) for j in range(3) if f"l{n}_{j}" in data]
            extra = {}
            if kind == "Dense":
                extra["act"] = str(data[f"l{n}_act"])
            if kind == "LSTM":
                extra["seq"] = bool(data[f"l{n}_seq"])
            self.layers.append((str(kind), w, extra))

    def predict_one(self, x):
        """x: un singur exemplu, ex. (21, 3) pentru litere sau (30, 132) pentru cuvinte.
        Întoarce vectorul de probabilități."""
        x = np.asarray(x, dtype=np.float32)
        flat = False
        for kind, w, extra in self.layers:
            if kind == "Conv1D":
                x = conv1d_same(x, w[0], w[1])
            elif kind == "LSTM":
                x = lstm(x, w[0], w[1], w[2], extra["seq"])
            elif kind == "Dense":
                if not flat:
                    x = x.reshape(-1)       # Flatten (dacă mai e nevoie)
                    flat = True
                x = ACTIVATIONS[extra["act"]](x @ w[0] + w[1])
        return x


# ------------------------------------------------------------- verificare
if __name__ == "__main__":
    import os
    import time
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    from tensorflow import keras

    rng = np.random.default_rng(0)
    for keras_path, npz_path, shape in (
        ("models/letters_cnn.keras", "models/letters_cnn.npz", (21, 3)),
        ("models/gesture_lstm.keras", "models/gesture_lstm.npz", (30, 132)),
    ):
        km = keras.models.load_model(keras_path)
        export_keras(km, npz_path)
        nm = NumpyModel(npz_path)
        x = rng.normal(0, 0.5, (20,) + shape).astype(np.float32)
        ref = km.predict(x, verbose=0)
        mine = np.stack([nm.predict_one(e) for e in x])
        t = time.perf_counter()
        for e in x:
            nm.predict_one(e)
        ms = (time.perf_counter() - t) / len(x) * 1000
        print(f"{npz_path}: diferenta maxima fata de Keras = {np.abs(ref - mine).max():.2e}, "
              f"aceeasi clasa: {np.mean(ref.argmax(1) == mine.argmax(1)) * 100:.0f}%, "
              f"timp NumPy: {ms:.2f} ms")
