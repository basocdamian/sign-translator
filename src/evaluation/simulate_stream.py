"""Evaluarea recunoașterii CONTINUE (ca în aplicație), fără cameră.

Testele obișnuite verifică fiecare semn separat. În aplicație însă semnele vin
unul după altul, cu pauze, iar programul trebuie să decidă singur când a fost
un cuvânt. Aici simulăm exact asta:
- luăm semne ale celor 3 persoane din setul Kaggle păstrate pentru test
  (modelul nu le-a văzut niciodată);
- le punem într-un șir, cu pauze între ele (mâna nemișcată sau coborâtă);
- trecem cadrele prin WordRecognizer.step, ca de la o cameră de 10 cadre/s;
- comparăm cuvintele găsite cu cele adevărate (distanța de editare):
  corecte, înlocuite (greșite), ratate și în plus (false).

Rulare (din folderul sign-translator):
    venv\\Scripts\\python.exe src\\evaluation\\simulate_stream.py
"""
import glob
import os
import sys

sys.modules["tensorflow"] = None
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "gesture")]
import numpy as np  # noqa: E402
import word_recognizer as wr  # noqa: E402

TEST_PEOPLE = {55372, 61333, 62590}       # aceleași ca în train_combined.py
CAMERA_FPS = 10.0                          # ca pe laptopul de test
SRC_FPS = 30.0
rng = np.random.default_rng(7)

# semnele de test
signs = []
for f in sorted(glob.glob("data/external/kaggle/*.npz")):
    lab = os.path.splitext(os.path.basename(f))[0]
    d = np.load(f)
    seqs = np.split(d["data"], np.cumsum(d["lengths"])[:-1])
    signs += [(lab, s) for s, p in zip(seqs, d["participants"]) if int(p) in TEST_PEOPLE]


def pause(prev_frame, seconds):
    """Pauză între semne: mâna stă (cu tremur mic) sau e coborâtă."""
    n = int(seconds * SRC_FPS)
    if prev_frame is None or rng.random() < 0.5:
        return np.zeros((n, 132), np.float32)
    w = np.repeat(prev_frame[None], n, axis=0)
    mask = w != 0
    return (w + rng.normal(0, 0.004, w.shape) * mask).astype(np.float32)


def make_stream(n_signs):
    frames, truth = [pause(None, 1.8)], []
    last = None
    for _ in range(n_signs):
        lab, s = signs[rng.integers(len(signs))]
        frames += [s, pause(s[-1], rng.uniform(0.6, 1.3))]
        truth.append(lab)
        last = s[-1]
    frames.append(pause(last, 2.0))
    return np.concatenate(frames), truth


def edit_ops(truth, found):
    """Distanța de editare: câte înlocuiri, ștergeri (ratate) și inserări (false)."""
    n, m = len(truth), len(found)
    d = np.zeros((n + 1, m + 1), int)
    d[:, 0], d[0, :] = range(n + 1), range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1,
                          d[i - 1, j - 1] + (truth[i - 1] != found[j - 1]))
    i, j, S, D, I = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (truth[i - 1] != found[j - 1]):
            S += truth[i - 1] != found[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            D, i = D + 1, i - 1
        else:
            I, j = I + 1, j - 1
    return S, D, I


def run(streams, rec):
    tot = S = D = I = 0
    for frames, truth in streams:
        rec.reset()
        found = []
        t_cam = np.arange(0, len(frames) / SRC_FPS, 1 / CAMERA_FPS)
        for t in t_cam:
            info = rec.step(frames[min(int(t * SRC_FPS), len(frames) - 1)], t)
            if info["new_word"]:
                found.append(info["new_word"])
        s, d, i = edit_ops(truth, found)
        tot, S, D, I = tot + len(truth), S + s, D + d, I + i
    return tot, S, D, I


if __name__ == "__main__":
    streams = [make_stream(6) for _ in range(60)]
    rec = wr.WordRecognizer()
    configs = [
        # nume, netezire (s), min. predicții, prag, decizie la sfârșitul semnului
        ("vechi: 2 predicții la rând, prag 85%", 0.0, 3, 0.85, False),
        ("sfârșit semn (max), prag 85%", 0.0, 3, 0.85, True),
    ]
    variants = [(0.15, 0.25)]          # alese dintre (0,08 / 0,15 / 0,25) x (0,15 / 0,25 s)
    lines = []
    print(f"{len(streams)} șiruri x 6 semne, {len(signs)} semne de test (persoane noi), "
          f"camera {CAMERA_FPS:.0f} cadre/s\n")
    def show(name):
        tot, s, d, i = run(streams, rec)
        line = (f"{name:<44} corecte {100 * (tot - s - d) / tot:5.1f}% | greșite {100 * s / tot:4.1f}% | "
                f"ratate {100 * d / tot:4.1f}% | în plus {100 * i / tot:4.1f}% | "
                f"total erori {100 * (s + d + i) / tot:4.1f}%")
        print(line)
        lines.append(line)

    for name, smooth, min_pred, conf, end in configs:
        wr.SMOOTH_SEC, wr.MIN_PREDICTIONS, wr.CONFIDENCE_MIN = smooth, min_pred, conf
        wr.END_OF_SIGN = end
        if not end:
            show(name)
            continue
        for act, still in variants:
            wr.ACTIVITY_MIN, wr.END_STILL_SEC = act, still
            show(f"{name}, mișcare>{act}, oprire {still}s")
    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "evaluare_flux_continuu.txt"), "w", encoding="utf-8") as f:
        f.write(f"Recunoaștere în flux continuu: {len(streams)} șiruri x 6 semne, persoane "
                f"nevăzute la antrenare, cameră {CAMERA_FPS:.0f} cadre/s\n\n" + "\n".join(lines) + "\n")
