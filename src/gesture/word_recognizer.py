"""Recunoașterea cuvintelor (LSTM) ca o "piesă" refolosibilă pentru aplicație.

Face exact ce face live_words.py, dar fără fereastră proprie:
primește un cadru de la cameră și întoarce ce a recunoscut.
live_words.py rămâne neschimbat, ca demo separat.

În plus are PREPROCESAREA imaginii (obiectiv din propunere):
corecția luminii cu CLAHE, care face mâna mai vizibilă la lumină slabă
sau inegală, înainte ca MediaPipe să caute punctele mâinii.

Folosire:
    rec = WordRecognizer()
    frame, info = rec.process(frame)   # info["new_word"] = cuvânt nou sau None
"""
import os
import time
from collections import deque

# calculele pe matrice mici sunt mai rapide pe un singur fir de execuție
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import cv2                                  # noqa: E402
import mediapipe as mp                      # noqa: E402
import numpy as np                          # noqa: E402

from numpy_models import NumpyModel         # noqa: E402  (fără TensorFlow)

SEQ_LEN = 30
# Datele au fost înregistrate cu ~18,7 cadre/s, deci 30 de cadre = ~1,6 s.
# Fereastra se măsoară în SECUNDE, nu în cadre: dacă aplicația merge mai încet
# (ex. 10 cadre/s), luăm tot ultimele 1,6 s și le „reeșantionăm” la 30 de cadre.
# Altfel, la 10 cadre/s, 30 de cadre ar acoperi 3 s și semnele ar trebui făcute
# de două ori mai lent decât la înregistrare.
WINDOW_SEC = 1.6
CONFIDENCE_MIN = 0.85  # cât de sigur trebuie să fie modelul (85%; cu 24 de cuvinte)
STABLE_FRAMES = 2      # câte predicții la rând trebuie să fie sigur
REPEAT_GAP = 1.2       # același cuvânt se poate repeta după 1,2 secunde
KEEP_AFTER_WORD = 0.35 # după un cuvânt păstrăm doar ultimele 0,35 s din fereastră
# Netezirea deciziei: media probabilităților din ultimele SMOOTH_SEC secunde
# (0 = varianta veche: 2 predicții sigure la rând). Valorile au fost alese prin
# simulare pe înregistrări (vezi raportul / evaluarea recunoașterii continue).
SMOOTH_SEC = 0.0
MIN_PREDICTIONS = 3
# Decizia la SFÂRȘITUL semnului: cât timp mâna se mișcă, doar urmărim; când
# se oprește (sau dispare) cel puțin END_STILL_SEC, fereastra conține tot
# semnul și abia atunci alegem cuvântul. Așa nu mai decidem la jumătatea
# semnului, când modelul a văzut doar o parte din el.
# Ales prin simulare (src/evaluation/simulate_stream.py): erorile totale scad de
# la 50,3% la 40,6%, iar cuvintele false (în plus) de la 16,7% la 1,7%.
END_OF_SIGN = True
END_STILL_SEC = 0.25
ACTIVITY_MIN = 0.15     # „mâna se mișcă”: încheietura + forma, pe secundă
MAX_SIGN_SEC = 2.5      # dacă mâna nu se oprește deloc, decidem oricum
# Ce predicție folosim la sfârșitul semnului:
#  "current" = doar cea din momentul opririi;
#  "max"     = cuvântul cel mai sigur din tot timpul semnului.
END_POOL = "max"
# Un cuvânt are mișcare. Dacă în fereastră mâna stă (aproape) pe loc, nu e un
# semn: nici nu mai întrebăm modelul. Pragul a fost măsurat pe înregistrări:
# 99% din semnele reale au mișcarea >= 0,97; mâna ținută pe loc are mult mai puțin.
MOTION_MIN = 0.5
# Modul Învăț semnele: știm ce semn trebuie făcut, deci îl acceptăm dacă modelul
# îi dă cel puțin 25% în timpul semnului (în conversație pragul rămâne 85%).
# Testat pe persoane noi: WHY 13 -> 15 din 30, GO 14 -> 19 din 30, iar un semn
# greșit (WATER în loc de WHY) n-a fost acceptat niciodată (0 din 30).
TARGET_MIN = 0.25
# Propuneri „Ai vrut să spui?”: cuvintele care au avut cel puțin 15% în timpul
# unui semn neacceptat (cel mult 3, ordonate după probabilitate).
CANDIDATE_MIN = 0.15


def window_motion(w):
    """Cât se mișcă mâinile într-o fereastră (30 x 132): drumul parcurs de
    încheieturi + cât se schimbă forma mâinii, însumate pe toată fereastra."""
    total = 0.0
    for s in (0, 66):
        h = w[:, s:s + 66]
        pres = np.any(h != 0, axis=1)
        both = pres[1:] & pres[:-1]
        if both.any():
            d = np.diff(h, axis=0)[both]
            total += np.linalg.norm(d[:, 63:65], axis=1).sum() * 10 + np.abs(d[:, :63]).mean(axis=1).sum()
    return total


# Exact aceleași funcții ca în collect_sequences.py
def hand_features(hand_landmarks):
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
    wrist = pts[0].copy()
    shape = pts - pts[0]
    scale = np.max(np.linalg.norm(shape[:, :2], axis=1))
    if scale > 0:
        shape = shape / scale
    return np.concatenate([shape.flatten(), wrist])


def frame_features(result):
    left = np.zeros(66)
    right = np.zeros(66)
    if result.multi_hand_landmarks:
        for hand, info in zip(result.multi_hand_landmarks,
                              result.multi_handedness):
            if info.classification[0].label == "Left":
                left = hand_features(hand)
            else:
                right = hand_features(hand)
    return np.concatenate([left, right]).astype("float32")


def hand_points(result, frame):
    """Punctele fiecărei mâini detectate, în pixeli ai imaginii (listă de 21 x 2)."""
    h, w = frame.shape[:2]
    return [np.array([[lm.x * w, lm.y * h] for lm in hand.landmark], dtype=np.float32)
            for hand in (result.multi_hand_landmarks or [])]


def only_hands(frame, hands, margin=1.25, bg=(20, 16, 12)):
    """Confidențialitate: păstrează din imagine DOAR mâinile; fața și fundalul
    devin un fundal închis uniform. Pentru fiecare mână, conturul punctelor
    (învelitoarea convexă) e mărit în jurul centrului, ca să cuprindă toată
    palma și degetele, apoi marginea e estompată ca să nu fie tăiată brusc."""
    h, w = frame.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for pts in hands:
        c = pts.mean(axis=0)
        big = c + (pts - c) * margin
        size = float(np.ptp(pts, axis=0).max())
        hull = cv2.convexHull(big.astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 255)
        cv2.circle(mask, tuple(int(v) for v in pts[0]), int(size * 0.22), 255, -1)  # încheietura
    if not hands:
        return np.full_like(frame, bg)
    # margine estompată doar câțiva pixeli: un contur curat, fără „halou” luminos
    mask = cv2.GaussianBlur(mask, (0, 0), 2.5).astype(np.float32)[..., None] / 255.0
    back = np.empty_like(frame)
    back[:] = bg
    return (frame * mask + back * (1 - mask)).astype(np.uint8)


def improve_lighting(frame):
    """Preprocesare: egalizează luminozitatea (CLAHE) doar pe canalul de
    luminozitate, ca să nu schimbe culorile. Ajută la lumină slabă/inegală."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


class WordRecognizer:
    def __init__(self, model_path="models/gesture_lstm.npz",
                 labels_path="models/labels_lstm.txt"):
        # modelul LSTM exportat din Keras, rulat cu NumPy (vezi numpy_models.py)
        self.model = NumpyModel(model_path)
        with open(labels_path, encoding="utf-8") as f:
            self.labels = f.read().splitlines()
        self.hands = mp.solutions.hands.Hands(
            max_num_hands=2, min_detection_confidence=0.7,
            min_tracking_confidence=0.5)
        self.window = deque(maxlen=300)   # perechi (momentul, caracteristicile cadrului)
        self.prob_hist = deque()          # perechi (momentul, probabilitățile modelului)
        self.moving_since = None          # de când se mișcă mâna (sfârșitul semnului)
        self.still_since = None           # de când stă mâna pe loc
        self.activity = 0.0
        self.seg_probs = []               # predicțiile din timpul semnului curent
        self.streak_word, self.streak = None, 0
        self.can_repeat = True
        self.last_word = None
        self.last_time = 0.0           # când a fost recunoscut ultimul cuvânt
        self.lighting = False          # corecția luminii pornită/oprită
        self.last_hands = []           # punctele mâinilor din ultimul cadru (pixeli)
        self.target = None             # semnul așteptat (doar în modul Învăț)

    def reset(self):
        self.window.clear()
        self.prob_hist.clear()
        self.moving_since = self.still_since = None
        self.activity = 0.0
        self.seg_probs = []
        self.streak_word, self.streak = None, 0
        self.can_repeat = True
        self.last_word = None
        self.last_time = 0.0

    def process(self, frame):
        """frame = imaginea de la cameră (deja oglindită).
        Întoarce (imaginea cu mâna desenată, info)."""
        t0 = time.perf_counter()
        if self.lighting:
            frame = improve_lighting(frame)

        result = self.hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        self.last_hands = hand_points(result, frame)   # pentru „doar mâinile” în aplicație
        if result.multi_hand_landmarks:
            for hand in result.multi_hand_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(
                    frame, hand, mp.solutions.hands.HAND_CONNECTIONS)

        info = self.step(frame_features(result), time.perf_counter())
        info["hands"] = len(result.multi_hand_landmarks or [])
        info["ms"] = (time.perf_counter() - t0) * 1000
        return frame, info

    def _update_activity(self, features, now):
        """Cât de repede se mișcă mâinile acum (încheietura + forma degetelor),
        netezit în timp. Mâna care apare sau dispare contează ca mișcare."""
        if self.window:
            t_prev, prev = self.window[-1]
            dt = max(now - t_prev, 1e-3)
            act = 0.0
            for s in (0, 66):
                a, b = np.any(prev[s:s + 66] != 0), np.any(features[s:s + 66] != 0)
                if a and b:
                    act += (np.linalg.norm(features[s + 63:s + 65] - prev[s + 63:s + 65])
                            + 0.3 * np.abs(features[s:s + 63] - prev[s:s + 63]).mean()) / dt
            self.activity = 0.6 * self.activity + 0.4 * act

    def _sign_ended(self, now):
        """Adevărat când după o mișcare mâna s-a oprit (sau a dispărut) de cel
        puțin END_STILL_SEC, ori când mișcarea durează de prea mult."""
        if self.moving_since is None:
            return False
        if self.still_since is not None and now - self.still_since >= END_STILL_SEC:
            return True
        return now - self.moving_since >= MAX_SIGN_SEC

    def step(self, features, now):
        """Decizia pentru un cadru nou (fără cameră, ca să poată fi testată pe
        înregistrări): adaugă cadrul în fereastră, întreabă modelul și decide
        dacă s-a terminat un cuvânt. Întoarce un dicționar cu rezultatul."""
        self._update_activity(features, now)
        if self.activity >= ACTIVITY_MIN:
            if self.moving_since is None:
                self.moving_since = now
            self.still_since = None
        elif self.moving_since is not None and self.still_since is None:
            self.still_since = now
        self.window.append((now, features))
        while self.window and self.window[0][0] < now - WINDOW_SEC - 0.3:
            self.window.popleft()                  # cadre prea vechi
        info = {"current": "-", "confidence": 0.0, "new_word": None}
        if not self.window or now - self.window[0][0] < WINDOW_SEC * 0.95:
            return info

        x = self._resample(now)
        if window_motion(x) < MOTION_MIN:
            # mâna stă pe loc (sau nu se vede): nu e un semn
            probs = np.zeros(len(self.labels), dtype=np.float32)
            probs[self.labels.index("NIMIC")] = 1.0
        else:
            probs = self.model.predict_one(x)

        if SMOOTH_SEC > 0:
            # media predicțiilor din ultimele SMOOTH_SEC secunde: o predicție
            # greșită izolată nu mai poate produce singură un cuvânt
            self.prob_hist.append((now, probs))
            while self.prob_hist and self.prob_hist[0][0] < now - SMOOTH_SEC:
                self.prob_hist.popleft()
            avg = np.mean([p for _, p in self.prob_hist], axis=0)
            enough = len(self.prob_hist) >= MIN_PREDICTIONS
        else:
            avg = probs
        idx = int(np.argmax(avg))
        word = self.labels[idx]
        info["current"], info["confidence"] = word, float(avg[idx])
        ti = self.labels.index(self.target) if self.target in self.labels else None
        if ti is not None:
            info["target_prob"] = float(avg[ti])

        if word == "NIMIC":
            self.can_repeat = True
        if END_OF_SIGN:
            if self.moving_since is not None:
                self.seg_probs.append(avg)
            accept = False
            if self._sign_ended(now) and self.seg_probs:
                if END_POOL == "max":
                    # cuvântul cel mai sigur din tot timpul semnului (fără NIMIC)
                    pooled = np.max(self.seg_probs, axis=0)
                    pooled[self.labels.index("NIMIC")] = 0.0
                    idx = int(np.argmax(pooled))
                    word, conf = self.labels[idx], float(pooled[idx])
                else:
                    conf = float(avg[idx])
                accept = word != "NIMIC" and conf >= CONFIDENCE_MIN
                if ti is not None and pooled[ti] >= TARGET_MIN:
                    # modul Învăț: semnul așteptat a fost destul de probabil
                    word, conf, accept = self.target, float(pooled[ti]), True
                elif not accept:
                    info["attempt"] = (word, conf)   # ce a părut, pentru mesaj
                    # semnul s-a terminat, dar modelul nu e destul de sigur: propunem
                    # cele mai probabile 3 cuvinte (utilizatorul alege cu un clic,
                    # în loc să repete semnul)
                    order = np.argsort(pooled)[::-1][:3]
                    info["candidates"] = [(self.labels[j], float(pooled[j])) for j in order
                                          if pooled[j] >= CANDIDATE_MIN
                                          and self.labels[j] != "NIMIC"]
        elif SMOOTH_SEC > 0:
            accept = enough and word != "NIMIC" and avg[idx] >= CONFIDENCE_MIN
        else:
            if avg[idx] >= CONFIDENCE_MIN and word != "NIMIC":
                self.streak = self.streak + 1 if word == self.streak_word else 1
                self.streak_word = word
            else:
                self.streak_word, self.streak = None, 0
            accept = self.streak >= STABLE_FRAMES

        if accept:
            # același cuvânt din nou: doar după o pauză (NIMIC)
            # sau dacă a trecut destul timp de la ultimul cuvânt
            pause_ok = now - self.last_time >= REPEAT_GAP
            if word != self.last_word or self.can_repeat or pause_ok:
                info["new_word"] = word
                self.last_word = word
                self.last_time = now
                self.can_repeat = False
            # păstrăm doar finalul ferestrei, ca următorul semn să fie
            # recunoscut repede, fără să-l repetăm pe acesta
            while self.window and self.window[0][0] < now - KEEP_AFTER_WORD:
                self.window.popleft()
            self.streak_word, self.streak = None, 0
            self.prob_hist.clear()
            self.moving_since = self.still_since = None
            self.seg_probs = []
        elif END_OF_SIGN and self._sign_ended(now):
            # mișcarea s-a terminat, dar n-a fost un semn sigur: o uităm
            self.moving_since = self.still_since = None
            self.seg_probs = []
        return info

    def _resample(self, now):
        """Ultimele WINDOW_SEC secunde, transformate în exact 30 de cadre
        egal distanțate în timp (pentru fiecare moment luăm cadrul cel mai
        recent de până atunci). Așa modelul vede mișcarea la aceeași viteză
        ca la antrenare, oricâte cadre pe secundă ar avea camera."""
        times = np.array([t for t, _ in self.window])
        feats = np.stack([f for _, f in self.window])
        targets = np.linspace(now - WINDOW_SEC, now, SEQ_LEN)
        idx = np.clip(np.searchsorted(times, targets, side="right") - 1, 0, len(times) - 1)
        return feats[idx]
