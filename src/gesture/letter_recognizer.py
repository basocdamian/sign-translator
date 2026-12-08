"""Recunoașterea LITERELOR ASL (semne statice, modelul CNN) pentru aplicație.

Cum decide că ai "scris" o literă:
- la fiecare cadru, CNN-ul spune ce literă vede și cât de sigur e;
- dacă aceeași literă e sigură (>= 80%) HOLD_FRAMES cadre la rând (~0,3 s),
  litera e acceptată;
- aceeași literă de două ori (ex: "LL") se acceptă doar dacă între ele
  schimbi forma mâinii, o scoți din imagine sau o ții încă 1,5 secunde.

Folosire:
    rec = LetterRecognizer()
    frame, info = rec.process(frame)   # info["new_letter"] = literă nouă sau None
"""
import time

import cv2
import mediapipe as mp
import numpy as np

from numpy_models import NumpyModel        # fără TensorFlow
from word_recognizer import (ACTIVITY_MIN, WordRecognizer, frame_features, hand_points,
                             improve_lighting)

# Literele J și Z se execută prin MIȘCARE (desenează litera în aer), deci nu
# pot fi recunoscute dintr-un singur cadru. Ele sunt recunoscute de rețeaua
# LSTM (aceeași ca pentru cuvinte), care primește aceleași cadre în paralel.
DYNAMIC_LETTERS = ("J", "Z")

CONFIDENCE_MIN = 0.80
# Litera trebuie ținută un TIMP minim, nu un număr de cadre: la 10 cadre/s,
# 8 cadre însemnau 0,8 s pe literă; acum e 0,25 s, oricât de rapidă e camera.
HOLD_SEC = 0.25        # cât timp trebuie ținută litera (secunde)
MIN_FRAMES = 2         # dar măcar 2 cadre la rând, ca să nu prindem tranziții
REPEAT_GAP = 1.0       # secunde până se poate repeta aceeași literă
TARGET_MIN = 0.50      # modul Învăț: pragul pentru litera așteptată


def normalize(hand_landmarks):
    """Exact aceeași normalizare ca la înregistrare (record_letters.py)."""
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
    pts = pts - pts[0]
    scale = np.max(np.linalg.norm(pts[:, :2], axis=1))
    if scale > 0:
        pts = pts / scale
    return pts.astype("float32")


class LetterRecognizer:
    def __init__(self, model_path="models/letters_cnn.npz",
                 labels_path="models/labels_letters.txt"):
        # modelul CNN exportat din Keras, rulat cu NumPy (vezi numpy_models.py)
        self.model = NumpyModel(model_path)
        with open(labels_path, encoding="utf-8") as f:
            self.labels = f.read().splitlines()
        self.hands = mp.solutions.hands.Hands(
            max_num_hands=1, min_detection_confidence=0.7,
            min_tracking_confidence=0.5)
        self.lighting = False
        self.last_hands = []           # punctele mâinilor din ultimul cadru (pixeli)
        self.target = None       # litera așteptată (doar în modul Învăț)
        # recunoașterea literelor cu mișcare (J, Z), dacă modelul LSTM le știe
        dyn = WordRecognizer()
        self.dynamic = dyn if any(l in dyn.labels for l in DYNAMIC_LETTERS) else None
        self.reset()

    def reset(self):
        self.candidate, self.count, self.since = None, 0, 0.0
        self.last_letter, self.last_time = None, 0.0
        if getattr(self, "dynamic", None) is not None:
            self.dynamic.reset()

    def process(self, frame):
        t0 = time.perf_counter()
        if self.lighting:
            frame = improve_lighting(frame)
        result = self.hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        self.last_hands = hand_points(result, frame)   # pentru „doar mâinile” în aplicație
        info = {"current": "-", "confidence": 0.0, "new_letter": None,
                "hands": len(result.multi_hand_landmarks or [])}

        moving = False
        if self.dynamic is not None:
            self.dynamic.target = self.target if self.target in DYNAMIC_LETTERS else None
            d = self.dynamic.step(frame_features(result), time.perf_counter())
            moving = self.dynamic.activity >= ACTIVITY_MIN
            if d["new_word"] in DYNAMIC_LETTERS:
                info["new_letter"] = d["new_word"]
                self.last_letter, self.last_time = d["new_word"], time.time()

        if not result.multi_hand_landmarks:
            self.candidate, self.count = None, 0
            self.last_letter = None          # mâna a ieșit: litera se poate repeta
        else:
            hand = result.multi_hand_landmarks[0]
            mp.solutions.drawing_utils.draw_landmarks(
                frame, hand, mp.solutions.hands.HAND_CONNECTIONS)
            probs = self.model.predict_one(normalize(hand))
            idx = int(np.argmax(probs))
            letter = self.labels[idx]
            info["current"], info["confidence"] = letter, float(probs[idx])
            need = CONFIDENCE_MIN
            if self.target in self.labels:
                # modul Învăț: litera așteptată ajunge să aibă 50%
                ti = self.labels.index(self.target)
                info["target_prob"] = float(probs[ti])
                if probs[ti] >= TARGET_MIN:
                    idx, letter, need = ti, self.target, TARGET_MIN

            now = time.perf_counter()
            if probs[idx] >= need:
                if letter == self.candidate:
                    self.count += 1
                else:
                    self.candidate, self.count, self.since = letter, 1, now
            else:
                self.candidate, self.count = None, 0
                self.last_letter = None      # formă neclară = schimbare de literă

            # literele statice se acceptă doar cu mâna nemișcată: cât timp mâna
            # se mișcă (de ex. desenează Z), forma ei nu e o literă statică
            if moving:
                self.candidate, self.count = None, 0
            if self.count >= MIN_FRAMES and now - self.since >= HOLD_SEC and not info["new_letter"]:
                gap_ok = time.time() - self.last_time >= REPEAT_GAP
                if letter != self.last_letter or gap_ok:
                    info["new_letter"] = letter
                    self.last_letter, self.last_time = letter, time.time()
                self.count, self.since = 0, now

        info["ms"] = (time.perf_counter() - t0) * 1000
        return frame, info
