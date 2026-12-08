"""Recunoașterea LIVE a semnelor cu mișcare (cuvinte), cu modelul LSTM.

Cum funcționează:
- Ține minte ultimele 30 de cadre (ca o "fereastră" care alunecă în timp).
- La fiecare cadru, modelul LSTM spune ce cuvânt e în această fereastră.
- Dacă modelul e sigur (>= 85%) și cuvântul nu e NIMIC, cuvântul se adaugă
  la fraza de jos. După un cuvânt recunoscut, fereastra se golește, ca același
  semn să nu fie adăugat de mai multe ori.
- Sus se afișează și timpul de procesare pe cadru (pentru evaluare).

Rulare (din folderul sign-translator):
    venv\\Scripts\\python.exe src\\gesture\\live_words.py

Taste: S = citește fraza cu voce | C = șterge fraza | ESC = ieșire
Fiecare cuvânt recunoscut este și rostit imediat (vezi speech_output.py).
"""
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from tensorflow import keras

from speech_output import SPOKEN, speak

SEQ_LEN = 30
CONFIDENCE_MIN = 0.85
STABLE_FRAMES = 3      # cuvântul trebuie să fie sigur atâtea cadre la rând

model = keras.models.load_model("models/gesture_lstm.keras")
with open("models/labels_lstm.txt", encoding="utf-8") as f:
    labels = f.read().splitlines()

# tf.function "compilează" modelul o singură dată: o predicție scade
# de la ~116 ms la ~2 ms, deci imaginea nu mai are lag.
predict = tf.function(lambda x: model(x, training=False), reduce_retracing=True)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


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


window = deque(maxlen=SEQ_LEN)   # ultimele 30 de cadre
sentence = []                    # cuvintele recunoscute până acum
current = "-"                    # ce vede modelul acum
ms = 0.0                         # timpul de procesare pe cadru
streak_word, streak = None, 0    # de câte cadre la rând e sigur pe același cuvânt
can_repeat = True                # același cuvânt de 2 ori doar dacă între ele a fost NIMIC

cap = cv2.VideoCapture(0)
with mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5,
) as hands:
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)
        if result.multi_hand_landmarks:
            for hand in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        window.append(frame_features(result))

        if len(window) == SEQ_LEN:
            x = np.array(window).reshape(1, SEQ_LEN, -1)
            probs = predict(tf.constant(x, dtype=tf.float32)).numpy()[0]
            idx = int(np.argmax(probs))
            word = labels[idx]
            current = f"{word} ({probs[idx] * 100:.0f}%)"

            if word == "NIMIC":
                can_repeat = True          # pauză între semne -> se poate repeta

            # numărăm de câte cadre la rând modelul e sigur pe același cuvânt
            if probs[idx] >= CONFIDENCE_MIN and word != "NIMIC":
                streak = streak + 1 if word == streak_word else 1
                streak_word = word
            else:
                streak_word, streak = None, 0

            if streak >= STABLE_FRAMES:
                last = sentence[-1] if sentence else None
                if word != last or can_repeat:
                    sentence.append(word)
                    speak(word)          # rostim cuvântul imediat
                    can_repeat = False
                window.clear()   # o luăm de la capăt, ca să nu repetăm cuvântul
                streak_word, streak = None, 0

        ms = (time.perf_counter() - t0) * 1000

        # sus: ce vede modelul + timpul de procesare
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, 45), (0, 0, 0), -1)
        cv2.putText(frame, f"Acum: {current}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"{ms:.0f} ms/cadru", (w - 170, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        # jos: fraza (ultimele 6 cuvinte)
        cv2.rectangle(frame, (0, h - 50), (w, h), (0, 0, 0), -1)
        cv2.putText(frame, " ".join(sentence[-6:]) or "(fraza goala)",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2)

        cv2.imshow("Recunoastere cuvinte - S citeste, C sterge, ESC iesire", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key in (ord("c"), ord("C")):
            sentence.clear()
        if key in (ord("s"), ord("S")) and sentence:
            # citim toată fraza, cu textul "frumos" al fiecărui cuvânt
            speak(" ".join(SPOKEN.get(w, w) for w in sentence), interrupt=True)

cap.release()
cv2.destroyAllWindows()
print("Fraza finala:", " ".join(sentence))
