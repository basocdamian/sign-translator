"""Colectarea datelor pentru semnele CU MIȘCARE (cuvinte), folosite de LSTM.

Diferența față de collect_data.py:
- collect_data.py salvează O poză a mâinii (un singur cadru) -> pentru CNN.
- acest fișier salvează un FILMULEȚ scurt: 30 de cadre la rând (~1 secundă)
  -> pentru LSTM, care învață cum se mișcă mâinile în timp.

Ce se salvează pentru fiecare cadru (132 de numere):
- pentru fiecare mână (stânga și dreapta), câte 66 de numere:
  * 63 = forma mâinii (21 puncte x 3, normalizate ca în collect_data.py)
  * 3  = poziția încheieturii în imagine (ca să știm UNDE e mâna și cum se mișcă)
- dacă o mână nu se vede, locul ei se umple cu zerouri.

Fiecare exemplu se salvează în data/sequences/<CUVANT>/<numar>.npy
(un tablou de 30 x 132 numere).

Rulare (din folderul sign-translator):
    python src\\gesture\\collect_sequences.py HELLO

Taste:
    SPACE = înregistrează un exemplu (după o mică numărătoare)
    ESC   = ieșire
"""
import os
import sys
import time

import cv2
import mediapipe as mp
import numpy as np

SEQ_LEN = 30        # câte cadre are un exemplu (~1 secundă la 30 FPS)
COUNTDOWN = 1.0     # secunde de pregătire înainte de înregistrare

if len(sys.argv) < 2:
    print("Folosire: python src\\gesture\\collect_sequences.py NUME_CUVANT")
    sys.exit()

label = sys.argv[1].upper()
out_dir = os.path.join("data", "sequences", label)
os.makedirs(out_dir, exist_ok=True)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def hand_features(hand_landmarks):
    """66 de numere pentru o mână: forma (63) + poziția încheieturii (3)."""
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
    wrist = pts[0].copy()               # unde e mâna în imagine (0..1)
    shape = pts - pts[0]                # forma, independentă de poziție
    scale = np.max(np.linalg.norm(shape[:, :2], axis=1))
    if scale > 0:
        shape = shape / scale
    return np.concatenate([shape.flatten(), wrist])


def frame_features(result):
    """132 de numere pentru un cadru: [mâna stângă (66), mâna dreaptă (66)]."""
    left = np.zeros(66)
    right = np.zeros(66)
    if result.multi_hand_landmarks:
        for hand, info in zip(result.multi_hand_landmarks,
                              result.multi_handedness):
            side = info.classification[0].label   # "Left" sau "Right"
            if side == "Left":
                left = hand_features(hand)
            else:
                right = hand_features(hand)
    return np.concatenate([left, right]).astype("float32")


# continuăm numerotarea dacă există deja exemple pentru acest cuvânt
saved = len([f for f in os.listdir(out_dir) if f.endswith(".npy")])

state = "PAUZA"          # PAUZA -> PREGATIRE -> INREGISTRARE -> PAUZA
start_time = 0.0
sequence = []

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

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            for hand in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        # mașina de stări: pauză -> pregătire -> înregistrare
        if state == "PREGATIRE" and time.time() - start_time >= COUNTDOWN:
            state = "INREGISTRARE"
            sequence = []
        if state == "INREGISTRARE":
            sequence.append(frame_features(result))
            if len(sequence) == SEQ_LEN:
                np.save(os.path.join(out_dir, f"{saved}.npy"), np.array(sequence))
                saved += 1
                state = "PAUZA"

        # texte pe ecran
        if state == "PAUZA":
            msg, color = "PAUZA - apasa SPACE", (0, 200, 0)
        elif state == "PREGATIRE":
            left = COUNTDOWN - (time.time() - start_time)
            msg, color = f"PREGATESTE-TE... {left:.1f}s", (0, 200, 255)
        else:
            msg, color = f"INREGISTRARE {len(sequence)}/{SEQ_LEN}", (0, 0, 255)

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 70), (0, 0, 0), -1)
        cv2.putText(frame, f"Cuvant: {label} | exemple: {saved}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, msg, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        if state == "INREGISTRARE":
            cv2.circle(frame, (frame.shape[1] - 30, 35), 12, (0, 0, 255), -1)

        cv2.imshow("Colectare secvente - ESC pentru iesire", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:                         # ESC
            break
        if key == 32 and state == "PAUZA":    # SPACE
            state = "PREGATIRE"
            start_time = time.time()

cap.release()
cv2.destroyAllWindows()
print(f"Gata. Exista {saved} exemple in {out_dir}")
