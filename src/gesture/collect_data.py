import csv
import os
import sys

import cv2
import mediapipe as mp
import numpy as np

if len(sys.argv) < 2:
    print("Folosire: python src\\gesture\\collect_data.py NUME_GEST")
    sys.exit()

label = sys.argv[1]
os.makedirs("data/raw", exist_ok=True)
file_path = f"data/raw/{label}.csv"

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def normalize(hand_landmarks):
    """Transformă cele 21 de puncte în 63 de numere independente de
    poziția și mărimea mâinii în imagine."""
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
    pts = pts - pts[0]  # încheietura mâinii devine punctul (0, 0, 0)
    scale = np.max(np.linalg.norm(pts[:, :2], axis=1))
    if scale > 0:
        pts = pts / scale
    return pts.flatten()


cap = cv2.VideoCapture(0)
recording = False
frame_count = 0
saved = 0

with open(file_path, "a", newline="") as f, mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5,
) as hands:
    writer = csv.writer(f)

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)
        frame_count += 1

        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            # cât timp înregistrăm, salvăm un exemplu la fiecare 3 cadre
            if recording and frame_count % 3 == 0:
                writer.writerow(normalize(hand))
                saved += 1

        status = "REC" if recording else "PAUZA"
        color = (0, 0, 255) if recording else (0, 200, 0)
        cv2.putText(frame, f"Gest: {label} | {status} | salvate: {saved}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(frame, "SPACE = start/stop | ESC = iesire",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow("Colectare date", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:      # ESC
            break
        if key == 32:      # SPACE
            recording = not recording

cap.release()
cv2.destroyAllWindows()
print(f"Gata. Am salvat {saved} exemple in {file_path}")