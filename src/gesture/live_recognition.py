from collections import Counter, deque

import cv2
import mediapipe as mp
import numpy as np
from tensorflow import keras

# Încărcăm modelul și lista de gesturi
model = keras.models.load_model("models/gesture_cnn.keras")
with open("models/labels.txt", encoding="utf-8") as f:
    labels = f.read().splitlines()

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def normalize(hand_landmarks):
    # Exact aceeași normalizare ca la colectarea datelor
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
    pts = pts - pts[0]
    scale = np.max(np.linalg.norm(pts[:, :2], axis=1))
    if scale > 0:
        pts = pts / scale
    return pts.astype("float32")


CONFIDENCE_MIN = 0.80          # sub acest prag nu afișăm nimic
history = deque(maxlen=7)      # ultimele predicții, pentru stabilitate

cap = cv2.VideoCapture(0)
with mp_hands.Hands(
    max_num_hands=1,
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

        text = "-"
        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            x = normalize(hand).reshape(1, 21, 3)
            probs = model(x, training=False).numpy()[0]
            idx = int(np.argmax(probs))
            if probs[idx] >= CONFIDENCE_MIN:
                history.append(idx)
            else:
                history.append(-1)

            # gestul afișat = cel mai frecvent din ultimele cadre
            best, count = Counter(history).most_common(1)[0]
            if best != -1 and count >= 4:
                text = f"{labels[best]} ({probs[idx] * 100:.0f}%)"
        else:
            history.clear()

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 0, 0), -1)
        cv2.putText(frame, f"Gest: {text}", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Recunoastere gesturi - ESC pentru iesire", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()