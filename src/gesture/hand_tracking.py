import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)  # 0 = camera principală

with mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5,
) as hands:
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            print("Nu pot citi imaginea de la cameră")
            break

        frame = cv2.flip(frame, 1)  # oglindește imaginea, ca într-o oglindă
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            for hand in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        cv2.imshow("Prototip - apasa ESC pentru a iesi", frame)
        if cv2.waitKey(1) & 0xFF == 27:  # 27 = tasta ESC
            break

cap.release()
cv2.destroyAllWindows()