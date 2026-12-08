"""Înregistrare GHIDATĂ pentru literele ASL (semne STATICE -> modelul CNN).

Literele sunt semne fără mișcare: contează doar FORMA mâinii. De aceea, ca
la collect_data.py, salvăm câte un singur cadru (63 de numere) per exemplu.

Diferențe față de collect_data.py:
- te duce automat prin toate literele și îți arată cum se face fiecare;
- salvează în data/letters/<SESIUNE>/<LITERA>.csv, separat de gesturile
  de test din data/raw (ca să nu se amestece);
- sesiunea (ex: "ion", "sesiune2") ne permite testarea pe altă sesiune.

Rulare (din folderul sign-translator):
    venv\\Scripts\\python.exe src\\gesture\\record_letters.py ion
    venv\\Scripts\\python.exe src\\gesture\\record_letters.py ion A B C   (doar unele litere)

Taste: SPACE = start/pauză | N = litera următoare | ESC = ieșire

Sfat: CÂT TIMP se înregistrează, ține forma literei, dar mișcă încet mâna:
puțin mai aproape/departe, puțin rotită. Așa modelul învață variații.
"""
import csv
import os
import sys
import time

import cv2
import mediapipe as mp
import numpy as np

PER_LETTER = 150      # câte exemple (cadre) per literă
EVERY = 2             # salvăm un cadru din 2 (cadrele vecine seamănă prea mult)
COUNTDOWN = 1.5

# Litera -> cum se face (mâna dreaptă, palma spre cameră).
# Verificați fiecare literă și pe imagini (ex: "ASL alphabet" pe lifeprint.com).
LETTERS = {
    "A": "Pumn, degetul mare lipit pe partea arataturului",
    "B": "Palma deschisa, degete lipite in sus, degetul mare indoit pe palma",
    "C": "Mana curbata ca litera C",
    "D": "Aratatorul in sus; celelalte degete fac un cerc cu degetul mare",
    "E": "Degetele indoite in jos, varfurile pe degetul mare (strans sub ele)",
    "F": "Aratatorul si degetul mare fac un cerc; celelalte 3 degete in sus",
    "I": "Pumn, doar degetul mic in sus",
    "L": "Degetul mare si aratatorul fac litera L",
    "O": "Toate degetele curbate ating degetul mare, formand un O",
    "V": "Aratatorul si mijlociul in sus, departate (ca semnul victoriei)",
    "W": "Aratatorul, mijlociul si inelarul in sus, departate",
    "Y": "Degetul mare si degetul mic intinse, restul stranse",
    # --- literele adăugate în a doua etapă (mai greu de deosebit) ---
    "G": "Mana culcata: aratatorul spre lateral, degetul mare paralel cu el",
    "H": "Ca G, dar aratatorul SI mijlociul lipite, spre lateral",
    "K": "Aratatorul in sus, mijlociul inainte, degetul mare intre ele",
    "M": "Pumn; degetul mare ascuns sub aratator, mijlociu si inelar (3 degete)",
    "N": "Pumn; degetul mare ascuns sub aratator si mijlociu (2 degete)",
    "P": "Ca K, dar mana intoarsa cu degetele in jos",
    "Q": "Ca G, dar mana intoarsa cu degetele in jos",
    "R": "Aratatorul si mijlociul in sus, INCRUCISATE",
    "S": "Pumn; degetul mare pus PESTE degetele stranse",
    "T": "Pumn; varful degetului mare iese intre aratator si mijlociu",
    "U": "Aratatorul si mijlociul in sus, LIPITE",
    "X": "Aratatorul indoit ca un carlig, restul stranse",
}

if len(sys.argv) < 2:
    print("Folosire: python src\\gesture\\record_letters.py NUME_SESIUNE [LITERE...]")
    sys.exit()

session = sys.argv[1].lower()
letters = [l.upper() for l in sys.argv[2:]] or list(LETTERS)
for l in letters:
    if l not in LETTERS:
        print(f"Litera necunoscuta: {l}. Litere posibile: {' '.join(LETTERS)}")
        sys.exit()
out_dir = os.path.join("data", "letters", session)
os.makedirs(out_dir, exist_ok=True)


def normalize(hand_landmarks):
    """Exact aceeași normalizare ca în collect_data.py (63 de numere)."""
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
    pts = pts - pts[0]
    scale = np.max(np.linalg.norm(pts[:, :2], axis=1))
    if scale > 0:
        pts = pts / scale
    return pts.flatten()


def count_rows(path):
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(1 for _ in f)


def put(img, text, y, scale=0.7, color=(255, 255, 255)):
    cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2,
                cv2.LINE_AA)


mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)
quit_all = False

with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7,
                    min_tracking_confidence=0.5) as hands:
    for li, letter in enumerate(letters):
        if quit_all:
            break
        path = os.path.join(out_dir, f"{letter}.csv")
        saved = count_rows(path)
        if saved >= PER_LETTER:
            print(f"{letter}: are deja {saved} exemple, sar peste.")
            continue

        state, t_state, frame_i = "PAUZA", time.time(), 0
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    quit_all = True
                    break
                frame = cv2.flip(frame, 1)
                result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                hand = result.multi_hand_landmarks[0] if result.multi_hand_landmarks else None
                if hand:
                    mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

                now = time.time()
                if state == "PREGATIRE" and now - t_state >= COUNTDOWN:
                    state = "INREGISTRARE"
                if state == "INREGISTRARE" and hand:
                    frame_i += 1
                    if frame_i % EVERY == 0:
                        writer.writerow(normalize(hand))
                        saved += 1
                if saved >= PER_LETTER:
                    break

                h, w = frame.shape[:2]
                cv2.rectangle(frame, (0, 0), (w, 95), (0, 0, 0), -1)
                put(frame, f"Litera {li + 1}/{len(letters)}:  {letter}   |  exemple {saved}/{PER_LETTER}",
                    30, 0.8, (0, 255, 255))
                put(frame, LETTERS[letter], 65, 0.55)
                # litera mare în colț, ca să se vadă de departe
                cv2.putText(frame, letter, (w - 90, h - 70), cv2.FONT_HERSHEY_SIMPLEX,
                            3, (0, 255, 255), 6, cv2.LINE_AA)

                if state == "PAUZA":
                    msg, color = "PAUZA - fa litera si apasa SPACE", (0, 200, 0)
                elif state == "PREGATIRE":
                    msg, color = f"PREGATESTE-TE... {COUNTDOWN - (now - t_state):.1f}s", (0, 200, 255)
                elif hand:
                    msg, color = "INREGISTREZ - tine forma, misca usor mana", (0, 0, 255)
                else:
                    msg, color = "Nu vad mana!", (0, 0, 255)
                cv2.rectangle(frame, (0, h - 50), (w, h), (0, 0, 0), -1)
                put(frame, msg, h - 17, 0.75, color)

                cv2.imshow("Litere ASL - SPACE start/pauza, N urmatoarea, ESC iesire", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    quit_all = True
                    break
                if key in (ord("n"), ord("N")):
                    break
                if key == 32:
                    if state == "PAUZA":
                        state, t_state = "PREGATIRE", now
                    else:
                        state = "PAUZA"
        print(f"{letter}: {saved} exemple")

cap.release()
cv2.destroyAllWindows()
print("Gata. Spune-i coordonatorului ca ai terminat literele :)")
