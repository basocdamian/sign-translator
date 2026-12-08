"""Sesiune de înregistrare GHIDATĂ, pentru toată echipa.

De ce există (pe lângă collect_sequences.py):
- te duce automat prin TOATĂ lista de cuvinte, unul după altul;
- îți arată pe ecran cum se face fiecare semn;
- înregistrează exemplele AUTOMAT, unul după altul (nu apeși SPACE la fiecare);
- pune NUMELE persoanei în numele fișierului (ex: HELLO/ion_3.npy).
  Așa putem testa corect modelul: antrenăm pe unii colegi și testăm pe
  altul, pe care modelul nu l-a văzut niciodată.

Fișierele se salvează în același loc ca la collect_sequences.py
(data/sequences/<CUVANT>/), deci train_lstm.py le folosește direct.

Rulare (din folderul sign-translator):
    venv\\Scripts\\python.exe src\\gesture\\record_session.py NUME_PERSOANA
    venv\\Scripts\\python.exe src\\gesture\\record_session.py ion HELP NO    (doar unele cuvinte)

Taste: SPACE = start/pauză | N = treci la cuvântul următor | ESC = ieșire
"""
import os
import sys
import time

import cv2
import mediapipe as mp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from word_recognizer import frame_features  # noqa: E402  (aceleași 132 de numere)

SEQ_LEN = 30          # cadre per exemplu (~1 secundă)
PER_WORD = 30         # câte exemple înregistrează fiecare persoană per cuvânt
COUNTDOWN = 1.0       # secunde de pregătire înainte de fiecare exemplu
REST = 0.6            # pauză scurtă după fiecare exemplu (cobori mâna)

# Cuvântul -> cum se face (fără diacritice, ca să apară corect în fereastră).
# Verificați fiecare semn și pe video (ex: lifeprint.com sau handspeak.com).
WORDS = {
    "HELLO": "Mana deschisa langa frunte, apoi spre in afara (ca un salut)",
    "THANKYOU": "Degetele mainii deschise la barbie, apoi mana coboara in fata",
    "YES": "Pumnul se misca in sus si in jos (ca un cap care spune da)",
    "NO": "Aratatorul si mijlociul se inchid peste degetul mare, de 2 ori",
    "PLEASE": "Palma deschisa pe piept, se roteste in cerc",
    "SORRY": "Pumnul pe piept, se roteste in cerc",
    "HELP": "Pumn cu degetul mare in sus, asezat pe palma celeilalte maini; ambele urca",
    "WATER": "Mana in forma W (3 degete) atinge barbia de 2 ori",
    "EAT": "Varfurile degetelor stranse ating gura de 2-3 ori",
    "NIMIC": "Fara semn: stai linistit, misca mainile la intamplare, atinge-ti fata",
    # --- cuvinte adaugate din setul Kaggle (inregistrati-le si voi) ---
    "WHERE": "Aratatorul in sus, palma spre camera, misca mana stanga-dreapta",
    "WHO": "Aratatorul in fata buzelor/barbiei face un cerc mic",
    "WHY": "Degetele ating fruntea, apoi mana coboara in fata si face Y",
    "WAIT": "Ambele maini deschise, palmele in sus, misca degetele",
    "FINISH": "Ambele palme spre tine, apoi le intorci brusc spre exterior",
    "DRINK": "Mana in forma de C (ca un pahar) se inclina spre gura",
    "HUNGRY": "Mana in forma de C coboara de pe piept spre stomac",
    "THIRSTY": "Aratatorul coboara de sub barbie, de-a lungul gatului",
    "FINE": "Palma deschisa, degetul mare atinge pieptul de 2 ori",
    "SICK": "Degetul mijlociu atinge fruntea (si celalalt mijlociu stomacul)",
    "HURT": "Cele doua aratatoare indreptate unul spre altul, mici impunsaturi",
    "TOILET": "Mana in forma literei T, scuturata stanga-dreapta",
    "HOME": "Varfurile degetelor stranse ating coltul gurii, apoi obrazul",
    "GO": "Ambele aratatoare pornesc de langa corp si merg inainte",
    # --- literele CU MISCARE (alfabetul ASL) ---
    "Z": "Litera Z: cu aratatorul desenezi in aer un Z (dreapta, jos-stanga, dreapta)",
    "J": "Litera J: degetul mic in sus, desenezi in aer un J (in jos, apoi curba)",
}

if len(sys.argv) < 2:
    print("Folosire: python src\\gesture\\record_session.py NUME_PERSOANA [CUVINTE...]")
    sys.exit()

person = sys.argv[1].lower()
words = [w.upper() for w in sys.argv[2:]] or list(WORDS)
for w in words:
    if w not in WORDS:
        print(f"Cuvant necunoscut: {w}. Cuvinte posibile: {', '.join(WORDS)}")
        sys.exit()


def count_existing(word):
    folder = os.path.join("data", "sequences", word)
    if not os.path.isdir(folder):
        return 0
    return len([f for f in os.listdir(folder) if f.startswith(person + "_")])


def put(img, text, y, scale=0.7, color=(255, 255, 255), thick=2):
    cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick,
                cv2.LINE_AA)


def wrap(text, width=55):
    """Împarte un text lung în rânduri scurte, ca să încapă în fereastră."""
    lines, line = [], ""
    for word in text.split():
        if len(line) + len(word) + 1 > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return lines + [line]


mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)
quit_all = False

with mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7,
                    min_tracking_confidence=0.5) as hands:
    for wi, word in enumerate(words):
        if quit_all:
            break
        out_dir = os.path.join("data", "sequences", word)
        os.makedirs(out_dir, exist_ok=True)
        done = count_existing(word)
        if done >= PER_WORD:
            print(f"{word}: are deja {done} exemple de la {person}, sar peste.")
            continue

        state, t_state, sequence = "PAUZA", time.time(), []
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                quit_all = True
                break
            frame = cv2.flip(frame, 1)
            result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if result.multi_hand_landmarks:
                for hand in result.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            now = time.time()
            # mașina de stări: PAUZA -> PREGATIRE -> INREGISTRARE -> ODIHNA -> PREGATIRE ...
            if state == "PREGATIRE" and now - t_state >= COUNTDOWN:
                state, sequence = "INREGISTRARE", []
            if state == "INREGISTRARE":
                sequence.append(frame_features(result))
                if len(sequence) == SEQ_LEN:
                    k = done
                    while os.path.exists(os.path.join(out_dir, f"{person}_{k}.npy")):
                        k += 1
                    np.save(os.path.join(out_dir, f"{person}_{k}.npy"), np.array(sequence))
                    done += 1
                    state, t_state = "ODIHNA", now
            if state == "ODIHNA" and now - t_state >= REST:
                state, t_state = "PREGATIRE", now
            if done >= PER_WORD:
                break                           # gata cu acest cuvânt

            # ----- ce se vede pe ecran -----
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, 0), (w, 120), (0, 0, 0), -1)
            put(frame, f"{person.upper()} | cuvant {wi + 1}/{len(words)}: {word}"
                       f" | exemple {done}/{PER_WORD}", 28, 0.7, (0, 255, 255))
            for i, line in enumerate(wrap(WORDS[word])[:3]):
                put(frame, line, 58 + i * 24, 0.6)

            if state == "PAUZA":
                msg, color = "PAUZA - apasa SPACE ca sa incepi", (0, 200, 0)
            elif state == "PREGATIRE":
                msg, color = f"PREGATESTE-TE... {COUNTDOWN - (now - t_state):.1f}s", (0, 200, 255)
            elif state == "INREGISTRARE":
                msg, color = f"FA SEMNUL ACUM  {len(sequence)}/{SEQ_LEN}", (0, 0, 255)
                cv2.circle(frame, (w - 30, h - 30), 14, (0, 0, 255), -1)
            else:
                msg, color = "coboara mana...", (200, 200, 200)
            cv2.rectangle(frame, (0, h - 50), (w, h), (0, 0, 0), -1)
            put(frame, msg, h - 17, 0.8, color)

            cv2.imshow("Sesiune inregistrare - SPACE start/pauza, N urmatorul, ESC iesire", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:                                   # ESC
                quit_all = True
                break
            if key in (ord("n"), ord("N")):                 # următorul cuvânt
                break
            if key == 32:                                   # SPACE
                if state == "PAUZA":
                    state, t_state = "PREGATIRE", now
                else:
                    state = "PAUZA"                         # exemplul neterminat se pierde

        print(f"{word}: {done} exemple de la {person}")

cap.release()
cv2.destroyAllWindows()
print("Sesiune terminata. Ruleaza apoi: venv\\Scripts\\python.exe src\\gesture\\train_lstm.py")
