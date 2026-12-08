"""Aplicația principală: Sistem de traducere bidirecțională (limbaj semne <-> text/voce).

Unește toate modulele într-o singură fereastră cu DOUĂ MODURI, alese cu
două butoane mari din partea de sus:

1. "Eu fac semne"  (pentru persoana cu deficiențe de auz/vorbire)
   camera -> MediaPipe -> LSTM -> cuvânt -> mesaj pe ecran + voce sintetizată
   (folosește gesture/word_recognizer.py și gesture/speech_output.py)

2. "Eu vorbesc sau scriu"  (pentru persoana auzitoare)
   microfon sau tastatură -> text -> avatar 2D care arată semnele
   (folosește speech/speech_to_text.py și sign_output/text_to_sign.py)

Accesibilitate: totul se face cu mouse-ul, prin butoane mari; text mare,
contrast ridicat, feedback vizual (mână detectată, bară de siguranță) și vocal.

Rulare (din folderul sign-translator):
    venv\\Scripts\\python.exe src\\app.py
"""
import os
import queue
import random
import sys
import threading
import time
import tkinter as tk

# Aplicația .exe (PyInstaller): datele (models/, data/) stau lângă .exe, deci
# lucrăm din dosarul lui, oriunde ar fi pornit
if getattr(sys, "frozen", False):
    os.chdir(os.path.dirname(sys.executable))

# calculele modelelor (matrice mici) merg mai repede pe un singur fir;
# trebuie setat ÎNAINTE de primul import NumPy/OpenCV
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

# Aplicația NU folosește TensorFlow (modelele rulează cu NumPy). Totuși,
# MediaPipe încearcă să-l încarce pentru un instrument de documentație, ceea
# ce durează 20–50 de secunde. Îl marcăm ca „absent”: MediaPipe tratează
# această situație și funcționează normal fără el.
sys.modules["tensorflow"] = None

import cv2                                           # noqa: E402
from PIL import Image, ImageTk                       # noqa: E402

# ca să putem importa modulele din subfolderele src/
HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("gesture", "speech", "sign_output"):
    sys.path.insert(0, os.path.join(HERE, sub))
sys.path.insert(0, HERE)

from camera import CameraStream                      # noqa: E402

import speech_output                                # noqa: E402
from speech_output import speak, spoken             # noqa: E402
from text_to_sign import SignAvatar, tokens_with_display  # noqa: E402
from word_recognizer import WordRecognizer, only_hands  # noqa: E402
from letter_recognizer import LetterRecognizer      # noqa: E402

# ---------- aspect (contrast mare: text deschis pe fundal închis) ----------
BG = "#101418"          # fundalul ferestrei
PANEL = "#1b222a"       # fundalul panourilor
CARD_OFF = "#26313c"    # buton de mod neales
FG = "#ffffff"
MUTED = "#9aa7b4"
YELLOW = "#ffd23f"
GREEN = "#3ddc84"
BLUE = "#4fc3f7"
RED = "#ff6b5b"
F_TITLE = ("Segoe UI", 20, "bold")
F_BIG = ("Segoe UI", 28, "bold")
F_MID = ("Segoe UI", 16, "bold")
F_TXT = ("Segoe UI", 13)
F_SMALL = ("Segoe UI", 11)

# texte frumoase (cu diacritice) pentru fiecare semn, afișate în mesaj
ROMANA = {"HELLO": "Bună ziua", "THANKYOU": "Mulțumesc", "YES": "Da",
          "NO": "Nu", "PLEASE": "Te rog", "SORRY": "Îmi pare rău",
          "HELP": "Ajutor", "WATER": "Apă", "EAT": "Mâncare",
          "WHERE": "Unde?", "WHO": "Cine?", "WHY": "De ce?", "WAIT": "Așteaptă",
          "FINISH": "Gata", "DRINK": "A bea", "HUNGRY": "Foame", "THIRSTY": "Sete",
          "FINE": "Bine", "SICK": "Bolnav", "HURT": "Durere", "TOILET": "Toaletă",
          "HOME": "Acasă", "GO": "A merge"}
# mesajele rapide (butoane) din modul „Eu vorbesc sau scriu”: cele mai utile
QUICK = ["HELLO", "THANKYOU", "YES", "NO", "PLEASE", "HELP",
         "WATER", "EAT", "WHERE", "HURT", "TOILET", "SICK"]


def com_init():
    """Pregătește firul curent pentru sistemul audio Windows (COM). Fără asta,
    microfonul WASAPI nu poate fi deschis dintr-un fir separat (eroare
    „Unanticipated host error”), deși merge din firul principal."""
    import pythoncom
    try:
        # „multithreaded”: firul nu are buclă de mesaje Windows, iar varianta
        # simplă (CoInitialize) bloca deschiderea microfonului
        pythoncom.CoInitializeEx(pythoncom.COINIT_MULTITHREADED)
    except pythoncom.com_error:
        pass


def speech_ro():
    """True dacă Windows are o voce românească instalată."""
    return speech_output.ROMANIAN


def button(parent, text, command, color=YELLOW, fg="#000000", font=F_MID):
    b = tk.Button(parent, text=text, command=command, font=font, bg=color, fg=fg,
                  activebackground=FG, activeforeground="#000000", relief="flat",
                  bd=0, padx=14, pady=10, cursor="hand2")
    # efect la trecerea mouse-ului: butonul se luminează
    b.bind("<Enter>", lambda e: b.configure(bg=FG) if b["state"] == "normal" else None)
    b.bind("<Leave>", lambda e: b.configure(bg=b.base_color))
    b.base_color = color
    return b


def set_color(b, color):
    b.base_color = color
    b.configure(bg=color)


class App:
    def __init__(self, root):
        self.root = root
        root.title("Traducător limbaj semne ⇄ voce")
        root.configure(bg=BG)
        root.geometry("1220x900")
        root.minsize(1220, 900)

        self.recognizer = WordRecognizer()       # cuvinte (LSTM)
        self.letters = LetterRecognizer()        # litere (CNN)
        self.sub = "words"                       # "words" sau "letters"
        self.avatar = SignAvatar()
        self.sentence = []       # lista de (text afișat, text rostit)
        self.spelling = ""       # cuvântul scris acum literă cu literă
        self.mode = 1
        self.cap = CameraStream(0)       # camera citită pe un fir separat
        self.avatar_frames = None        # generatorul cadrelor avatarului (sau None)
        self.last_text = ""              # ultimul text arătat (pentru „Repetă”)
        self.stt_queue = queue.Queue()   # rezultate de la microfon (alt fir)
        self.listening = False

        self._build_header()
        self._build_mode1()
        self._build_mode2()
        root.bind("<Escape>", lambda e: self.close())
        root.protocol("WM_DELETE_WINDOW", self.close)

        # recunoașterea rulează pe un fir separat (vezi _worker)
        self.results = queue.Queue()
        self.reset_pending = False
        self.light_on = False
        self.var_light.trace_add("write", lambda *a: setattr(self, "light_on",
                                                             self.var_light.get()))
        self.hands_only = True
        self.var_hands_only.trace_add("write", lambda *a: setattr(self, "hands_only",
                                                                  self.var_hands_only.get()))
        self.running = True
        self.listener = None
        threading.Thread(target=self._prepare_listener, daemon=True).start()
        self.show_mode(1)
        threading.Thread(target=self._worker, daemon=True).start()
        self.loop_camera()
        self.loop_avatar()
        self.loop_stt()

    def toggle_mute(self):
        """Modul silențios: aplicația nu mai vorbește (textul apare în continuare)."""
        muted = not speech_output.MUTED
        speech_output.set_muted(muted)
        self.btn_mute.configure(text="🔇  Mod silențios" if muted else "🔊  Sunet pornit")
        set_color(self.btn_mute, YELLOW if muted else CARD_OFF)
        self.btn_mute.configure(fg="#000000" if muted else FG)

    # =====================================================================
    # Partea de sus: titlul + cele două butoane mari pentru moduri
    # =====================================================================
    def _build_header(self):
        top = tk.Frame(self.root, bg=BG)
        top.pack(fill="x", padx=16, pady=(12, 6))
        tk.Label(top, text="Traducător bidirecțional  •  limbaj mimico-gestual",
                 font=F_TITLE, bg=BG, fg=FG).pack(side="left")
        # modul silențios: un singur clic oprește toată vocea aplicației
        self.btn_mute = button(top, "🔊  Sunet pornit", self.toggle_mute, CARD_OFF, FG, F_TXT)
        self.btn_mute.pack(side="right")
        bar = tk.Frame(self.root, bg=BG)
        bar.pack(fill="x", padx=16, pady=(0, 8))
        self.cards = {}
        for mode, title, sub in (
            (1, "✋  Eu fac semne", "Semnele mele devin text și voce"),
            (2, "Aa  Eu vorbesc sau scriu", "Cuvintele mele devin semne"),
        ):
            card = tk.Frame(bar, bg=CARD_OFF, cursor="hand2", padx=18, pady=10)
            card.pack(side="left", fill="x", expand=True, padx=(0 if mode == 1 else 8, 0))
            t = tk.Label(card, text=title, font=F_MID, bg=CARD_OFF, fg=FG, cursor="hand2")
            s = tk.Label(card, text=sub, font=F_SMALL, bg=CARD_OFF, fg=MUTED, cursor="hand2")
            t.pack(anchor="w")
            s.pack(anchor="w")
            for w in (card, t, s):                    # click oriunde pe card
                w.bind("<Button-1>", lambda e, m=mode: self.show_mode(m))
            self.cards[mode] = (card, t, s)

    # =====================================================================
    # Modul 1: Eu fac semne
    # =====================================================================
    def _build_mode1(self):
        self.m1 = tk.Frame(self.root, bg=BG)

        left = tk.Frame(self.m1, bg=BG)
        left.pack(side="left", padx=(16, 12))
        self.video = tk.Label(left, bg="#000000")
        self.video.pack()
        self.lbl_hand = tk.Label(left, text="", font=F_MID, bg=BG, fg=MUTED)
        self.lbl_hand.pack(anchor="w", pady=(6, 0))

        side = tk.Frame(self.m1, bg=PANEL, padx=18, pady=16)
        side.pack(side="left", fill="both", expand=True, padx=(0, 16))

        # comutator: cuvinte (semne cu mișcare) sau litere (pentru nume)
        seg = tk.Frame(side, bg=PANEL)
        seg.pack(fill="x", pady=(0, 12))
        self.btn_words = button(seg, "Cuvinte", lambda: self.set_sub("words"),
                                YELLOW, "#000000", F_TXT)
        self.btn_words.pack(side="left", fill="x", expand=True, padx=(0, 3))
        self.btn_letters = button(seg, "Litere (pentru nume)",
                                  lambda: self.set_sub("letters"), CARD_OFF, FG, F_TXT)
        self.btn_letters.pack(side="left", fill="x", expand=True, padx=(3, 0))

        tk.Label(side, text="Semnul văzut acum", font=F_TXT, bg=PANEL, fg=MUTED).pack(anchor="w")
        self.lbl_current = tk.Label(side, text="—", font=F_BIG, bg=PANEL, fg=GREEN)
        self.lbl_current.pack(anchor="w")
        # bara de siguranță: cât de sigur e modelul (0–100%)
        self.conf_bar = tk.Canvas(side, height=14, bg="#2c3743", highlightthickness=0)
        self.conf_bar.pack(fill="x", pady=(2, 14))

        tk.Label(side, text="Mesajul tău", font=F_TXT, bg=PANEL, fg=MUTED).pack(anchor="w")
        box = tk.Frame(side, bg="#0c1014", padx=12, pady=10)
        box.pack(fill="x", pady=(2, 12))
        self.lbl_sentence = tk.Label(box, text="", font=F_BIG, bg="#0c1014", fg=YELLOW,
                                     wraplength=470, justify="left", anchor="nw", height=2)
        self.lbl_sentence.pack(fill="x")

        # „Ai vrut să spui?”: când semnul nu e destul de sigur, propunem 2–3 cuvinte;
        # un clic îl adaugă, fără să mai repeți semnul
        self.suggest_row = tk.Frame(side, bg=PANEL)
        self.suggest_row.pack(fill="x", pady=(0, 8))
        self.suggest_until = 0.0

        # butonul „spațiu” apare doar în modul Litere
        self.space_slot = tk.Frame(side, bg=PANEL)
        self.space_slot.pack(fill="x")
        self.btn_space = button(self.space_slot, "␣  Gata cuvântul (spațiu)",
                                self.commit_spelling, GREEN)

        button(side, "▶  Citește mesajul cu voce", self.read_sentence).pack(fill="x", pady=4)
        row = tk.Frame(side, bg=PANEL)
        row.pack(fill="x", pady=4)
        button(row, "↶  Anulează ultimul", self.undo_word, BLUE).pack(
            side="left", fill="x", expand=True, padx=(0, 4))
        button(row, "✖  Șterge tot", self.clear_sentence, RED).pack(
            side="left", fill="x", expand=True, padx=(4, 0))

        self.var_autovoice = tk.BooleanVar(value=True)
        self.var_light = tk.BooleanVar(value=False)
        self.var_hands_only = tk.BooleanVar(value=True)
        for text, var in (("Rostește fiecare cuvânt imediat", self.var_autovoice),
                          ("Corecție lumină (dacă e întuneric)", self.var_light),
                          ("Arată doar mâinile (ascunde fața și camera)", self.var_hands_only)):
            tk.Checkbutton(side, text=text, variable=var, font=F_TXT, bg=PANEL, fg=FG,
                           selectcolor="#2c3743", activebackground=PANEL,
                           activeforeground=FG, cursor="hand2").pack(anchor="w", pady=(6, 0))

        self.lbl_tip = tk.Label(side, text="", font=F_SMALL, bg=PANEL, fg=MUTED)
        self.lbl_tip.pack(anchor="w", side="bottom")
        self.lbl_ms = tk.Label(side, text="", font=F_SMALL, bg=PANEL, fg=MUTED)
        self.lbl_ms.pack(anchor="w", side="bottom")

    # =====================================================================
    # Modul 2: Eu vorbesc sau scriu
    # =====================================================================
    def _build_mode2(self):
        self.m2 = tk.Frame(self.root, bg=BG)

        left = tk.Frame(self.m2, bg=PANEL, padx=18, pady=16, width=500)
        left.pack(side="left", fill="both", padx=(16, 12))
        left.pack_propagate(False)

        tk.Label(left, text="Scrie mesajul", font=F_TXT, bg=PANEL, fg=MUTED).pack(anchor="w")
        self.entry = tk.Entry(left, font=("Segoe UI", 22), bg="#0c1014", fg=FG,
                              insertbackground=FG, relief="flat")
        self.entry.pack(fill="x", pady=(2, 8), ipady=8)
        self.entry.bind("<Return>", lambda e: self.show_signs())

        row = tk.Frame(left, bg=PANEL)
        row.pack(fill="x", pady=4)
        button(row, "Arată semnele  →", self.show_signs).pack(
            side="left", fill="x", expand=True, padx=(0, 4))
        button(row, "↻  Repetă", self.replay, BLUE).pack(side="left", padx=(4, 0))
        # viteza avatarului: normală sau la jumătate (pentru cine învață semnele)
        self.avatar_speed = 1.0
        self.btn_speed = button(left, "Viteza semnelor: normală", self.toggle_speed,
                                CARD_OFF, FG, F_TXT)
        self.btn_speed.pack(fill="x", pady=(4, 0))
        # avatar 3D (randat în Blender) sau 2D (desenat în aplicație)
        if self.avatar.has3d:
            self.btn_style = button(left, "Avatar: 3D", self.toggle_style, CARD_OFF, FG, F_TXT)
            self.btn_style.pack(fill="x", pady=(4, 0))

        tk.Label(left, text="sau", font=F_TXT, bg=PANEL, fg=MUTED).pack(pady=4)
        self.btn_mic = button(left, "●  Apasă și vorbește", self.start_listening, GREEN)
        self.btn_mic.pack(fill="x", pady=4)

        tk.Label(left, text="Mesaje rapide (apasă pe ele)", font=F_TXT, bg=PANEL,
                 fg=MUTED).pack(anchor="w", pady=(14, 4))
        quick = tk.Frame(left, bg=PANEL)
        quick.pack(fill="x")
        for i, text in enumerate(self._quick_phrases()):
            b = button(quick, text, lambda t=text: self.say_and_show(t),
                       CARD_OFF, FG, F_TXT)
            b.grid(row=i // 3, column=i % 3, sticky="ew", padx=3, pady=3)
            quick.grid_columnconfigure(i % 3, weight=1)

        self.lbl_status = tk.Label(left, text="", font=F_TXT, bg=PANEL, fg=YELLOW,
                                   wraplength=450, justify="left")
        self.lbl_status.pack(anchor="w", pady=12)

        self.avatar_view = tk.Label(self.m2, bg="#000000")
        self.avatar_view.pack(side="left", padx=(0, 16))

    def _quick_phrases(self):
        """Butoane pentru cele mai utile semne (doar cele pe care avatarul le știe)."""
        return [ROMANA.get(s, s.title()) for s in QUICK if s in self.avatar.signs]

    # =====================================================================
    # Schimbarea modului
    # =====================================================================
    def show_mode(self, mode):
        self.mode = mode
        for frame in (self.m1, self.m2):
            frame.pack_forget()
        {1: self.m1, 2: self.m2}[mode].pack(fill="both", expand=True, pady=(0, 12))
        for m, (card, t, s) in self.cards.items():
            on = m == mode
            for w in (card, t, s):
                w.configure(bg=YELLOW if on else CARD_OFF)
            t.configure(fg="#000000" if on else FG)
            s.configure(fg="#333333" if on else MUTED)
        if mode == 2:
            self.entry.focus_set()
            if self.avatar_frames is None and not self.last_text:
                self._show_image(self.avatar_view, self.avatar.idle_frame())
        self._reset_recognizers()
        self.set_sub(self.sub)

    def set_sub(self, sub):
        """Comută între recunoașterea de cuvinte și cea de litere."""
        self.sub = sub
        on, off = (self.btn_words, self.btn_letters) if sub == "words" else \
            (self.btn_letters, self.btn_words)
        set_color(on, YELLOW)
        on.configure(fg="#000000")
        set_color(off, CARD_OFF)
        off.configure(fg=FG)
        if sub == "letters":
            self.btn_space.pack(fill="x", pady=(0, 4))
            self.lbl_tip.configure(
                text="Sfat: ține fiecare literă o clipă. Litere: "
                     + " ".join(self.letters.labels))
        else:
            self.commit_spelling()
            self.btn_space.pack_forget()
            self.lbl_tip.configure(text="Sfat: fă un semn, apoi coboară mâna o clipă.")
        self.lbl_current.configure(text="—")
        self._reset_recognizers()

    # =====================================================================
    # Modul 1: logica
    # =====================================================================
    def _reset_recognizers(self):
        """Cerem firul de recunoaștere să înceapă de la zero (el face reset-ul,
        ca să nu modificăm modelele în timp ce le folosește)."""
        self.reset_pending = True

    def _worker(self):
        """FIR SEPARAT: citește camera și rulează MediaPipe + modelele.
        Fereastra (firul principal) doar afișează rezultatele, deci rămâne
        fluidă chiar dacă recunoașterea durează 50–60 ms pe un laptop pe baterie."""
        while self.running:
            mode = self.mode
            ok, frame = self.cap.read()
            if not ok or mode == 2:
                time.sleep(0.01)
                continue
            if self.reset_pending:
                self.reset_pending = False
                self.recognizer.reset()
                self.letters.reset()
            sub = self.sub
            rec = self.recognizer if sub == "words" else self.letters
            rec.lighting = self.light_on
            frame, info = rec.process(cv2.flip(frame, 1))
            if self.hands_only:
                # confidențialitate: rămân vizibile doar mâinile (cu punctele lor)
                frame = only_hands(frame, rec.last_hands)
                if not rec.last_hands:
                    cv2.putText(frame, "Ridica mana in fata camerei", (130, 245),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (150, 160, 170), 2, cv2.LINE_AA)
            info.update(mode=mode, sub=sub)
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            self.results.put((img, info))

    def loop_camera(self):
        """Firul principal: preia rezultatele gata calculate și le afișează."""
        last = None
        while True:
            try:
                img, info = self.results.get_nowait()
            except queue.Empty:
                break
            if info["mode"] != self.mode:
                continue                          # rezultat dintr-un mod părăsit
            if self.mode == 1 and info["sub"] == self.sub:
                self._mode1_info(info)
            last = img
        if last is not None:
            label = self.video
            photo = ImageTk.PhotoImage(last)
            label.configure(image=photo, width=photo.width(), height=photo.height())
            label.image = photo
        self.root.after(15, self.loop_camera)

    def _mode1_info(self, info):
        """Modul 1: actualizează etichetele și mesajul după un cadru recunoscut."""
        if info["hands"]:
            self.lbl_hand.configure(text="✋  Mâna e vizibilă", fg=GREEN)
        else:
            self.lbl_hand.configure(text="Nu văd mâna — ridic-o în fața camerei", fg=MUTED)
        if info["current"] != "-":
            name = "nimic" if info["current"] == "NIMIC" else \
                ROMANA.get(info["current"], info["current"])
            self.lbl_current.configure(text=name)
            self._draw_confidence(info["confidence"], info["current"] != "NIMIC")

        if info.get("candidates"):
            self._show_suggestions(info["candidates"])
        elif self.suggest_until and time.perf_counter() > self.suggest_until:
            self._show_suggestions([])
        if info.get("new_word"):
            self._show_suggestions([])
            self._add_word(info["new_word"])
        if info.get("new_letter"):
            self.spelling += info["new_letter"]
            self._update_sentence()
            if self.var_autovoice.get():
                speak(info["new_letter"])
        self.lbl_ms.configure(text=f"Timp de procesare: {info['ms']:.0f} ms/cadru")

    def _show_suggestions(self, candidates):
        """Butoanele „Ai vrut să spui?” (dispar după 8 s sau la un cuvânt nou)."""
        for w in self.suggest_row.winfo_children():
            w.destroy()
        self.suggest_until = time.perf_counter() + 8 if candidates else 0.0
        if not candidates:
            return
        tk.Label(self.suggest_row, text="Ai vrut să spui?", font=F_TXT, bg=PANEL,
                 fg=MUTED).pack(side="left", padx=(0, 6))
        for word, p in candidates:
            button(self.suggest_row, f"{ROMANA.get(word, word)}  {p * 100:.0f}%",
                   lambda w=word: (self._show_suggestions([]), self._add_word(w)),
                   CARD_OFF, FG, F_TXT).pack(side="left", padx=3)

    def _add_word(self, word):
        """Adaugă un cuvânt la mesaj (recunoscut sau ales din propuneri)."""
        self.commit_spelling()
        self.sentence.append((ROMANA.get(word, word), spoken(word, ROMANA.get(word, word))))
        self._update_sentence()
        if self.var_autovoice.get():
            speak(spoken(word, ROMANA.get(word, word)))

    def _draw_confidence(self, conf, is_sign):
        self.conf_bar.delete("all")
        w = self.conf_bar.winfo_width()
        color = GREEN if conf >= 0.80 and is_sign else MUTED
        self.conf_bar.create_rectangle(0, 0, int(w * conf), 14, fill=color, width=0)

    def commit_spelling(self):
        """Cuvântul scris literă cu literă devine un cuvânt al mesajului."""
        if self.spelling:
            word = self.spelling.capitalize()
            self.sentence.append((word, word.lower()))
            self.spelling = ""
            self._update_sentence()

    def _update_sentence(self):
        parts = [shown for shown, _ in self.sentence]
        if self.spelling:
            parts.append(self.spelling + "_")    # „_” = se scrie încă
        self.lbl_sentence.configure(text=" ".join(parts))

    def read_sentence(self):
        parts = [spoken for _, spoken in self.sentence]
        if self.spelling:
            parts.append(self.spelling.lower())
        if parts:
            speak(" ".join(parts), interrupt=True)
        else:
            # mesaj gol: spunem asta (și pe ecran), ca să se vadă că vocea merge
            self.lbl_tip.configure(text="Mesajul e gol: fă întâi câteva semne.")
            speak("Mesajul este gol" if speech_ro() else "The message is empty",
                  interrupt=True)

    def undo_word(self):
        if self.spelling:
            self.spelling = self.spelling[:-1]   # în modul Litere: ultima literă
        elif self.sentence:
            self.sentence.pop()
        self._update_sentence()
        self._reset_recognizers()

    def clear_sentence(self):
        self.sentence.clear()
        self.spelling = ""
        self._reset_recognizers()
        self._update_sentence()

    # =====================================================================
    # Modul 2: logica
    # =====================================================================
    def say_and_show(self, text):
        """Mesaj rapid: îl punem în căsuță și arătăm semnele."""
        self.entry.delete(0, "end")
        self.entry.insert(0, text)
        self.show_signs(text)

    def show_signs(self, text=None):
        text = (text if text is not None else self.entry.get()).strip()
        if not text:
            self.lbl_status.configure(text="Scrie mai întâi un mesaj.")
            return
        self.last_text = text
        # cadrele se desenează pe rând, în timp ce sunt afișate (generator),
        # deci avatarul pornește imediat, oricât de lung e mesajul
        self.avatar_frames = self.avatar.render_message(text)
        self.avatar_t0, self.avatar_shown = time.perf_counter(), 0
        missing = [shown for _, sign, shown in tokens_with_display(text)
                   if sign not in self.avatar.signs]
        msg = f"Se arată: „{text}”"
        if missing:
            msg += f"\nArătate literă cu literă: {', '.join(missing)}"
        self.lbl_status.configure(text=msg)

    def replay(self):
        if self.last_text:
            self.show_signs(self.last_text)

    def toggle_style(self):
        """Comută avatarul între 3D (Blender) și 2D (desenat)."""
        self.avatar.use3d = not self.avatar.use3d
        self.btn_style.configure(text="Avatar: 3D" if self.avatar.use3d else "Avatar: 2D")
        if self.last_text:
            self.show_signs(self.last_text)
        else:
            self._show_image(self.avatar_view, self.avatar.idle_frame())

    def toggle_speed(self):
        """Comută viteza avatarului între normal și jumătate (lent)."""
        self.avatar_speed = 0.5 if self.avatar_speed == 1.0 else 1.0
        self.btn_speed.configure(text="Viteza semnelor: lentă (½)" if self.avatar_speed < 1
                                 else "Viteza semnelor: normală")
        if self.avatar_frames is not None:      # păstrăm locul din animație
            self.avatar_t0 = time.perf_counter() - self.avatar_shown / (30 * self.avatar_speed)

    def loop_avatar(self):
        """Animația merge după CEAS: la fiecare pas calculăm câte cadre ar fi
        trebuit arătate până acum (30 pe secundă) și sărim peste cele rămase
        în urmă. Așa semnul are mereu viteza reală, chiar dacă fereastra
        reușește să afișeze mai puține cadre pe secundă."""
        if self.avatar_frames is not None and self.mode == 2:
            due = int((time.perf_counter() - self.avatar_t0) * 30 * self.avatar_speed) + 1
            frame = None
            while self.avatar_shown < due:
                nxt = next(self.avatar_frames, None)
                if nxt is None:
                    self.avatar_frames = None    # mesaj terminat: rămâne ultimul cadru
                    break
                frame = nxt
                self.avatar_shown += 1
            if frame is not None:
                self._show_image(self.avatar_view, frame)
        self.root.after(10, self.loop_avatar)

    def start_listening(self):
        if self.listening:
            return
        self.listening = True
        self.btn_mic.configure(text="●  Ascult... vorbește acum", state="disabled")
        set_color(self.btn_mic, RED)
        self.lbl_status.configure(text="Ascult... vorbește acum")
        self.mic_level = 0.0
        threading.Thread(target=self._listen_worker, daemon=True).start()

    def _prepare_listener(self):
        """La pornirea aplicației (în fundal): alegem microfonul și măsurăm
        zgomotul din cameră o singură dată, cât nu vorbește nimeni. Înainte se
        măsura la fiecare apăsare, iar dacă vorbeai imediat pragul ieșea prea mare."""
        try:
            com_init()
            from speech_to_text import SpeechListener
            self.listener = SpeechListener()
        except Exception as e:
            self.listener_error = str(e)

    def _listen_worker(self):
        """Rulează în alt fir, ca fereastra să nu se blocheze cât ascultăm."""
        try:
            com_init()
            if getattr(self, "listener", None) is None:
                self._prepare_listener()
            if getattr(self, "listener", None) is None:
                raise RuntimeError(getattr(self, "listener_error", "microfon negăsit"))
            text = self.listener.listen_once(
                on_level=lambda v: setattr(self, "mic_level", v))
            self.stt_queue.put(("ok", text))
        except Exception as e:                      # microfon lipsă, internet etc.
            self.stt_queue.put(("err", str(e)))

    def loop_stt(self):
        if self.listening:
            # indicatorul de volum: arată că microfonul chiar te aude
            n = int(getattr(self, "mic_level", 0.0) * 12)
            self.lbl_status.configure(text="Ascult... vorbește acum\nVolum: "
                                      + "▮" * n + "▯" * (12 - n))
        try:
            kind, text = self.stt_queue.get_nowait()
            self.listening = False
            self.btn_mic.configure(text="●  Apasă și vorbește", state="normal")
            set_color(self.btn_mic, GREEN)
            if kind == "err":
                self.lbl_status.configure(text=f"Problemă cu microfonul: {text}")
            elif not text:
                self.lbl_status.configure(
                    text="Nu am auzit nimic. Verifică microfonul sau scrie mesajul.")
            else:
                self.say_and_show(text)
        except queue.Empty:
            pass
        self.root.after(100, self.loop_stt)

    # =====================================================================
    # Comun
    # =====================================================================
    def _show_image(self, label, bgr):
        img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        label.configure(image=img, width=img.width(), height=img.height())
        label.image = img          # păstrăm referința, altfel imaginea dispare

    def close(self):
        self.running = False
        self.cap.release()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
