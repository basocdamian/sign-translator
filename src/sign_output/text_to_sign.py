"""Text -> semne: un avatar 2D arată semnele pentru un text.

Cum funcționează:
1. Textul (în română sau engleză) e "curățat": litere mici, fără diacritice.
2. Fiecare cuvânt sau expresie e căutat în DICTIONAR (de ex. "multumesc" -> THANKYOU).
3. Pentru fiecare semn găsit, luăm din data/sequences/<SEMN>/ înregistrarea cea
   mai "tipică" (cea mai apropiată de media tuturor exemplelor).
4. Desenăm un personaj (cap, corp, brațe) și mâinile lui, cadru cu cadru, după
   punctele înregistrate: acesta e avatarul 2D. Cotul e calculat geometric
   (cinematică inversă cu 2 segmente), ca brațul să pară natural.
5. Cuvintele fără semn sunt arătate literă cu literă (dactilologie).
6. Jos apar subtitrări cu tot mesajul; cuvântul arătat acum e evidențiat.

Folosire din alt fișier:
    from text_to_sign import SignAvatar
    avatar = SignAvatar()
    for frame in avatar.render_message("Bună ziua, Ana"):   # câte un cadru
        ...

Test rapid (din folderul sign-translator):
    venv\\Scripts\\python.exe src\\sign_output\\text_to_sign.py
"""
import glob
import os
import unicodedata

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Expresie (fără diacritice, litere mici) -> semnul ASL din data/sequences
DICTIONAR = {
    "buna ziua": "HELLO",
    "buna": "HELLO",
    "salut": "HELLO",
    "hello": "HELLO",
    "hi": "HELLO",
    "multumesc": "THANKYOU",
    "mersi": "THANKYOU",
    "thank you": "THANKYOU",
    "thanks": "THANKYOU",
    "da": "YES",
    "yes": "YES",
    "nu": "NO",
    "no": "NO",
    "te rog": "PLEASE",
    "va rog": "PLEASE",
    "please": "PLEASE",
    "imi pare rau": "SORRY",
    "scuze": "SORRY",
    "scuzati": "SORRY",
    "sorry": "SORRY",
    "ajutor": "HELP",
    "ajutati ma": "HELP",
    "ajuta ma": "HELP",
    "help": "HELP",
    "apa": "WATER",
    "water": "WATER",
    "mancare": "EAT",
    "mananc": "EAT",
    "a manca": "EAT",
    "eat": "EAT",
    "food": "EAT",
    # cuvinte adăugate din setul public Google ISLR (Kaggle)
    "unde": "WHERE", "where": "WHERE",
    "cine": "WHO", "who": "WHO",
    "de ce": "WHY", "why": "WHY",
    "asteapta": "WAIT", "asteptati": "WAIT", "un moment": "WAIT", "wait": "WAIT",
    "gata": "FINISH", "am terminat": "FINISH", "terminat": "FINISH", "finish": "FINISH",
    "a bea": "DRINK", "beau": "DRINK", "bea": "DRINK", "bautura": "DRINK", "drink": "DRINK",
    "foame": "HUNGRY", "flamand": "HUNGRY", "hungry": "HUNGRY",
    "sete": "THIRSTY", "insetat": "THIRSTY", "thirsty": "THIRSTY",
    "bine": "FINE", "fine": "FINE",
    "bolnav": "SICK", "bolnava": "SICK", "sick": "SICK",
    "durere": "HURT", "doare": "HURT", "ma doare": "HURT", "hurt": "HURT", "pain": "HURT",
    "toaleta": "TOILET", "wc": "TOILET", "toilet": "TOILET",
    "acasa": "HOME", "home": "HOME",
    "merg": "GO", "mergem": "GO", "a merge": "GO", "go": "GO",
}

# vocabularul suplimentar al avatarului (~230 de cuvinte din setul Kaggle);
# cuvintele de mai sus au prioritate dacă apar în ambele liste
from vocabulary_kaggle import LABEL_RO as _EXTRA_RO, WORDS as _EXTRA_WORDS  # noqa: E402
for _w, _lab in _EXTRA_WORDS.items():
    DICTIONAR.setdefault(_w, _lab)

# Cuvinte de legătură care NU se semnează (în limbajul semnelor se omit, așa
# cum „e” din „Unde e toaleta?” nu are semn propriu). Se caută după ce au fost
# încercate expresiile din dicționar („am terminat”, „a bea” rămân semne).
SKIP_WORDS = {"e", "este", "sunt", "esti", "mi", "imi", "ma", "te", "se", "si",
              "la", "pe", "in", "din", "cu", "un", "o", "a", "al", "ai", "am", "are",
              "eu", "tu", "el", "ea", "noi", "voi", "ei", "ele", "sau", "ca", "ce",
              "is", "the", "an", "to", "i", "am", "are", "sa", "de", "ca", "iar"}

# Numele semnelor în română, pentru eticheta de sus
SIGN_RO = {"HELLO": "Bună ziua", "THANKYOU": "Mulțumesc", "YES": "Da",
           "NO": "Nu", "PLEASE": "Te rog", "SORRY": "Îmi pare rău",
           "HELP": "Ajutor", "WATER": "Apă", "EAT": "Mâncare",
           "WHERE": "Unde?", "WHO": "Cine?", "WHY": "De ce?", "WAIT": "Așteaptă",
           "FINISH": "Gata", "DRINK": "A bea", "HUNGRY": "Foame", "THIRSTY": "Sete",
           "FINE": "Bine", "SICK": "Bolnav", "HURT": "Durere", "TOILET": "Toaletă",
           "HOME": "Acasă", "GO": "A merge"}
for _lab, _ro in _EXTRA_RO.items():
    SIGN_RO.setdefault(_lab, _ro)

W, H = 640, 480        # scena (aceeași mărime ca imaginea camerei la înregistrare)
BAR = 60               # bara de subtitrare de sub scenă
FPS = 30               # cadre pe secundă la afișare
REC_FPS = 18.7         # cadre pe secundă la înregistrarea semnelor (măsurat)
SMOOTH = 5             # netezirea mișcării: media pe 5 cadre vecine
TRANS = 8              # cadre de tranziție între semne (~0,27 s)
TRANS_LETTER = 6       # cadre de tranziție între litere
SS = 2                 # desenăm de 2 ori mai mare și micșorăm: margini netede

# culori (BGR)
BG_TOP, BG_BOTTOM = (48, 36, 27), (30, 22, 16)
SKIN, SKIN_DARK = (150, 180, 222), (95, 120, 160)
SHIRT, SHIRT_DARK = (118, 82, 46), (90, 62, 34)      # corpul
SLEEVE = (168, 120, 72)                              # mânecile, mai deschise
HAIR = (45, 50, 60)
BAR_BG = (20, 16, 12)

# corpul personajului (coordonate relative la scenă)
HEAD_C, HEAD_R = (0.47, 0.25), 0.105
SHOULDER_Y, SHOULDER_DX = 0.50, 0.16
UPPER_ARM, FOREARM = 0.28, 0.28           # lungimi (din înălțimea scenei)
PALM_LEN = 0.10                            # lungimea palmei (din înălțimea scenei)
FINGERS = [[0, 1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]
PALM = [0, 1, 5, 9, 13, 17]


def _font(size, bold=False):
    name = "segoeuib.ttf" if bold else "segoeui.ttf"
    for path in (os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts", name), name):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


FONT_SUB = _font(28 * SS)
FONT_SUB_B = _font(28 * SS, bold=True)
FONT_CHIP = _font(20 * SS, bold=True)
FONT_LETTER = _font(90 * SS, bold=True)
FONT_HINT = _font(17 * SS)


def clean(text):
    """Litere mici, fără diacritice și fără semne de punctuație."""
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    text = "".join(c if c.isalnum() else " " for c in text)
    return " ".join(text.split())


def text_to_tokens(text):
    """Împarte textul în semne. Caută întâi expresiile lungi ("buna ziua"),
    apoi cuvintele simple. Întoarce o listă de (text_curățat, SEMN sau None)."""
    return [(t, s) for t, s, _ in tokens_with_display(text)]


def tokens_with_display(text):
    """Ca text_to_tokens, dar păstrează și textul ORIGINAL (cu diacritice)
    al fiecărui semn, pentru subtitrări: (text_curățat, SEMN, text_original)."""
    originals = text.split()
    words, owner = [], []                  # cuvântul curățat și din ce cuvânt original vine
    for k, w in enumerate(originals):
        for part in clean(w).split():
            words.append(part)
            owner.append(k)
    tokens, i = [], 0
    while i < len(words):
        for n in (3, 2, 1):
            phrase = " ".join(words[i:i + n])
            if len(words[i:i + n]) == n and (phrase in DICTIONAR or n == 1):
                if n == 1 and phrase not in DICTIONAR and phrase in SKIP_WORDS:
                    i += 1                         # cuvânt de legătură: nu se semnează
                    break
                idx = sorted(set(owner[i:i + n]))
                shown = " ".join(originals[j] for j in idx).strip(".,!?;:\"'„”")
                tokens.append((phrase, DICTIONAR.get(phrase), shown))
                i += n
                break
    return tokens


# ------------------------------------------------------------------ desenare
def _p(x, y):
    """Coordonate relative -> pixeli în imaginea mărită."""
    return int(x * W * SS), int(y * H * SS)


def _ease(t):
    """Pornire și oprire lină (nu bruscă) pentru tranziții: 0 -> 1."""
    return 0.5 - 0.5 * np.cos(np.pi * t)


def prepare_sequence(seq, src_fps=REC_FPS):
    """Pregătește o înregistrare (30 x 132) pentru avatar:
    1. completează cadrele în care MediaPipe n-a văzut mâna (interpolare
       între cadrul de dinainte și cel de după), ca mâna să nu „clipească”;
    2. netezește mișcarea (media pe câteva cadre vecine), ca să nu tremure;
    3. o reeșantionează la viteza REALĂ: înregistrarea a avut ~18,7 cadre/s,
       deci 30 de cadre durează ~1,6 s, nu 1 s.
    Întoarce un tablou (cadre, 132); NaN = mâna nu apare în acel cadru."""
    seq = np.asarray(seq, dtype=float)
    n = len(seq)
    n_out = int(round((n - 1) / src_fps * FPS)) + 1
    t_out = np.linspace(0, n - 1, n_out)
    out = np.full((n_out, seq.shape[1]), np.nan)
    for side in (0, 66):
        part = seq[:, side:side + 66]
        present = np.flatnonzero(np.any(part != 0, axis=1))
        if len(present) == 0:
            continue
        a, b = present[0], present[-1]
        t = np.arange(a, b + 1)
        filled = np.stack([np.interp(t, present, part[present, c]) for c in range(66)], axis=1)
        if len(filled) >= 3:                       # netezire (media mobilă)
            k = min(SMOOTH, len(filled) | 1)
            pad = np.pad(filled, ((k // 2, k // 2), (0, 0)), mode="edge")
            kernel = np.ones(k) / k
            filled = np.stack([np.convolve(pad[:, c], kernel, mode="valid")
                               for c in range(66)], axis=1)
        inside = (t_out >= a) & (t_out <= b)
        for c in range(66):
            out[inside, side + c] = np.interp(t_out[inside], t, filled[:, c])
    return out


def _lerp_pose(p, q, t):
    """Amestecă două poziții ale mâinii (puncte + adâncime)."""
    return (p[0] * (1 - t) + q[0] * t, p[1] * (1 - t) + q[1] * t)


def _elbow(shoulder, wrist, a, b, outward=0.0):
    """Cinematică inversă cu 2 segmente: unde e cotul, știind umărul,
    încheietura și lungimile brațului și antebrațului. Dintre cele două
    soluții posibile alegem cotul de jos și spre exterior (outward = +1 pentru
    brațul din dreapta imaginii, -1 pentru cel din stânga), ca la un om."""
    s, w = np.array(shoulder, float), np.array(wrist, float)
    d = np.linalg.norm(w - s)
    if d < 1e-6:
        return s + [0, a]
    if d > a + b:                          # prea departe: întindem brațul
        w = s + (w - s) / d * (a + b) * 0.999
        d = a + b - 1e-3
    u = (w - s) / d
    n = np.array([-u[1], u[0]])
    x = (a * a - b * b + d * d) / (2 * d)
    h = np.sqrt(max(a * a - x * x, 0.0))
    c1, c2 = s + u * x + n * h, s + u * x - n * h
    score = lambda c: c[1] + 0.5 * outward * c[0]      # jos + puțin spre exterior
    return c1 if score(c1) > score(c2) else c2


CACHE = os.path.join("data", "avatar_cache.pkl")
CACHE_VERSION = 2      # 2: semnele proprii așezate pe corp ca cele din Kaggle


class SignAvatar:
    def __init__(self, data_dir="data/sequences"):
        # Pregătirea celor ~245 de semne durează câteva secunde, așa că
        # rezultatul se salvează (data/avatar_cache.pkl) și se refolosește la
        # pornirile următoare, cât timp fișierele cu date nu se schimbă.
        import pickle
        sources = sorted(glob.glob(os.path.join(data_dir, "*", "*.npy"))
                         + glob.glob(os.path.join("data", "external", "kaggle*", "*.npz"))
                         + glob.glob(os.path.join("data", "letters", "*", "*.csv")))
        # versiunea pregătirii: dacă se schimbă felul în care sunt pregătite
        # semnele, cache-ul vechi nu mai e folosit
        signature = [("versiune", CACHE_VERSION)] + [(p, os.path.getmtime(p)) for p in sources]
        cached = None
        if os.path.exists(CACHE):
            try:
                with open(CACHE, "rb") as f:
                    cached = pickle.load(f)
            except Exception:
                cached = None
        # în aplicația .exe datele brute (Kaggle, înregistrări) nu sunt incluse:
        # atunci folosim direct semnele gata pregătite din cache
        if cached and (cached.get("signature") == signature or not sources):
            self.signs, self.sign_anim, self.letters = cached["data"]
        else:
            self._load_data(data_dir)
            try:
                with open(CACHE, "wb") as f:
                    pickle.dump({"signature": signature,
                                 "data": (self.signs, self.sign_anim, self.letters)}, f)
            except OSError:
                pass
        self._setup_drawing()

    def _load_data(self, data_dir):
        # pentru fiecare semn păstrăm o singură înregistrare: cea mai tipică
        self.signs = {}
        for folder in glob.glob(os.path.join(data_dir, "*")):
            name = os.path.basename(folder)
            files = glob.glob(os.path.join(folder, "*.npy"))
            if name == "NIMIC" or not files:
                continue
            seqs = np.array([np.load(f) for f in files])
            mean = seqs.mean(axis=0)
            dist = [np.linalg.norm(s - mean) for s in seqs]
            self.signs[name] = seqs[int(np.argmin(dist))]
        own = dict(self.signs)

        # Semnele din Kaggle sunt așezate pe corpul avatarului după nasul și umerii
        # persoanei (_to_avatar_body). Înregistrările proprii NU au aceste repere:
        # poziția mâinii era cea din imaginea camerei, iar pentru că persoana stătea
        # departe de cameră, mâinile ajungeau prea jos (Mulțumesc la talie, nu la
        # bărbie). De aceea: dacă un semn există și în Kaggle, folosim varianta
        # Kaggle; semnele doar proprii sunt mutate cu o corecție calculată
        # comparând semnele comune (vezi _own_to_body).
        self.signs, self.sign_anim, src = {}, {}, {}
        kaggle_files = (glob.glob(os.path.join("data", "external", "kaggle", "*.npz"))
                        + glob.glob(os.path.join("data", "external", "kaggle_avatar", "*.npz")))
        for f in kaggle_files:
            name = os.path.splitext(os.path.basename(f))[0]
            best = self._typical_kaggle(np.load(f))
            if best is not None and name not in self.signs:
                self.signs[name] = best
                self.sign_anim[name] = prepare_sequence(best, src_fps=30.0)
        fit = self._own_to_body(own)
        for name, s in own.items():
            if name in self.signs:
                continue
            s = s.copy()
            for side in (0, 66):
                present = np.any(s[:, side:side + 66] != 0, axis=1)
                for j, (a, b) in enumerate(fit):
                    s[present, side + 63 + j] = a * s[present, side + 63 + j] + b
            self.signs[name] = s
            self.sign_anim[name] = prepare_sequence(s)

        # literele ASL (forma mâinii, 63 de numere): pentru cuvintele fără semn
        self.letters = {}
        by_letter = {}
        for f in glob.glob(os.path.join("data", "letters", "*", "*.csv")):
            letter = os.path.splitext(os.path.basename(f))[0]
            rows = np.loadtxt(f, delimiter=",", ndmin=2)
            by_letter.setdefault(letter, []).append(rows)
        for letter, parts in by_letter.items():
            rows = np.concatenate(parts)
            mean = rows.mean(axis=0)
            self.letters[letter] = rows[int(np.argmin(
                np.linalg.norm(rows - mean, axis=1)))]

    def _setup_drawing(self):
        # fundalul (gradient) e același mereu: îl calculăm o singură dată
        g = np.linspace(0, 1, H * SS)[:, None, None]
        self._bg = (np.array(BG_TOP) * (1 - g) + np.array(BG_BOTTOM) * g).astype(np.uint8)
        self._bg = np.repeat(self._bg, W * SS, axis=1)
        self._text_cache = {}
        # fundalul + corpul nu se schimbă: le desenăm o singură dată
        self._still = self._bg.copy()
        self._shoulders = self._body(self._still)
        # avatarul 3D: clipuri randate în Blender (render_avatar3d.py), dacă există
        self.frames3d, self.letters3d, self.rest3d = {}, {}, None
        root3d = os.path.join("data", "avatar3d", "frames")
        for folder in glob.glob(os.path.join(root3d, "*")):
            name = os.path.basename(folder)
            pngs = sorted(glob.glob(os.path.join(folder, "*.png"))
                          + glob.glob(os.path.join(folder, "*.jpg")))
            if name == "letters":
                self.letters3d = {os.path.splitext(os.path.basename(p))[0]: p for p in pngs}
            elif name == "_REST" and pngs:
                self.rest3d = pngs[0]
            elif pngs:
                self.frames3d[name] = pngs
        self.has3d = bool(self.frames3d) and self.rest3d is not None
        self.use3d = self.has3d                 # se poate comuta din aplicație
        self._img_cache = {}

        # unde stau mâinile în repaus (jos, sub marginea imaginii)
        self._rest = {"L": np.array(_p(HEAD_C[0] - SHOULDER_DX - 0.05, 1.04), float),
                      "R": np.array(_p(HEAD_C[0] + SHOULDER_DX + 0.05, 1.04), float)}

    @staticmethod
    def _typical_kaggle(d):
        """Din exemplele Kaggle ale unui cuvânt alegem unul „tipic”: mâna se vede
        în aproape toate cadrele, iar mișcarea e cea mai apropiată de medie."""
        seqs = np.split(d["data"], np.cumsum(d["lengths"])[:-1])
        poses = d["poses"] if "poses" in d else [None] * len(seqs)
        good = []
        for s, ref in zip(seqs, poses):
            if len(s) < 8 or ref is None or np.isnan(ref).any():
                continue
            seen = np.any(s[:, 66:] != 0, axis=1).mean()      # mâna dreaptă (dominantă)
            if seen >= 0.9:
                s = SignAvatar._to_avatar_body(s, ref)
                idx = np.linspace(0, len(s) - 1, 16).round().astype(int)
                good.append((s, s[idx].reshape(-1)))
        if not good:
            return None
        flat = np.stack([g[1] for g in good])
        mean = flat.mean(axis=0)
        return good[int(np.argmin(np.linalg.norm(flat - mean, axis=1)))][0]

    def _own_to_body(self, own):
        """Corecția (a, b) pentru x și y ale încheieturii în înregistrările proprii:
        x' = a·x + b. Se calculează prin cele mai mici pătrate, din semnele care
        există și în Kaggle (deja așezate corect): aceeași mișcare, eșantionată în
        16 momente, trebuie să ajungă în același loc față de corp."""
        xs, ys = [], []
        for name, s in own.items():
            k = self.signs.get(name)
            if k is None:
                continue
            for seq, out in ((s, xs), (k, ys)):
                pres = np.any(seq[:, 66:] != 0, axis=1)       # mâna dominantă
                w = seq[pres][:, 66 + 63:66 + 65]
                idx = np.linspace(0, len(w) - 1, 16).round().astype(int)
                out.append(w[idx])
        if not xs:
            return [(1.0, 0.0), (1.0, 0.0)]
        own_w, kag_w = np.concatenate(xs), np.concatenate(ys)
        fit = []
        for j in range(2):
            A = np.stack([own_w[:, j], np.ones(len(own_w))], axis=1)
            a, b = np.linalg.lstsq(A, kag_w[:, j], rcond=None)[0]
            fit.append((float(a), float(b)))
        return fit

    @staticmethod
    def _to_avatar_body(seq, ref):
        """Persoanele din Kaggle au fost filmate de aproape, cu telefonul, deci
        mâinile lor au alte coordonate în imagine. Folosind nasul și umerii
        fiecărei persoane, mutăm încheietura în coordonatele corpului avatarului:
        aceeași poziție față de cap și umeri."""
        nose, ls, rs = ref[0:2], ref[2:4], ref[4:6]
        mid = (ls + rs) / 2
        width = abs(rs[0] - ls[0])
        height = mid[1] - nose[1]
        if width < 1e-3 or height < 1e-3:
            return seq
        out = seq.copy()
        for side in (0, 66):
            present = np.any(seq[:, side:side + 66] != 0, axis=1)
            x, y = seq[present, side + 63], seq[present, side + 64]
            out[present, side + 63] = HEAD_C[0] + (x - nose[0]) * (2 * SHOULDER_DX) / width
            out[present, side + 64] = SHOULDER_Y + (y - mid[1]) * (SHOULDER_Y - HEAD_C[1]) / height
        return out

    # ---------- personajul
    def _body(self, img):
        hx, hy = _p(*HEAD_C)
        r = int(HEAD_R * H * SS)
        sl, sr = _p(HEAD_C[0] - SHOULDER_DX, SHOULDER_Y), _p(HEAD_C[0] + SHOULDER_DX, SHOULDER_Y)
        # corpul: un trapez rotunjit sub umeri
        torso = np.array([sl, sr, (sr[0] + 40 * SS, H * SS + 10), (sl[0] - 40 * SS, H * SS + 10)])
        cv2.fillConvexPoly(img, torso, SHIRT, cv2.LINE_AA)
        cv2.circle(img, sl, int(0.05 * H * SS), SHIRT, -1, cv2.LINE_AA)
        cv2.circle(img, sr, int(0.05 * H * SS), SHIRT, -1, cv2.LINE_AA)
        # gâtul și capul
        cv2.rectangle(img, (hx - r // 3, hy), (hx + r // 3, sl[1]), SKIN_DARK, -1)
        cv2.circle(img, (hx, hy), r, SKIN, -1, cv2.LINE_AA)
        cv2.ellipse(img, (hx, hy - r // 6), (r + 2, r), 0, 180, 360, HAIR, -1, cv2.LINE_AA)
        # ochi și zâmbet, discrete
        for dx in (-r // 3, r // 3):
            cv2.circle(img, (hx + dx, hy + r // 6), max(3, r // 12), (40, 40, 40), -1, cv2.LINE_AA)
        cv2.ellipse(img, (hx, hy + r // 2), (r // 4, r // 8), 0, 10, 170, (60, 70, 110), 2 * SS, cv2.LINE_AA)
        return sl, sr

    def _arm(self, img, shoulder, wrist_px):
        a, b = UPPER_ARM * H * SS, FOREARM * H * SS
        outward = 1.0 if shoulder[0] > HEAD_C[0] * W * SS else -1.0
        elbow = _elbow(shoulder, wrist_px, a, b, outward).astype(int)
        thick = int(0.07 * H * SS)
        cv2.line(img, shoulder, tuple(elbow), SLEEVE, thick, cv2.LINE_AA)
        cv2.line(img, tuple(elbow), tuple(np.int32(wrist_px)), SLEEVE, int(thick * 0.85), cv2.LINE_AA)
        cv2.circle(img, tuple(elbow), thick // 2, SLEEVE, -1, cv2.LINE_AA)
        cv2.circle(img, shoulder, thick // 2, SLEEVE, -1, cv2.LINE_AA)
        # manșeta, ca să se vadă unde începe mâna
        cv2.circle(img, tuple(np.int32(wrist_px)), int(thick * 0.45), SHIRT_DARK, -1, cv2.LINE_AA)

    def _hand(self, img, pose):
        """Desenează mâna cu efect 3D. pose = (puncte (21,2) în pixeli,
        adâncime (21,)). Bucățile mâinii (palma, segmentele degetelor) sunt
        desenate de la cea mai îndepărtată la cea mai apropiată, iar cele
        din spate sunt mai întunecate: așa se vede care deget e în față."""
        pts, z = pose
        size = np.linalg.norm(pts[9] - pts[0]) + 1e-6
        w = max(int(size * 0.27), 4)
        zmin, zmax = float(z.min()), float(z.max())
        span = max(zmax - zmin, 1e-6)

        def shade(depth):            # 1 = în față (luminos), ~0,6 = în spate
            k = 1.0 - 0.4 * (depth - zmin) / span
            return tuple(int(c * k) for c in SKIN), tuple(int(c * k) for c in SKIN_DARK)

        parts = [(float(np.mean(z[PALM])), "palm", None)]
        for chain in FINGERS:
            for i, j in zip(chain, chain[1:]):
                parts.append(((z[i] + z[j]) / 2, "seg", (i, j, j == chain[-1])))
        # MediaPipe: z mai mare = mai departe de cameră -> se desenează primul
        parts.sort(key=lambda item: -item[0])

        p = [tuple(np.int32(q)) for q in pts]
        palm_poly = np.int32([pts[i] for i in PALM])
        for depth, kind, data in parts:
            fill, edge = shade(depth)
            if kind == "palm":
                cv2.fillPoly(img, [palm_poly], edge, cv2.LINE_AA)
                cv2.polylines(img, [palm_poly], True, edge, w // 2 + 2 * SS, cv2.LINE_AA)
                cv2.fillPoly(img, [palm_poly], fill, cv2.LINE_AA)
                cv2.polylines(img, [palm_poly], True, fill, w // 2, cv2.LINE_AA)
            else:
                i, j, tip = data
                cv2.line(img, p[i], p[j], edge, w + 2 * SS, cv2.LINE_AA)
                cv2.line(img, p[i], p[j], fill, w, cv2.LINE_AA)
                if tip:                     # vârful degetului rotunjit + unghie
                    cv2.circle(img, p[j], w // 2, fill, -1, cv2.LINE_AA)
                    cv2.circle(img, p[j], max(w // 4, 2), (185, 205, 235), -1, cv2.LINE_AA)

    def _pose(self, feats, palm=PALM_LEN, center_at=None):
        """Poziția mâinii pentru desen: (puncte în pixeli, adâncime).
        Mărimea se fixează după lungimea PALMEI (încheietură -> baza degetului
        mijlociu), nu după degetul cel mai depărtat: altfel un pumn (A, S, N)
        ar fi desenat la fel de mare ca o mână întinsă."""
        shape = np.asarray(feats[:63], float).reshape(21, 3)
        unit = np.linalg.norm(shape[9, :2] - shape[0, :2]) + 1e-6
        xy = shape[:, :2] / unit * palm * H * SS
        z = shape[:, 2] / unit                       # adâncime relativă (fără unități)
        if center_at is not None:                    # mâna centrată într-un punct (litere)
            c = (xy.min(0) + xy.max(0)) / 2
            base = np.array(center_at) * [W * SS, H * SS] - c
        else:
            base = np.asarray(feats[63:65], float) * [W * SS, H * SS]
        return xy + base, z

    def _from_rest(self, pose, side, t):
        """Mâna pornește din repaus (jos) spre poziția dată: t=0 jos, t=1 la loc."""
        pts, z = pose
        return pts + (self._rest[side] - pts[0]) * (1 - t), z

    # ---------- textul (cu diacritice, prin Pillow)
    def _overlay(self, img, chip=None, words=None, current=None, letter=None, hint=None):
        """Pune textul peste scenă. Stratul de text se desenează o singură dată
        pentru fiecare combinație (eticheta, subtitrarea, litera) și se
        refolosește: textul se schimbă rar, scena la fiecare cadru."""
        key = (chip, tuple(words) if words else None, current, letter, hint)
        if key not in self._text_cache:
            self._text_cache[key] = self._text_layer(*key[:1], words, current, letter, hint)
        bar, patches = self._text_cache[key]
        scene = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        out = np.vstack([scene, bar])               # bara de jos e opacă: doar o copiem
        for y0, y1, x0, x1, rgb, alpha in patches:  # amestecăm doar unde e text
            region = out[y0:y1, x0:x1].astype(np.uint16)
            out[y0:y1, x0:x1] = ((region * (255 - alpha) + rgb * alpha) // 255).astype(np.uint8)
        return out

    def _text_layer(self, chip, words, current, letter, hint):
        """Desenează textul pe un strat transparent (la rezoluție dublă, apoi
        micșorat pentru margini netede). Întoarce (culori BGR, transparență)."""
        pil = Image.new("RGBA", (W * SS, (H + BAR) * SS), (0, 0, 0, 0))
        d = ImageDraw.Draw(pil)
        d.rectangle((0, H * SS, W * SS, (H + BAR) * SS), fill=BAR_BG[::-1] + (255,))
        if chip:
            tw = d.textlength(chip, font=FONT_CHIP)
            d.rounded_rectangle((16 * SS, 14 * SS, 16 * SS + tw + 28 * SS, 50 * SS),
                                radius=18 * SS, fill=(255, 210, 63))
            d.text((30 * SS, 18 * SS), chip, font=FONT_CHIP, fill=(20, 20, 20))
        if letter:
            box = (W * SS - 150 * SS, 16 * SS, W * SS - 16 * SS, 150 * SS)
            d.rounded_rectangle(box, radius=20 * SS, fill=(255, 255, 255))
            lw = d.textlength(letter, font=FONT_LETTER)
            d.text(((box[0] + box[2] - lw) / 2, box[1] - 8 * SS), letter,
                   font=FONT_LETTER, fill=(20, 20, 20))
        y = H * SS + (BAR * SS - 34 * SS) // 2
        if words:
            # subtitrarea: tot mesajul, cu partea curentă evidențiată
            parts = [(w, i == current) for i, w in enumerate(words)]
            total = sum(d.textlength(w + " ", font=FONT_SUB_B) for w, _ in parts)
            x = max(16 * SS, (W * SS - total) / 2)
            for w, on in parts:
                font = FONT_SUB_B if on else FONT_SUB
                d.text((x, y), w, font=font, fill=(255, 210, 63) if on else (200, 205, 212))
                x += d.textlength(w + " ", font=font)
        elif hint:
            tw = d.textlength(hint, font=FONT_HINT)
            d.text(((W * SS - tw) / 2, y + 6 * SS), hint, font=FONT_HINT, fill=(150, 158, 168))
        small = np.asarray(pil.resize((W, H + BAR), Image.LANCZOS))
        bgr = small[:, :, 2::-1].astype(np.uint16)     # RGB -> BGR
        alpha = small[:, :, 3:4].astype(np.uint16)
        bar = small[H:, :, 2::-1].copy()               # bara de jos, opacă
        # dreptunghiurile din scenă care conțin text (eticheta, litera mare)
        patches = []
        mask = alpha[:H, :, 0] > 0
        if mask.any():
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
            for x, y, w, h, _area in stats[1:]:
                patches.append((y, y + h, x, x + w, bgr[y:y + h, x:x + w], alpha[y:y + h, x:x + w]))
        return bar, patches

    def _scene(self, left=None, right=None):
        """Desenează personajul. left/right: poziția mâinii (puncte, adâncime)
        sau None (atunci brațul stă jos, relaxat)."""
        img = self._still.copy()
        sl, sr = self._shoulders
        for shoulder, pose, side in ((sl, left, "L"), (sr, right, "R")):
            self._arm(img, shoulder, pose[0][0] if pose is not None else self._rest[side])
            if pose is not None:
                self._hand(img, pose)
        return img

    # ---------- cadre
    def idle_frame(self, hint="Scrie un mesaj sau apasă pe un mesaj rapid"):
        if self.use3d:
            return self._overlay(self._img(self.rest3d), hint=hint)
        return self._overlay(self._scene(), hint=hint)

    # ---------- avatarul 3D (imagini randate în Blender)
    def _img(self, path):
        """Citește o imagine randată (păstrată în memorie după prima citire)."""
        img = self._img_cache.get(path)
        if img is None:
            img = cv2.imread(path)
            if img.shape[1] != W or img.shape[0] != H:
                img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
            self._img_cache[path] = img
        return img

    def _render_3d(self, text, per_letter=16, blend=5, tokens=None):
        """Mesajul cu avatarul 3D: fiecare semn e un clip randat (mâna urcă,
        face semnul, coboară); literele sunt imagini fixe, trecerea de la una
        la alta se face prin amestecarea treptată a imaginilor."""
        tokens = tokens if tokens is not None else tokens_with_display(text)
        words = [shown for _, _, shown in tokens]
        rest = self._img(self.rest3d)
        prev = rest
        for i, (word, sign, _) in enumerate(tokens):
            if sign in self.frames3d:
                ov = {"chip": SIGN_RO.get(sign, sign), "words": words, "current": i}
                for p in self.frames3d[sign]:
                    prev = self._img(p)
                    yield self._overlay(prev, **ov)
            else:
                letters = [c for c in word.upper() if c.isalnum()]
                for k, ch in enumerate(letters):
                    spelled = "".join(letters[:k]) + "[" + ch + "]" + "".join(letters[k + 1:])
                    ov = {"chip": f"Literă cu literă: {spelled}", "words": words,
                          "current": i, "letter": ch}
                    if ch not in self.letters3d and ch in self.frames3d:
                        # literă cu mișcare (J, Z): clipul randat
                        for t in range(1, blend + 1):
                            yield self._overlay(cv2.addWeighted(prev, 1 - t / (blend + 1), rest,
                                                                t / (blend + 1), 0), **ov)
                        for p in self.frames3d[ch]:
                            prev = self._img(p)
                            yield self._overlay(prev, **ov)
                        continue
                    img = self._img(self.letters3d[ch]) if ch in self.letters3d else rest
                    for t in range(1, blend + 1):
                        yield self._overlay(cv2.addWeighted(prev, 1 - t / (blend + 1), img,
                                                            t / (blend + 1), 0), **ov)
                    for _ in range(per_letter):
                        yield self._overlay(img, **ov)
                    prev = img
                for t in range(1, blend + 1):    # mâna coboară după cuvânt
                    yield self._overlay(cv2.addWeighted(prev, 1 - t / (blend + 1), rest,
                                                        t / (blend + 1), 0), words=words, current=i)
                prev = rest
            hold = self._overlay(prev, words=words, current=i)
            for _ in range(4):
                yield hold
        end = self._overlay(rest, words=words, current=None)
        for _ in range(20):
            yield end

    # ---------- animația: șir de „poziții” (mâna stângă, mâna dreaptă, text)
    def _sign_poses(self, sign, ov):
        """Pozițiile mâinilor pentru un semn, cadru cu cadru (viteză reală)."""
        for row in self.sign_anim[sign]:
            left = None if np.isnan(row[0]) else self._pose(row[:66])
            right = None if np.isnan(row[66]) else self._pose(row[66:])
            yield {"L": left, "R": right}, ov

    def _spell_poses(self, word, words, current, per_letter=16):
        """Literele unui cuvânt, una după alta; forma mâinii se transformă
        lin dintr-o literă în următoarea."""
        letters = [c for c in word.upper() if c.isalnum()]
        for k, ch in enumerate(letters):
            spelled = "".join(letters[:k]) + "[" + ch + "]" + "".join(letters[k + 1:])
            ov = {"chip": f"Literă cu literă: {spelled}", "words": words,
                  "current": current, "letter": ch}
            if ch not in self.letters and ch in self.sign_anim:
                # literă cu mișcare (J, Z): redăm înregistrarea ei
                for pose, _ in self._sign_poses(ch, ov):
                    yield pose, ov
                continue
            right = (self._pose(self.letters[ch], palm=0.13, center_at=(0.70, 0.38))
                     if ch in self.letters else None)
            for _ in range(per_letter):
                yield {"L": None, "R": right}, ov

    def _transition(self, prev, nxt, ov, steps):
        """Cadre intermediare între două poziții: mâna alunecă de la una la
        alta; dacă o mână apare sau dispare, urcă din / coboară în repaus."""
        for k in range(1, steps + 1):
            t = _ease(k / (steps + 1))
            pose = {}
            for side in ("L", "R"):
                p, q = prev[side], nxt[side]
                if p is not None and q is not None:
                    pose[side] = _lerp_pose(p, q, t)
                elif q is not None:
                    pose[side] = self._from_rest(q, side, t)
                elif p is not None:
                    pose[side] = self._from_rest(p, side, 1 - t)
                else:
                    pose[side] = None
            yield pose, ov

    def _with_transitions(self, stream, state, steps):
        """Adaugă tranziții oriunde pozițiile se schimbă brusc (între semne
        sau între litere). `state` = ultima poziție afișată (se actualizează)."""
        last_ov = None
        for pose, ov in stream:
            jump = last_ov is None or ov.get("letter") != last_ov.get("letter") \
                or ov.get("current") != last_ov.get("current")
            if jump:
                yield from self._transition(state, pose, ov,
                                            steps if last_ov is None else TRANS_LETTER)
            state.update(pose)
            last_ov = ov
            yield pose, ov

    def render_message(self, text, tokens=None, per_letter=16):
        """Generator: produce cadrele pentru tot mesajul, unul câte unul
        (se desenează pe măsură ce sunt afișate, deci pornește imediat).
        `tokens` (opțional): lista gata făcută (cuvânt, SEMN sau None, text afișat),
        de ex. pentru un singur semn sau o singură literă în modul „Învăț semnele”."""
        if self.use3d:
            yield from self._render_3d(text, per_letter=per_letter, tokens=tokens)
            return
        tokens = tokens if tokens is not None else tokens_with_display(text)
        words = [shown for _, _, shown in tokens]
        state = {"L": None, "R": None}           # mâinile pornesc din repaus
        for i, (word, sign, _) in enumerate(tokens):
            if sign in self.sign_anim:
                ov = {"chip": SIGN_RO.get(sign, sign), "words": words, "current": i}
                stream = self._sign_poses(sign, ov)
            else:
                stream = self._spell_poses(word, words, i, per_letter)
            for pose, ov in self._with_transitions(stream, state, TRANS):
                yield self._overlay(self._scene(pose["L"], pose["R"]), **ov)
            hold = self._overlay(self._scene(state["L"], state["R"]), words=words, current=i)
            for _ in range(4):                   # o clipă de pauză după fiecare semn
                yield hold
        rest = {"L": None, "R": None}             # la final, mâinile coboară
        for pose, ov in self._transition(state, rest, {"words": words, "current": None}, TRANS):
            yield self._overlay(self._scene(pose["L"], pose["R"]), **ov)
        end = self._overlay(self._scene(), words=words, current=None)
        for _ in range(20):
            yield end

    # compatibilitate cu versiunea veche (folosite de play și de alte scripturi)
    def _base(self, caption=""):
        return self.idle_frame(hint=caption or "Scrie un mesaj sau apasă pe un mesaj rapid")

    def frames_for(self, word, sign):
        return list(self.render_message(word if sign is None else
                                        next((k for k, v in DICTIONAR.items() if v == sign), word)))

    def spell(self, word):
        return list(self.render_message(word))

    def play(self, text, window="Avatar semne"):
        """Arată animat toate semnele pentru text. Întoarce False la ESC."""
        for img in self.render_message(text):
            cv2.imshow(window, img)
            if cv2.waitKey(1000 // FPS) & 0xFF == 27:
                return False
        return True


if __name__ == "__main__":
    avatar = SignAvatar()
    print("Semne disponibile:", ", ".join(sorted(avatar.signs)))
    print("Scrie un text (ex: 'Buna ziua, multumesc!'). Enter gol = iesire.\n")
    while True:
        text = input("Text: ").strip()
        if not text:
            break
        print("  ->", [s or w for w, s in text_to_tokens(text)])
        avatar.play(text)
    cv2.destroyAllWindows()
