"""Vocea sintetizată (Text-to-Speech) a aplicației.

Folosește vocea instalată în Windows (SAPI), deci merge fără internet.
Vorbirea se face "în fundal" (asincron): imaginea camerei NU se oprește
cât timp calculatorul vorbește.

Folosire din alt fișier:
    from speech_output import speak
    speak("hello")

Test rapid (din folderul sign-translator):
    venv\\Scripts\\python.exe src\\gesture\\speech_output.py
"""
import win32com.client

# Cum se citește fiecare semn (eticheta din model -> text rostit).
# Dacă un cuvânt nu e aici, se citește eticheta așa cum e.
SPOKEN = {
    "HELLO": "hello",
    "THANKYOU": "thank you",
    "YES": "yes",
    "NO": "no",
    "PLEASE": "please",
    "SORRY": "sorry",
    "HELP": "help",
    "WATER": "water",
    "EAT": "eat",
    "WHERE": "where", "WHO": "who", "WHY": "why", "WAIT": "wait",
    "FINISH": "finished", "DRINK": "drink", "HUNGRY": "hungry", "THIRSTY": "thirsty",
    "FINE": "fine", "SICK": "sick", "HURT": "it hurts", "TOILET": "toilet",
    "HOME": "home", "GO": "go",
}

SVSF_ASYNC = 1             # vorbește în fundal, fără să blocheze programul
SVSF_PURGE = 2             # oprește ce se spunea înainte

_voice = win32com.client.Dispatch("SAPI.SpVoice")
_voice.Rate = 0            # viteza: de la -10 (lent) la 10 (rapid)
_voice.Volume = 100        # volumul: 0..100


def _romanian_voice():
    """Caută o voce românească instalată în Windows (de ex. „Microsoft Andrei”).
    Vocile noi din Setări > Timp și limbă > Vorbire sunt în lista „OneCore”,
    pe care SAPI nu o arată singur, de aceea o citim explicit."""
    for cat_id in (r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices",
                   r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech\Voices"):
        try:
            cat = win32com.client.Dispatch("SAPI.SpObjectTokenCategory")
            cat.SetId(cat_id, False)
            tokens = cat.EnumerateTokens()
        except Exception:
            continue
        for i in range(tokens.Count):
            t = tokens.Item(i)
            try:
                lang = t.GetAttribute("Language")
            except Exception:
                lang = ""
            if "418" in lang.split(";") or "roman" in t.GetDescription().lower():
                return t
    return None


_ro = _romanian_voice()
ROMANIAN = _ro is not None   # True: se vorbește în română; False: în engleză
if ROMANIAN:
    _voice.Voice = _ro


def spoken(label, romanian_text):
    """Ce se rostește pentru un semn: textul românesc dacă avem voce română,
    altfel cuvântul englezesc (o voce engleză ar pronunța greșit româna)."""
    return romanian_text if ROMANIAN else SPOKEN.get(label, label)


MUTED = False     # modul silențios: aplicația nu mai rostește nimic


def set_muted(muted):
    """Pornește/oprește modul silențios; la pornire oprește și ce se spunea acum."""
    global MUTED
    MUTED = bool(muted)
    if MUTED:
        _voice.Speak("", SVSF_ASYNC | SVSF_PURGE)


def speak(text, interrupt=False):
    """Rostește textul. Cu interrupt=True, oprește ce se spunea înainte."""
    if MUTED:
        return
    if not ROMANIAN:
        text = SPOKEN.get(text, text)
    flags = SVSF_ASYNC | (SVSF_PURGE if interrupt else 0)
    _voice.Speak(text, flags)


def voices():
    """Lista vocilor instalate în Windows."""
    return [v.GetDescription() for v in _voice.GetVoices()]


if __name__ == "__main__":
    import time
    print("Voci disponibile:", voices())
    speak("Hello. The sign translator is working.")
    time.sleep(3)   # așteptăm să termine (programul s-ar închide altfel)
